#!/usr/bin/env bash
# Event-holdout pipeline (Route A + light Route B eval):
#   teacher KV for Seen-event train → Fixed-FKL train → per-bucket generation quality.
#
# Buckets (eval_packs):
#   paraphrase / unseen (aligned 512 sessions) → Acc_unseen - Acc_paraphrase
#   cross / B-perspective / B-aggregate / B-unanswerable
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env_rpmem_npu.sh"
bash "$SCRIPT_DIR/setup_container_deps.sh"

SPLIT_DIR="${SPLIT_DIR:-$RPMEM_ROOT/data/rpmem/compiler_20k_event_split}"
TRAIN_DATA="${TRAIN_DATA:-$SPLIT_DIR/train.jsonl}"
PACK_DIR="${PACK_DIR:-$SPLIT_DIR/eval_packs}"
TEACHER_ROOT="${TEACHER_ROOT:-$RPMEM_ROOT/outputs/teacher_kvcache_20k_event_split}"
OUTPUT_DIR="${OUTPUT_DIR:-$RPMEM_ROOT/outputs/compiler_qwen3_8b_npu_20k_event_split_8npu}"
CONFIG="${CONFIG:-$RPMEM_ROOT/configs/compiler/qwen3_8b_npu_20k_event_split_8npu.yaml}"
ACCEL_CFG="${ACCEL_CFG:-$RPMEM_ROOT/configs/accelerate_8npu.yaml}"
EVAL_ROOT="${EVAL_ROOT:-$RPMEM_ROOT/outputs/event_holdout_eval_20k_8npu}"
LOG_NAME="${LOG_NAME:-compiler_train_20k_event_split_8npu.log}"
RUN_TEACHER="${RUN_TEACHER:-1}"
RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_QUALITY="${RUN_QUALITY:-1}"
NAN_PROBE="${NAN_PROBE:-1}"
NAN_PROBE_START_STEP="${NAN_PROBE_START_STEP:-0}"
export RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN="${RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN:-1}"
export GRAD_CKPT="${GRAD_CKPT:-1}"
KV_MIN_PREFIX_LEN="${KV_MIN_PREFIX_LEN:-64}"
QUALITY_SESSIONS="${QUALITY_SESSIONS:-512}"
QUALITY_QUERIES="${QUALITY_QUERIES:-4}"
QUALITY_MAX_NEW_TOKENS="${QUALITY_MAX_NEW_TOKENS:-64}"

unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
export DEVICE_KIND=npu
mkdir -p "$OUTPUT_DIR" "$TEACHER_ROOT" "$EVAL_ROOT" "$RPMEM_ROOT/logs"

if [[ ! -f "$TRAIN_DATA" ]]; then
  echo "ERROR: TRAIN_DATA missing: $TRAIN_DATA"
  exit 1
fi
if [[ ! -f "$PACK_DIR/pack_paraphrase_512.jsonl" ]]; then
  echo "ERROR: eval packs missing under $PACK_DIR"
  exit 1
fi

NPU_COUNT="$("$PYTHON" - <<'PY'
from rpmem.device import device_count
print(device_count())
PY
)"
echo "=== event_split pipeline ==="
echo "NPU_COUNT=$NPU_COUNT TRAIN_DATA=$TRAIN_DATA"
echo "TEACHER=$TEACHER_ROOT OUT=$OUTPUT_DIR EVAL=$EVAL_ROOT"
echo "EXPLICIT=$RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN GRAD_CKPT=$GRAD_CKPT"
echo "RUN_TEACHER=$RUN_TEACHER RUN_TRAIN=$RUN_TRAIN RUN_QUALITY=$RUN_QUALITY"

if [[ "$RUN_TEACHER" == "1" ]]; then
  if [[ -f "$TEACHER_ROOT/meta.json" ]]; then
    echo "[teacher] reuse store at $TEACHER_ROOT (meta.json present)"
  else
    NUM_SHARDS="$NPU_COUNT"
    echo "[teacher] KV-cache precompute shards=$NUM_SHARDS -> $TEACHER_ROOT"
    PIDS=()
    for ((s=0; s<NUM_SHARDS; s++)); do
      (
        export ASCEND_RT_VISIBLE_DEVICES="$s"
        export DEVICE_KIND=npu
        "$PYTHON" -m rpmem.training.precompute_teacher \
          --base_model_path "$RPMEM_BASE_MODEL" \
          --train_data "$TRAIN_DATA" \
          --output_dir "$TEACHER_ROOT" \
          --top_k 32 --max_seq_len 640 \
          --max_teacher_ctx_tokens 4096 --max_teacher_seq_len 4864 \
          --num_shards "$NUM_SHARDS" --shard_id "$s" \
          --reuse_context_kv \
          --kv_min_prefix_len "$KV_MIN_PREFIX_LEN" \
          --no-use_flash_attn
      ) > "$RPMEM_ROOT/logs/teacher_kvcache_20k_event_split_shard${s}.log" 2>&1 &
      PIDS+=($!)
      echo "started teacher shard $s pid ${PIDS[-1]}"
    done
    FAIL=0
    for pid in "${PIDS[@]}"; do
      if ! wait "$pid"; then FAIL=1; echo "teacher shard pid $pid failed"; fi
    done
    if [[ "$FAIL" -ne 0 ]]; then
      echo "ERROR: teacher failed; see logs/teacher_kvcache_20k_event_split_shard*.log"
      exit 1
    fi
    echo "[teacher] DONE -> $TEACHER_ROOT"
  fi
fi

TEACHER_DIR="$TEACHER_ROOT"
if [[ ! -f "$TEACHER_DIR/meta.json" ]] && [[ -f "$TEACHER_ROOT/train/meta.json" ]]; then
  TEACHER_DIR="$TEACHER_ROOT/train"
fi
if [[ ! -f "$TEACHER_DIR/meta.json" ]]; then
  echo "ERROR: teacher cache missing at $TEACHER_ROOT"
  exit 1
fi

TRAIN_EXTRA=()
if [[ "$NAN_PROBE" == "1" ]]; then
  TRAIN_EXTRA+=(--nan_probe --nan_probe_start_step "$NAN_PROBE_START_STEP")
fi
if [[ "$GRAD_CKPT" == "1" ]]; then
  TRAIN_EXTRA+=(--base_model_gradient_checkpointing)
fi

if [[ "$RUN_TRAIN" == "1" ]]; then
  unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
  echo "[train] Fixed-FKL -> $OUTPUT_DIR"
  "$PYTHON" -m accelerate.commands.launch \
    --config_file "$ACCEL_CFG" \
    --num_processes "$NPU_COUNT" \
    -m rpmem.training.train_hypernet \
    --config "$CONFIG" \
    --train_data "$TRAIN_DATA" \
    --val_data "$PACK_DIR/pack_paraphrase_512.jsonl" \
    --quality_eval_sessions "$QUALITY_SESSIONS" \
    --quality_eval_queries_per_session "$QUALITY_QUERIES" \
    --quality_eval_max_new_tokens "$QUALITY_MAX_NEW_TOKENS" \
    --output_dir "$OUTPUT_DIR" \
    --base_model_path "$RPMEM_BASE_MODEL" \
    --ctx_encoder_path "$RPMEM_CTX_ENCODER" \
    --teacher_logprobs_dir "$TEACHER_DIR" \
    --no-use_flash_attn \
    "${TRAIN_EXTRA[@]}" \
    2>&1 | tee "$RPMEM_ROOT/logs/$LOG_NAME"
  echo "[train] DONE -> $OUTPUT_DIR"
fi

CHECKPOINT="${CHECKPOINT:-$OUTPUT_DIR/pytorch_model.bin}"
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: checkpoint missing: $CHECKPOINT"
  exit 1
fi

run_quality_bucket() {
  local bucket="$1"
  local val_path="$2"
  local n_sessions="$3"
  local bucket_out="$EVAL_ROOT/$bucket"
  mkdir -p "$bucket_out"
  echo "[quality] bucket=$bucket sessions=$n_sessions val=$val_path"
  "$PYTHON" -m accelerate.commands.launch \
    --config_file "$ACCEL_CFG" \
    --num_processes "$NPU_COUNT" \
    -m rpmem.training.train_hypernet \
    --config "$CONFIG" \
    --train_data "$TRAIN_DATA" \
    --val_data "$val_path" \
    --quality_eval_sessions "$n_sessions" \
    --quality_eval_queries_per_session "$QUALITY_QUERIES" \
    --quality_eval_max_new_tokens "$QUALITY_MAX_NEW_TOKENS" \
    --max_steps 0 \
    --from_checkpoint "$CHECKPOINT" \
    --output_dir "$bucket_out" \
    --base_model_path "$RPMEM_BASE_MODEL" \
    --ctx_encoder_path "$RPMEM_CTX_ENCODER" \
    --teacher_logprobs_dir "$TEACHER_DIR" \
    --no-use_flash_attn \
    --base_model_gradient_checkpointing \
    2>&1 | tee "$EVAL_ROOT/quality_${bucket}.log"
}

if [[ "$RUN_QUALITY" == "1" ]]; then
  unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
  run_quality_bucket paraphrase "$PACK_DIR/pack_paraphrase_512.jsonl" 512
  run_quality_bucket unseen "$PACK_DIR/pack_unseen_512.jsonl" 512
  run_quality_bucket cross "$PACK_DIR/pack_cross_all.jsonl" 489
  run_quality_bucket b_perspective "$PACK_DIR/eval_b_perspective.jsonl" 99
  run_quality_bucket b_aggregate "$PACK_DIR/eval_b_aggregate.jsonl" 100
  run_quality_bucket b_unanswerable "$PACK_DIR/eval_b_unanswerable.jsonl" 100

  "$PYTHON" - <<'PY'
import json, re
from pathlib import Path
import os
root = Path(os.environ["EVAL_ROOT"])
summary = {}
for bucket in ["paraphrase","unseen","cross","b_perspective","b_aggregate","b_unanswerable"]:
    hist = root / bucket / "validation_history.jsonl"
    metrics = {}
    if hist.exists():
        rows = [json.loads(l) for l in hist.read_text().splitlines() if l.strip()]
        if rows:
            metrics = rows[-1].get("quality_metrics") or {}
    else:
        log_path = root / f"quality_{bucket}.log"
        log = log_path.read_text() if log_path.exists() else ""
        m = re.search(
            r"quality_em=([0-9.]+).*quality_f1=([0-9.]+).*quality_rouge_l=([0-9.]+).*queries=(\d+)",
            log,
        )
        if m:
            metrics = {
                "quality/normalized_exact_match": float(m.group(1)),
                "quality/token_f1": float(m.group(2)),
                "quality/rouge_l": float(m.group(3)),
                "quality/query_count": float(m.group(4)),
            }
    summary[bucket] = metrics
para = summary.get("paraphrase", {}).get("quality/normalized_exact_match")
unseen = summary.get("unseen", {}).get("quality/normalized_exact_match")
if para is not None and unseen is not None:
    summary["gap_unseen_minus_paraphrase"] = unseen - para
out = root / "summary.json"
out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"SUMMARY -> {out}")
PY
fi

echo "ALL DONE event_split pipeline"
