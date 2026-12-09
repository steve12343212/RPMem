#!/usr/bin/env bash
# Quality-only bucket eval on an existing compiler checkpoint (no retrain).
# Uses a compatible teacher+train pair only to satisfy offline_fkl dataloader init;
# --max_steps 0 skips training and runs Final validation generation quality.
# Each val bucket needs its own teacher top-k store (--val_teacher_logprobs_dir).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env_rpmem_npu.sh"
bash "$SCRIPT_DIR/setup_container_deps.sh"

SPLIT_DIR="${SPLIT_DIR:-$RPMEM_ROOT/data/rpmem/compiler_20k_event_split}"
PACK_DIR="${PACK_DIR:-$SPLIT_DIR/eval_packs}"
# Dummy train/teacher: must match each other; not the event_split Seen-only set.
TRAIN_DATA="${TRAIN_DATA:-$RPMEM_ROOT/data/rpmem/compiler_20k/train.jsonl}"
TEACHER_ROOT="${TEACHER_ROOT:-$RPMEM_ROOT/outputs/teacher_kvcache_20k}"
export CHECKPOINT="${CHECKPOINT:-$RPMEM_ROOT/outputs/compiler_qwen3_8b_npu_20k_mixture_8npu/pytorch_model.bin}"
CONFIG="${CONFIG:-$RPMEM_ROOT/configs/compiler/qwen3_8b_npu_20k_mixture_8npu.yaml}"
ACCEL_CFG="${ACCEL_CFG:-$RPMEM_ROOT/configs/accelerate_4npu.yaml}"
export EVAL_ROOT="${EVAL_ROOT:-$RPMEM_ROOT/outputs/event_holdout_eval_existing_ckpt_4npu}"
export RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN="${RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN:-1}"
QUALITY_QUERIES="${QUALITY_QUERIES:-4}"
QUALITY_MAX_NEW_TOKENS="${QUALITY_MAX_NEW_TOKENS:-64}"
KV_MIN_PREFIX_LEN="${KV_MIN_PREFIX_LEN:-64}"

unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
export DEVICE_KIND=npu
mkdir -p "$EVAL_ROOT" "$RPMEM_ROOT/logs"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: checkpoint missing: $CHECKPOINT"
  exit 1
fi
if [[ ! -f "$PACK_DIR/pack_paraphrase_512.jsonl" ]]; then
  echo "ERROR: eval packs missing under $PACK_DIR"
  exit 1
fi

TEACHER_DIR="$TEACHER_ROOT"
if [[ ! -f "$TEACHER_DIR/meta.json" ]] && [[ -f "$TEACHER_ROOT/train/meta.json" ]]; then
  TEACHER_DIR="$TEACHER_ROOT/train"
fi
if [[ ! -f "$TEACHER_DIR/meta.json" ]]; then
  echo "ERROR: teacher cache missing at $TEACHER_ROOT"
  exit 1
fi

NPU_COUNT="$("$PYTHON" - <<'PY'
from rpmem.device import device_count
print(device_count())
PY
)"
echo "=== event-holdout quality-only (existing ckpt) ==="
echo "NPU_COUNT=$NPU_COUNT CHECKPOINT=$CHECKPOINT"
echo "TRAIN_DATA=$TRAIN_DATA TEACHER=$TEACHER_DIR"
echo "EVAL_ROOT=$EVAL_ROOT EXPLICIT=$RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN"

precompute_val_teacher() {
  local bucket="$1"
  local val_path="$2"
  local teacher_out="$EVAL_ROOT/teacher_${bucket}"
  mkdir -p "$teacher_out"
  if [[ -f "$teacher_out/meta.json" ]]; then
    echo "[val-teacher] reuse $teacher_out"
    return 0
  fi
  echo "[val-teacher] building $teacher_out from $val_path"
  local num_shards="$NPU_COUNT"
  local pids=()
  local s
  for ((s=0; s<num_shards; s++)); do
    (
      # Logical device index inside the allocated job, not a physical card pin.
      export ASCEND_RT_VISIBLE_DEVICES="$s"
      export DEVICE_KIND=npu
      "$PYTHON" -m rpmem.training.precompute_teacher \
        --base_model_path "$RPMEM_BASE_MODEL" \
        --train_data "$val_path" \
        --output_dir "$teacher_out" \
        --top_k 32 --max_seq_len 640 \
        --max_teacher_ctx_tokens 4096 --max_teacher_seq_len 4864 \
        --num_shards "$num_shards" --shard_id "$s" \
        --reuse_context_kv \
        --kv_min_prefix_len "$KV_MIN_PREFIX_LEN" \
        --no-use_flash_attn
    ) > "$EVAL_ROOT/teacher_${bucket}_shard${s}.log" 2>&1 &
    pids+=($!)
  done
  local fail=0
  local pid
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then fail=1; echo "val-teacher shard pid $pid failed"; fi
  done
  if [[ "$fail" -ne 0 ]]; then
    echo "ERROR: val teacher failed for $bucket"
    exit 1
  fi
  unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
  echo "[val-teacher] DONE -> $teacher_out"
}

run_quality_bucket() {
  local bucket="$1"
  local val_path="$2"
  local n_sessions="$3"
  local bucket_out="$EVAL_ROOT/$bucket"
  local val_teacher="$EVAL_ROOT/teacher_${bucket}"
  mkdir -p "$bucket_out"
  precompute_val_teacher "$bucket" "$val_path"
  echo "[quality] bucket=$bucket sessions=$n_sessions val=$val_path"
  unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
  "$PYTHON" -m accelerate.commands.launch \
    --config_file "$ACCEL_CFG" \
    --num_processes "$NPU_COUNT" \
    -m rpmem.training.train_hypernet \
    --config "$CONFIG" \
    --train_data "$TRAIN_DATA" \
    --val_data "$val_path" \
    --val_teacher_logprobs_dir "$val_teacher" \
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

# Default: large A-buckets then B. Override with BUCKET_ORDER (space-separated)
# e.g. BUCKET_ORDER="b_unanswerable b_aggregate b_perspective paraphrase unseen cross"
# Use case/esac (not declare -A) so mid-run edits / older bash cannot break parsing.
bucket_path() {
  case "$1" in
    paraphrase) echo "$PACK_DIR/pack_paraphrase_512.jsonl" ;;
    unseen) echo "$PACK_DIR/pack_unseen_512.jsonl" ;;
    cross) echo "$PACK_DIR/pack_cross_all.jsonl" ;;
    b_perspective) echo "$PACK_DIR/eval_b_perspective.jsonl" ;;
    b_aggregate) echo "$PACK_DIR/eval_b_aggregate.jsonl" ;;
    b_unanswerable) echo "$PACK_DIR/eval_b_unanswerable.jsonl" ;;
    *) return 1 ;;
  esac
}
bucket_sessions() {
  case "$1" in
    paraphrase|unseen) echo 512 ;;
    cross) echo 489 ;;
    b_perspective) echo 99 ;;
    b_aggregate|b_unanswerable) echo 100 ;;
    *) return 1 ;;
  esac
}
DEFAULT_BUCKET_ORDER="paraphrase unseen cross b_perspective b_aggregate b_unanswerable"
BUCKET_ORDER="${BUCKET_ORDER:-$DEFAULT_BUCKET_ORDER}"
echo "BUCKET_ORDER=$BUCKET_ORDER"
for bucket in $BUCKET_ORDER; do
  path="$(bucket_path "$bucket")" || {
    echo "ERROR: unknown bucket in BUCKET_ORDER: $bucket"
    exit 1
  }
  sessions="$(bucket_sessions "$bucket")"
  run_quality_bucket "$bucket" "$path" "$sessions"
done

"$PYTHON" - <<'PY'
import json, re, os
from pathlib import Path
root = Path(os.environ["EVAL_ROOT"])
summary = {"checkpoint": os.environ.get("CHECKPOINT", ""), "mode": "existing_ckpt_quality_only"}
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

echo "ALL DONE quality-only eval"
