#!/usr/bin/env bash
# Full mixture pipeline on Ascend: teacher KV-cache -> Fixed-FKL train -> Stage-2 eval.
# Intended to run inside a vc job with 4 NPUs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env_rpmem_npu.sh"
bash "$SCRIPT_DIR/setup_container_deps.sh"

TRAIN_DATA="${TRAIN_DATA:-$RPMEM_ROOT/data/rpmem/compiler_20k_mixture/train.jsonl}"
TEACHER_ROOT="${TEACHER_ROOT:-$RPMEM_ROOT/outputs/teacher_kvcache_20k_mixture}"
OUTPUT_DIR="${OUTPUT_DIR:-$RPMEM_ROOT/outputs/compiler_qwen3_8b_npu_20k_mixture_4npu}"
CONFIG="${CONFIG:-$RPMEM_ROOT/configs/compiler/qwen3_8b_npu_20k_mixture_4npu.yaml}"
ACCEL_CFG="${ACCEL_CFG:-$RPMEM_ROOT/configs/accelerate_4npu.yaml}"
EVAL_ROOT="${EVAL_ROOT:-$RPMEM_ROOT/outputs/stage2_eval_20k_mixture_4npu}"
LOG_NAME="${LOG_NAME:-compiler_train_20k_mixture_4npu.log}"
RUN_TEACHER="${RUN_TEACHER:-1}"
RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
NAN_PROBE="${NAN_PROBE:-1}"
NAN_PROBE_START_STEP="${NAN_PROBE_START_STEP:-0}"
export RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN="${RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN:-1}"
KV_MIN_PREFIX_LEN="${KV_MIN_PREFIX_LEN:-64}"

unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
export DEVICE_KIND=npu
mkdir -p "$OUTPUT_DIR" "$TEACHER_ROOT" "$EVAL_ROOT" "$RPMEM_ROOT/logs"

if [[ ! -f "$TRAIN_DATA" ]]; then
  echo "ERROR: TRAIN_DATA missing: $TRAIN_DATA"
  exit 1
fi

NPU_COUNT="$("$PYTHON" - <<'PY'
from rpmem.device import device_count
print(device_count())
PY
)"
echo "=== mixture pipeline ==="
echo "NPU_COUNT=$NPU_COUNT TRAIN_DATA=$TRAIN_DATA"
echo "TEACHER=$TEACHER_ROOT OUT=$OUTPUT_DIR EVAL=$EVAL_ROOT"
echo "EXPLICIT=$RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN NAN_PROBE=$NAN_PROBE"
echo "RUN_TEACHER=$RUN_TEACHER RUN_TRAIN=$RUN_TRAIN RUN_EVAL=$RUN_EVAL"

if [[ "$RUN_TEACHER" == "1" ]]; then
  if [[ -f "$TEACHER_ROOT/meta.json" ]] && [[ -f "$TEACHER_ROOT/store_complete.json" ]]; then
    echo "[teacher] reuse complete store at $TEACHER_ROOT"
  else
    NUM_SHARDS="$NPU_COUNT"
    echo "[teacher] KV-cache precompute shards=$NUM_SHARDS -> $TEACHER_ROOT"
    PIDS=()
    for ((s=0; s<NUM_SHARDS; s++)); do
      (
        # Restrict each shard to one logical NPU without touching physical card ids.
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
      ) > "$RPMEM_ROOT/logs/teacher_kvcache_20k_mixture_shard${s}.log" 2>&1 &
      PIDS+=($!)
      echo "started teacher shard $s pid ${PIDS[-1]}"
    done
    FAIL=0
    for pid in "${PIDS[@]}"; do
      if ! wait "$pid"; then FAIL=1; echo "teacher shard pid $pid failed"; fi
    done
    if [[ "$FAIL" -ne 0 ]]; then
      echo "ERROR: teacher failed; see logs/teacher_kvcache_20k_mixture_shard*.log"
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

if [[ "$RUN_TRAIN" == "1" ]]; then
  unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
  EXTRA_ARGS=()
  if [[ "$NAN_PROBE" == "1" ]]; then
    EXTRA_ARGS+=(--nan_probe --nan_probe_start_step "$NAN_PROBE_START_STEP")
  fi
  echo "[train] Fixed-FKL -> $OUTPUT_DIR"
  "$PYTHON" -m accelerate.commands.launch \
    --config_file "$ACCEL_CFG" \
    --num_processes 4 \
    -m rpmem.training.train_hypernet \
    --config "$CONFIG" \
    --train_data "$TRAIN_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --base_model_path "$RPMEM_BASE_MODEL" \
    --ctx_encoder_path "$RPMEM_CTX_ENCODER" \
    --teacher_logprobs_dir "$TEACHER_DIR" \
    --no-use_flash_attn \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$RPMEM_ROOT/logs/$LOG_NAME"
  echo "[train] DONE -> $OUTPUT_DIR"
fi

CHECKPOINT="${CHECKPOINT:-$OUTPUT_DIR/pytorch_model.bin}"
if [[ "$RUN_EVAL" == "1" ]]; then
  if [[ ! -f "$CHECKPOINT" ]]; then
    echo "ERROR: checkpoint missing for eval: $CHECKPOINT"
    exit 1
  fi
  unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true
  echo "[eval] Stage-2 -> $EVAL_ROOT"
  CHECKPOINT="$CHECKPOINT" \
  OUTPUT_ROOT="$EVAL_ROOT" \
  BENCHMARKS="${BENCHMARKS:-perma,personamem_v2,prefeval}" \
  FIRST_SESSION_RULE="${FIRST_SESSION_RULE:-gate_zero_state}" \
  RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN="$RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN" \
    bash "$SCRIPT_DIR/run_stage2_eval_npu.sh"
  echo "[eval] DONE -> $EVAL_ROOT"
fi

echo "ALL DONE mixture pipeline"
