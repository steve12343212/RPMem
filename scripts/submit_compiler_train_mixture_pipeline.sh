#!/usr/bin/env bash
# Submit mixture teacher+train+eval on 4 NPUs.
#   DRY_RUN=0 bash scripts/submit_compiler_train_mixture_pipeline.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RPMEM_ROOT="$(dirname "$SCRIPT_DIR")"

DRY_RUN="${DRY_RUN:-1}"
PARTITION="${PARTITION:-pdgpu-sjtu-ai}"
TRAIN_IMAGE="${TRAIN_IMAGE:-hub.szaic.com/sjtu/sjtu_shenliping-sunwenjie-strategy-lora-ascend:v1.0.0-cann8.2rc1-torch2.6.0}"
GPUS="${GPUS:-4}"
CPUS="${CPUS:-48}"
MEM="${MEM:-400G}"
JOB_NAME="${JOB_NAME:-rpmem_mixture_4npu_pipeline}"

TRAIN_DATA="${TRAIN_DATA:-$RPMEM_ROOT/data/rpmem/compiler_20k_mixture/train.jsonl}"
TEACHER_ROOT="${TEACHER_ROOT:-$RPMEM_ROOT/outputs/teacher_kvcache_20k_mixture}"
OUTPUT_DIR="${OUTPUT_DIR:-$RPMEM_ROOT/outputs/compiler_qwen3_8b_npu_20k_mixture_4npu}"
CONFIG="${CONFIG:-$RPMEM_ROOT/configs/compiler/qwen3_8b_npu_20k_mixture_4npu.yaml}"
EVAL_ROOT="${EVAL_ROOT:-$RPMEM_ROOT/outputs/stage2_eval_20k_mixture_4npu}"
LOG_NAME="${LOG_NAME:-compiler_train_20k_mixture_4npu.log}"
RUN_TEACHER="${RUN_TEACHER:-1}"
RUN_TRAIN="${RUN_TRAIN:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
NAN_PROBE="${NAN_PROBE:-1}"
NAN_PROBE_START_STEP="${NAN_PROBE_START_STEP:-0}"
EXPLICIT_ENCODER_CROSS_ATTN="${RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN:-1}"

LOG_DIR="${LOG_DIR:-$RPMEM_ROOT/logs/vc}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/${JOB_NAME}.JOB.log"

if [[ ! -f "$TRAIN_DATA" ]]; then
  echo "ERROR: TRAIN_DATA missing: $TRAIN_DATA"
  exit 1
fi

RUN_CMD=$(cat <<EOF
set -euo pipefail
cd '${RPMEM_ROOT}'
export TRAIN_DATA='${TRAIN_DATA}'
export TEACHER_ROOT='${TEACHER_ROOT}'
export OUTPUT_DIR='${OUTPUT_DIR}'
export CONFIG='${CONFIG}'
export EVAL_ROOT='${EVAL_ROOT}'
export LOG_NAME='${LOG_NAME}'
export RUN_TEACHER='${RUN_TEACHER}'
export RUN_TRAIN='${RUN_TRAIN}'
export RUN_EVAL='${RUN_EVAL}'
export NAN_PROBE='${NAN_PROBE}'
export NAN_PROBE_START_STEP='${NAN_PROBE_START_STEP}'
export RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN='${EXPLICIT_ENCODER_CROSS_ATTN}'
unset ASCEND_RT_VISIBLE_DEVICES
unset PYTHON
bash scripts/run_compiler_train_mixture_pipeline.sh
EOF
)

echo "=== RPMem mixture teacher+train+eval 4-NPU submit ==="
echo "JOB=$JOB_NAME GPUS=$GPUS CPUS=$CPUS MEM=$MEM DRY_RUN=$DRY_RUN"
echo "TRAIN_DATA=$TRAIN_DATA"
echo "TEACHER=$TEACHER_ROOT OUT=$OUTPUT_DIR EVAL=$EVAL_ROOT"
echo "RUN_TEACHER=$RUN_TEACHER RUN_TRAIN=$RUN_TRAIN RUN_EVAL=$RUN_EVAL"
echo "NAN_PROBE=$NAN_PROBE EXPLICIT=$EXPLICIT_ENCODER_CROSS_ATTN"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY_RUN=1 — not submitting"
  echo "$RUN_CMD"
  exit 0
fi

vc submit -p "$PARTITION" \
  -i "$TRAIN_IMAGE" \
  -c "$CPUS" -m "$MEM" -g "$GPUS" \
  -j "$JOB_NAME" \
  -d "$RPMEM_ROOT" \
  --nopassenv \
  JOB=1:1 "$LOG_FILE" \
  --cmd "$RUN_CMD"

echo "Submitted $JOB_NAME"
echo "Logs: tail -f ${LOG_DIR}/${JOB_NAME}.1.log"
