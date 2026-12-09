#!/usr/bin/env bash
# Submit 4-NPU quality-only event-holdout eval on an existing checkpoint.
#   DRY_RUN=0 bash scripts/submit_event_holdout_quality_eval_4npu.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RPMEM_ROOT="$(dirname "$SCRIPT_DIR")"

DRY_RUN="${DRY_RUN:-1}"
PARTITION="${PARTITION:-pdgpu-sjtu-ai}"
TRAIN_IMAGE="${TRAIN_IMAGE:-hub.szaic.com/sjtu/sjtu_shenliping-sunwenjie-strategy-lora-ascend:v1.0.0-cann8.2rc1-torch2.6.0}"
GPUS="${GPUS:-4}"
CPUS="${CPUS:-48}"
MEM="${MEM:-400G}"
JOB_NAME="${JOB_NAME:-rpmem_event_holdout_quality_4npu}"

CHECKPOINT="${CHECKPOINT:-$RPMEM_ROOT/outputs/compiler_qwen3_8b_npu_20k_mixture_8npu/pytorch_model.bin}"
CONFIG="${CONFIG:-$RPMEM_ROOT/configs/compiler/qwen3_8b_npu_20k_mixture_8npu.yaml}"
TRAIN_DATA="${TRAIN_DATA:-$RPMEM_ROOT/data/rpmem/compiler_20k/train.jsonl}"
TEACHER_ROOT="${TEACHER_ROOT:-$RPMEM_ROOT/outputs/teacher_kvcache_20k}"
PACK_DIR="${PACK_DIR:-$RPMEM_ROOT/data/rpmem/compiler_20k_event_split/eval_packs}"
EVAL_ROOT="${EVAL_ROOT:-$RPMEM_ROOT/outputs/event_holdout_eval_existing_ckpt_4npu}"
BUCKET_ORDER="${BUCKET_ORDER:-}"
EXPLICIT_ENCODER_CROSS_ATTN="${RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN:-1}"

LOG_DIR="${LOG_DIR:-$RPMEM_ROOT/logs/vc}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/${JOB_NAME}.JOB.log"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: checkpoint missing: $CHECKPOINT"
  exit 1
fi
if [[ ! -f "$PACK_DIR/pack_paraphrase_512.jsonl" ]]; then
  echo "ERROR: eval packs missing under $PACK_DIR"
  exit 1
fi

RUN_CMD=$(cat <<EOF
set -euo pipefail
cd '${RPMEM_ROOT}'
export CHECKPOINT='${CHECKPOINT}'
export CONFIG='${CONFIG}'
export TRAIN_DATA='${TRAIN_DATA}'
export TEACHER_ROOT='${TEACHER_ROOT}'
export PACK_DIR='${PACK_DIR}'
export EVAL_ROOT='${EVAL_ROOT}'
export BUCKET_ORDER='${BUCKET_ORDER}'
export RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN='${EXPLICIT_ENCODER_CROSS_ATTN}'
unset ASCEND_RT_VISIBLE_DEVICES
unset PYTHON
bash scripts/run_event_holdout_quality_eval_4npu.sh
EOF
)

echo "=== RPMem event-holdout quality-only 4-NPU ==="
echo "JOB=$JOB_NAME GPUS=$GPUS CPUS=$CPUS MEM=$MEM DRY_RUN=$DRY_RUN"
echo "CHECKPOINT=$CHECKPOINT"
echo "PACK_DIR=$PACK_DIR"
echo "BUCKET_ORDER=${BUCKET_ORDER:-<default>}"
echo "EVAL_ROOT=$EVAL_ROOT"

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
