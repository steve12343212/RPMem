#!/usr/bin/env bash
# Submit Stage-2 eval (PERMA / PersonaMem-v2 / PrefEval) on 1 NPU.
#   DRY_RUN=0 bash scripts/submit_stage2_eval_npu.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RPMEM_ROOT="$(dirname "$SCRIPT_DIR")"

DRY_RUN="${DRY_RUN:-1}"
PARTITION="${PARTITION:-pdgpu-sjtu-ai}"
TRAIN_IMAGE="${TRAIN_IMAGE:-hub.szaic.com/sjtu/sjtu_shenliping-sunwenjie-strategy-lora-ascend:v1.0.0-cann8.2rc1-torch2.6.0}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-16}"
MEM="${MEM:-80G}"
JOB_NAME="${JOB_NAME:-rpmem_stage2_eval_4npu_ckpt}"

CHECKPOINT="${CHECKPOINT:-$RPMEM_ROOT/outputs/compiler_qwen3_8b_npu_20k_4npu_explicit_nanstop/pytorch_model.bin}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$RPMEM_ROOT/outputs/stage2_eval_4npu_explicit_nanstop}"
BENCHMARKS="${BENCHMARKS:-perma,personamem_v2,prefeval}"
PERMA_DATA_ROOT="${PERMA_DATA_ROOT:-$RPMEM_ROOT/data/rpmem/benchmarks/perma}"
PERMA_VARIANT="${PERMA_VARIANT:-clean_sd}"
PERMA_TEST_USER="${PERMA_TEST_USER:-334}"
FIRST_SESSION_RULE="${FIRST_SESSION_RULE:-gate_zero_state}"
EXPLICIT_ENCODER_CROSS_ATTN="${RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN:-1}"
LOG_NAME="${LOG_NAME:-stage2_eval_4npu_explicit_nanstop.log}"

LOG_DIR="${LOG_DIR:-$RPMEM_ROOT/logs/vc}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/${JOB_NAME}.JOB.log"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: CHECKPOINT missing: $CHECKPOINT"
  exit 1
fi

RUN_CMD=$(cat <<EOF
set -euo pipefail
cd '${RPMEM_ROOT}'
export CHECKPOINT='${CHECKPOINT}'
export OUTPUT_ROOT='${OUTPUT_ROOT}'
export BENCHMARKS='${BENCHMARKS}'
export PERMA_DATA_ROOT='${PERMA_DATA_ROOT}'
export PERMA_VARIANT='${PERMA_VARIANT}'
export PERMA_TEST_USER='${PERMA_TEST_USER}'
export FIRST_SESSION_RULE='${FIRST_SESSION_RULE}'
export RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN='${EXPLICIT_ENCODER_CROSS_ATTN}'
unset ASCEND_RT_VISIBLE_DEVICES
unset PYTHON
bash scripts/run_stage2_eval_npu.sh 2>&1 | tee '${RPMEM_ROOT}/logs/${LOG_NAME}'
EOF
)

echo "=== RPMem Stage-2 eval submit ==="
echo "JOB=$JOB_NAME GPUS=$GPUS CPUS=$CPUS MEM=$MEM DRY_RUN=$DRY_RUN"
echo "CHECKPOINT=$CHECKPOINT"
echo "OUT=$OUTPUT_ROOT BENCHMARKS=$BENCHMARKS"
echo "PERMA=$PERMA_VARIANT user=$PERMA_TEST_USER EXPLICIT=$EXPLICIT_ENCODER_CROSS_ATTN"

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
