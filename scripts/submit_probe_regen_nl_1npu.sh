#!/usr/bin/env bash
# Submit NL-reference probe regeneration (1 NPU).
#   DRY_RUN=0 LIMIT=128 bash scripts/submit_probe_regen_nl_1npu.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RPMEM_ROOT="$(dirname "$SCRIPT_DIR")"

DRY_RUN="${DRY_RUN:-1}"
PARTITION="${PARTITION:-pdgpu-sjtu-ai}"
TRAIN_IMAGE="${TRAIN_IMAGE:-hub.szaic.com/sjtu/sjtu_shenliping-sunwenjie-strategy-lora-ascend:v1.0.0-cann8.2rc1-torch2.6.0}"
GPUS="${GPUS:-1}"
CPUS="${CPUS:-16}"
MEM="${MEM:-112G}"
JOB_NAME="${JOB_NAME:-rpmem_probe_regen_nl_1npu}"
LOG_DIR="${LOG_DIR:-$RPMEM_ROOT/logs/vc}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/${JOB_NAME}.JOB.log"

TRAIN_JSONL="${TRAIN_JSONL:-$RPMEM_ROOT/data/rpmem/compiler_20k/train.jsonl}"
LIMIT="${LIMIT:-128}"
OFFSET="${OFFSET:-0}"
STAGE_DIR="${STAGE_DIR:-$RPMEM_ROOT/data/rpmem/compiler_20k_nl_probe_regen}"
INPUTS="${INPUTS:-$STAGE_DIR/inputs_limit${LIMIT}_off${OFFSET}.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$STAGE_DIR/enriched_limit${LIMIT}_off${OFFSET}}"
MODEL_PATH="${MODEL_PATH:-/aistor/sjtu/hpc_stor01/home/sunwenjie/workshop/models/Qwen2.5-7B-Instruct}"
TARGET_PROBES="${TARGET_PROBES:-10}"
BATCH_SIZE="${BATCH_SIZE:-4}"
OVERWRITE="${OVERWRITE:-1}"

mkdir -p "$STAGE_DIR"

# Host-side export (no NPU needed).
EXPORT_PY="${EXPORT_PY:-/aistor/sjtu/hpc_stor01/home/sunwenjie/miniconda3/envs/rpmem/bin/python}"
if [[ ! -x "$EXPORT_PY" ]]; then
  EXPORT_PY=python3
fi
"$EXPORT_PY" "$RPMEM_ROOT/scripts/export_sessions_for_probe_regen.py" \
  --input "$TRAIN_JSONL" \
  --output "$INPUTS" \
  --limit "$LIMIT" \
  --offset "$OFFSET"

RUN_CMD=$(cat <<EOF
set -euo pipefail
cd '${RPMEM_ROOT}'
export INPUTS='${INPUTS}'
export OUTPUT_DIR='${OUTPUT_DIR}'
export MODEL_PATH='${MODEL_PATH}'
export TARGET_PROBES='${TARGET_PROBES}'
export BATCH_SIZE='${BATCH_SIZE}'
export OVERWRITE='${OVERWRITE}'
unset PYTHON
bash scripts/run_probe_regen_nl_1npu.sh
EOF
)

echo "=== NL probe regen submit ==="
echo "JOB=$JOB_NAME LIMIT=$LIMIT OFFSET=$OFFSET OUT=$OUTPUT_DIR DRY_RUN=$DRY_RUN"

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
