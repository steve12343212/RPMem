#!/usr/bin/env bash
# Regenerate grounded probes with NL-reference contract on 1 Ascend NPU.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env_rpmem_npu.sh"
bash "$SCRIPT_DIR/setup_container_deps.sh"

INPUTS="${INPUTS:?INPUTS required (probe-free canonical jsonl)}"
OUTPUT_DIR="${OUTPUT_DIR:-$RPMEM_ROOT/data/rpmem/compiler_20k_nl_probe_regen}"
MODEL_PATH="${MODEL_PATH:-$RPMEM_MODELS_DIR/Qwen2.5-7B-Instruct}"
TARGET_PROBES="${TARGET_PROBES:-10}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"
MAX_GENERATION_ROUNDS="${MAX_GENERATION_ROUNDS:-3}"
MAX_SOURCE_PROBES="${MAX_SOURCE_PROBES:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_ID="${SHARD_ID:-0}"
OVERWRITE="${OVERWRITE:-0}"

mkdir -p "$OUTPUT_DIR" "$RPMEM_ROOT/logs"
export DEVICE_KIND=npu

EXTRA=()
if [[ "$OVERWRITE" == "1" ]]; then
  EXTRA+=(--overwrite)
fi

echo "=== NL probe regen ==="
echo "INPUTS=$INPUTS"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "MODEL=$MODEL_PATH TARGET_PROBES=$TARGET_PROBES BATCH=$BATCH_SIZE"

"$PYTHON" -m rpmem.training.corpus.generate_probes \
  --inputs "$INPUTS" \
  --output_dir "$OUTPUT_DIR" \
  --provider local \
  --model "$MODEL_PATH" \
  --target_probes "$TARGET_PROBES" \
  --batch_size "$BATCH_SIZE" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --max_generation_rounds "$MAX_GENERATION_ROUNDS" \
  --max_source_probes "$MAX_SOURCE_PROBES" \
  --num_shards "$NUM_SHARDS" \
  --shard_id "$SHARD_ID" \
  --grounded_fallback \
  --strict \
  "${EXTRA[@]}" \
  2>&1 | tee "$RPMEM_ROOT/logs/probe_regen_nl_shard${SHARD_ID}.log"

echo "=== hard validate enrichment ==="
"$PYTHON" -m rpmem.training.corpus.validate_enrichment \
  --inputs "$INPUTS" \
  --outputs "$OUTPUT_DIR"/part-*.jsonl \
  --target_probes "$TARGET_PROBES" \
  2>&1 | tee -a "$RPMEM_ROOT/logs/probe_regen_nl_shard${SHARD_ID}.log"

echo "=== audit references ==="
"$PYTHON" -m rpmem.training.corpus.audit_references \
  --inputs "$OUTPUT_DIR"/part-*.jsonl \
  --format probes \
  --output "$OUTPUT_DIR/reference_audit.json" \
  2>&1 | tee -a "$RPMEM_ROOT/logs/probe_regen_nl_shard${SHARD_ID}.log"

echo "DONE -> $OUTPUT_DIR"
