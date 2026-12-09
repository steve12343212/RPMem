#!/usr/bin/env bash
# Stage-2 eval on Ascend NPU for a trained compiler checkpoint.
# Runs PERMA (one variant/user by default), PersonaMem-v2, and PrefEval.
#   CHECKPOINT=... bash scripts/run_stage2_eval_npu.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env_rpmem_npu.sh"
bash "$SCRIPT_DIR/setup_container_deps.sh"

CHECKPOINT="${CHECKPOINT:-$RPMEM_ROOT/outputs/compiler_qwen3_8b_npu_20k_4npu_explicit_nanstop/pytorch_model.bin}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$RPMEM_BASE_MODEL}"
CTX_ENCODER_PATH="${CTX_ENCODER_PATH:-$RPMEM_CTX_ENCODER}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$RPMEM_ROOT/outputs/stage2_eval_4npu_explicit_nanstop}"
BENCHMARKS="${BENCHMARKS:-perma,personamem_v2,prefeval}"
PERMA_DATA_ROOT="${PERMA_DATA_ROOT:-$RPMEM_ROOT/data/rpmem/benchmarks/perma}"
PERMA_VARIANT="${PERMA_VARIANT:-clean_sd}"
PERMA_TEST_USER="${PERMA_TEST_USER:-334}"
FIRST_SESSION_RULE="${FIRST_SESSION_RULE:-gate_zero_state}"
PERSONAMEM_DATA="${PERSONAMEM_DATA:-$RPMEM_ROOT/data/rpmem/benchmarks/personamem_v2/formal_v1}"
PREFEVAL_DATA="${PREFEVAL_DATA:-$RPMEM_ROOT/data/rpmem/benchmarks/prefeval/formal_v1}"

export DEVICE_KIND=npu
export PERMA_DATA_ROOT
export RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN="${RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN:-1}"
unset ASCEND_RT_VISIBLE_DEVICES 2>/dev/null || true

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: CHECKPOINT missing: $CHECKPOINT"
  exit 1
fi

mkdir -p "$OUTPUT_ROOT" "$RPMEM_ROOT/logs"
IFS=',' read -r -a BENCH_ARR <<<"$BENCHMARKS"

echo "=== Stage-2 eval ==="
echo "CHECKPOINT=$CHECKPOINT"
echo "OUTPUT_ROOT=$OUTPUT_ROOT BENCHMARKS=$BENCHMARKS"
echo "BASE=$BASE_MODEL_PATH CTX=$CTX_ENCODER_PATH"
echo "EXPLICIT_ENCODER_CROSS_ATTN=$RPMEM_PERCEIVER_EXPLICIT_ENCODER_CROSS_ATTN"

run_perma() {
  local out="$OUTPUT_ROOT/perma/$PERMA_VARIANT"
  mkdir -p "$out/latents" "$out/fold_$PERMA_TEST_USER"
  echo "[perma] validate data @ $PERMA_DATA_ROOT"
  "$PYTHON" experiments/perma/validate_variants.py --variants "$PERMA_VARIANT"
  echo "[perma] precompute latents -> $out/latents"
  "$PYTHON" experiments/perma/precompute_phase2_latents.py \
    --checkpoint "$CHECKPOINT" \
    --base_model_path "$BASE_MODEL_PATH" \
    --ctx_encoder_path "$CTX_ENCODER_PATH" \
    --variant "$PERMA_VARIANT" \
    --output_dir "$out/latents" \
    --resume \
    --no-use_flash_attn
  echo "[perma] train gate + eval user=$PERMA_TEST_USER"
  "$PYTHON" experiments/perma/run_phase2_fusion.py \
    --checkpoint "$CHECKPOINT" \
    --base_model_path "$BASE_MODEL_PATH" \
    --ctx_encoder_path "$CTX_ENCODER_PATH" \
    --variant "$PERMA_VARIANT" \
    --emb_dir "$out/latents" \
    --method cmp_gate \
    --test_user "$PERMA_TEST_USER" \
    --output_dir "$out/fold_$PERMA_TEST_USER" \
    --first-session-rule "$FIRST_SESSION_RULE" \
    --skip_completed \
    --no-use_flash_attn
  echo "[perma] DONE -> $out/fold_$PERMA_TEST_USER"
}

run_personamem() {
  local out="$OUTPUT_ROOT/personamem_v2"
  mkdir -p "$out/latents" "$out/gate"
  echo "[personamem_v2] precompute -> $out/latents"
  "$PYTHON" experiments/personamem_v2/precompute_phase2_latents.py \
    --checkpoint "$CHECKPOINT" \
    --data-root "$PERSONAMEM_DATA" \
    --output-dir "$out/latents" \
    --base-model-path "$BASE_MODEL_PATH" \
    --ctx-encoder-path "$CTX_ENCODER_PATH" \
    --resume \
    --no-use-flash-attn
  echo "[personamem_v2] train gate"
  "$PYTHON" experiments/personamem_v2/train_cmp_gate.py \
    --checkpoint "$CHECKPOINT" \
    --data-root "$PERSONAMEM_DATA" \
    --latent-root "$out/latents" \
    --base-model-path "$BASE_MODEL_PATH" \
    --ctx-encoder-path "$CTX_ENCODER_PATH" \
    --output-dir "$out/gate" \
    --first-session-rule "$FIRST_SESSION_RULE" \
    --resume \
    --no-use-flash-attn
  echo "[personamem_v2] run_eval"
  "$PYTHON" experiments/personamem_v2/run_eval.py \
    --method rpmem \
    --checkpoint "$CHECKPOINT" \
    --data-root "$PERSONAMEM_DATA" \
    --base-model-path "$BASE_MODEL_PATH" \
    --ctx-encoder-path "$CTX_ENCODER_PATH" \
    --canonical-latent-root "$out/latents" \
    --gate "$out/gate/gate.pt" \
    --output "$out/results.jsonl" \
    --skip-completed \
    --no-use-flash-attn
  echo "[personamem_v2] DONE -> $out/results.jsonl"
}

run_prefeval() {
  local out="$OUTPUT_ROOT/prefeval"
  mkdir -p "$out/latents" "$out/gate"
  echo "[prefeval] precompute -> $out/latents"
  "$PYTHON" experiments/prefeval/precompute_phase2_latents.py \
    --checkpoint "$CHECKPOINT" \
    --data-root "$PREFEVAL_DATA" \
    --output-dir "$out/latents" \
    --base-model-path "$BASE_MODEL_PATH" \
    --ctx-encoder-path "$CTX_ENCODER_PATH" \
    --resume \
    --no-use-flash-attn
  echo "[prefeval] train gate"
  "$PYTHON" experiments/prefeval/train_cmp_gate.py \
    --checkpoint "$CHECKPOINT" \
    --data-root "$PREFEVAL_DATA" \
    --latent-root "$out/latents" \
    --base-model-path "$BASE_MODEL_PATH" \
    --ctx-encoder-path "$CTX_ENCODER_PATH" \
    --output-dir "$out/gate" \
    --first-session-rule "$FIRST_SESSION_RULE" \
    --resume \
    --no-use-flash-attn
  echo "[prefeval] run_eval"
  "$PYTHON" experiments/prefeval/run_eval.py \
    --method rpmem \
    --checkpoint "$CHECKPOINT" \
    --data-root "$PREFEVAL_DATA" \
    --base-model-path "$BASE_MODEL_PATH" \
    --ctx-encoder-path "$CTX_ENCODER_PATH" \
    --session-latent-root "$out/latents" \
    --gate "$out/gate/gate.pt" \
    --output "$out/results.jsonl" \
    --skip-completed \
    --no-use-flash-attn
  echo "[prefeval] DONE -> $out/results.jsonl"
}

for b in "${BENCH_ARR[@]}"; do
  case "$b" in
    perma) run_perma ;;
    personamem_v2) run_personamem ;;
    prefeval) run_prefeval ;;
    *) echo "ERROR: unknown benchmark '$b'"; exit 1 ;;
  esac
done

echo "ALL DONE -> $OUTPUT_ROOT"
