#!/usr/bin/env bash
# Repair polluted JSONL references with DeepSeek API (NL answers only).
# Requires: export DEEPSEEK_API_KEY=...
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RPMEM_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$RPMEM_ROOT"

PYTHON="${PYTHON:-/aistor/sjtu/hpc_stor01/home/sunwenjie/miniconda3/envs/rpmem/bin/python}"
export PYTHONPATH="${RPMEM_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "DEEPSEEK_API_KEY is required" >&2
  exit 2
fi

ROOT="${ROOT:-$RPMEM_ROOT/data/rpmem}"
OUT_ROOT="${OUT_ROOT:-$ROOT/compiler_20k_nl_repaired/v1}"
MODEL="${MODEL:-deepseek-chat}"
BASE_URL="${BASE_URL:-https://api.deepseek.com}"
WORKERS="${WORKERS:-16}"
TARGET="${TARGET:?TARGET required: train20k|event_train|event_eval|packs|mixture|all}"

mkdir -p "$OUT_ROOT" "$RPMEM_ROOT/logs"
run_one() {
  local name="$1" input="$2" output="$3"
  echo "[repair] $name -> $output"
  "$PYTHON" -m rpmem.training.corpus.repair_jsonl_references \
    --input "$input" \
    --output "$output" \
    --model "$MODEL" \
    --base_url "$BASE_URL" \
    --workers "$WORKERS" \
    --max_attempts 3 \
    --resume \
    2>&1 | tee -a "$RPMEM_ROOT/logs/repair_${name}.log"
}

case "$TARGET" in
  train20k)
    run_one train20k "$ROOT/compiler_20k/train.jsonl" "$OUT_ROOT/compiler_20k/train.jsonl"
    ;;
  event_train)
    run_one event_train "$ROOT/compiler_20k_event_split/train.jsonl" "$OUT_ROOT/event_split/train.jsonl"
    ;;
  event_eval)
    mkdir -p "$OUT_ROOT/event_split"
    for split in eval_paraphrase eval_unseen eval_cross; do
      run_one "$split" "$ROOT/compiler_20k_event_split/${split}.jsonl" "$OUT_ROOT/event_split/${split}.jsonl"
    done
    ;;
  packs)
    mkdir -p "$OUT_ROOT/event_split/eval_packs"
    for pack in pack_paraphrase_512 pack_unseen_512 pack_cross_all; do
      run_one "$pack" "$ROOT/compiler_20k_event_split/eval_packs/${pack}.jsonl" \
        "$OUT_ROOT/event_split/eval_packs/${pack}.jsonl"
    done
    # B packs already NL; copy through for a complete bundle.
    for pack in eval_b_perspective eval_b_aggregate eval_b_unanswerable; do
      cp -a "$ROOT/compiler_20k_event_split/eval_packs/${pack}.jsonl" \
        "$OUT_ROOT/event_split/eval_packs/${pack}.jsonl"
    done
    ;;
  mixture)
    run_one mixture "$ROOT/compiler_20k_mixture/train.jsonl" "$OUT_ROOT/mixture/train.jsonl"
    ;;
  all)
    TARGET=train20k bash "$0"
    TARGET=packs bash "$0"
    TARGET=event_train bash "$0"
    TARGET=event_eval bash "$0"
    TARGET=mixture bash "$0"
    ;;
  *)
    echo "unknown TARGET=$TARGET" >&2
    exit 2
    ;;
esac

echo "DONE TARGET=$TARGET OUT_ROOT=$OUT_ROOT"
