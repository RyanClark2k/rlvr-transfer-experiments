#!/usr/bin/env bash
# Run the eval suite (in-domain BoolMin + cross-domain reasoning benchmarks)
# against a trained checkpoint, then against the base model for comparison.
#
# Usage:
#   scripts/run_eval.sh tinker://...session/weights/final  Qwen/Qwen3-4B-Instruct-2507
set -euo pipefail

CHECKPOINT="${1:?path to trained Tinker checkpoint (tinker://...)}"
MODEL="${2:-Qwen/Qwen3-4B-Instruct-2507}"
OUTPUT_DIR="${3:-results/eval}"
BENCHMARKS="${BENCHMARKS:-boolmin,math500,gpqa_diamond,ifeval}"

# Trained.
python -m src.eval.run_eval run \
    --model "$MODEL" \
    --checkpoint "$CHECKPOINT" \
    --benchmarks "$BENCHMARKS" \
    --output-dir "$OUTPUT_DIR"

# Base (no --checkpoint).
python -m src.eval.run_eval run \
    --model "$MODEL" \
    --benchmarks "$BENCHMARKS" \
    --output-dir "$OUTPUT_DIR"

# Per-run training-trajectory plots live in analysis/plot_run.py.
