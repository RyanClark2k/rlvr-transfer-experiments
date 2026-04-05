#!/usr/bin/env bash
# Full evaluation pipeline: in-domain + cross-domain transfer.
set -euo pipefail

MODEL="${1:?path to trained model}"
BASE_MODEL="${2:?path to base model}"
CONFIG="${3:-configs/eval.yaml}"

python -m src.eval.boolmin_eval --model "$MODEL" --config "$CONFIG"
python -m src.eval.transfer_eval --model "$MODEL" --base "$BASE_MODEL" --config "$CONFIG"
python -c "from src.eval.analysis import aggregate_results, plot_in_domain, plot_transfer_deltas, write_tables; \
s = aggregate_results('results/'); \
plot_in_domain(s, 'results/in_domain.png'); \
plot_transfer_deltas(s, 'results/transfer.png'); \
write_tables(s, 'results/')"
