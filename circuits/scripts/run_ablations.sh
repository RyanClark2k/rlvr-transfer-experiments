#!/usr/bin/env bash
# Run all ablation experiments listed in experiment.md §"Ablation Studies".
set -euo pipefail

# Each config is a variant of train_3b.yaml / train_7b.yaml.
# TODO: create configs/ablations/*.yaml.
for cfg in configs/ablations/*.yaml; do
    echo "=== Running ablation: $cfg ==="
    scripts/run_training.sh "$cfg"
done
