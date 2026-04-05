#!/usr/bin/env bash
# Launch BoolMin-RLVR training.
set -euo pipefail

CONFIG="${1:-configs/train_3b.yaml}"

# Start reward server in background.
python -m src.reward.reward_server --config "$CONFIG" &
REWARD_PID=$!
trap "kill $REWARD_PID" EXIT

# Launch training loop.
python -m src.training.grpo_train --config "$CONFIG"
