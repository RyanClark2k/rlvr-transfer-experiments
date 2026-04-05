"""GRPO training loop for BoolMin-RLVR.

Uses tinker (https://github.com/thinking-machines-lab/tinker) for the
on-policy RL machinery. This module is responsible for:

    1. loading the config + base model
    2. constructing a per-step batch by sampling tiers from the curriculum and
       generating fresh TruthTable instances on the fly
    3. formatting prompts, sampling G rollouts per prompt
    4. scoring rollouts (via reward_server or direct function call)
    5. running a GRPO update

See experiment.md §"Training Pipeline".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    # Populated from configs/*.yaml; see experiment.md §"Training Configuration".
    model_name: str
    learning_rate: float
    batch_size: int
    num_generations: int
    max_new_tokens: int
    kl_coeff: float
    entropy_bonus: float
    gradient_steps: int
    warmup_steps: int
    reward_config: dict
    curriculum_config: dict
    output_dir: str


def load_config(path: str) -> TrainConfig:
    raise NotImplementedError


def train(config: TrainConfig) -> None:
    """Main training loop."""
    raise NotImplementedError


def main() -> None:
    """CLI entry point: parse --config arg, call train()."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
