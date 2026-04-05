"""Dataset adapter: curriculum-sampled training instances -> EnvGroupBuilders.

tinker-cookbook's RL loop pulls `EnvGroupBuilder` objects from a dataset
interface. Each step consumes `groups_per_batch` builders, and each builder
produces `num_envs = group_size` identical environments (one per rollout).

We implement this as an infinite stream driven by the curriculum.

Uncertainty: the exact dataset interface name in tinker-cookbook may be
`Dataset`, `RLDataset`, `DatasetBuilder`, or similar. See docs/tinker_notes.md.
The duck-typed methods (`get_batch`, `__len__`) match the pattern used in
`tinker_cookbook/recipes/math_rl/train.py`. TODO: verify against installed SDK.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.reward.reward_fn import RewardConfig
from src.training.curriculum import CurriculumPhase
from src.training.env import make_env_payload, make_group_builder
from src.training.instance_stream import InstanceStream


@dataclass
class BoolMinDatasetConfig:
    pool_dir: str
    group_size: int              # rollouts per prompt (G in GRPO)
    reward_config: RewardConfig
    curriculum: tuple[CurriculumPhase, ...]
    format_coef: float = 0.1
    seed: int = 0


class BoolMinDataset:
    """Infinite dataset of curriculum-sampled BoolMin instances."""

    def __init__(self, config: BoolMinDatasetConfig, renderer) -> None:
        self.config = config
        self.renderer = renderer
        self.stream = InstanceStream(pool_dir=config.pool_dir)
        self.rng = random.Random(config.seed)
        self._step = 0

    def get_batch(self, step: int, batch_size: int) -> list:
        """Return `batch_size` EnvGroupBuilders for training step `step`."""
        builders = []
        for _ in range(batch_size):
            inst = self.stream.sample(step=step, curriculum=self.config.curriculum, rng=self.rng)
            payload = make_env_payload(inst, self.config.reward_config)
            builder = make_group_builder(
                payload=payload,
                num_envs=self.config.group_size,
                renderer=self.renderer,
                format_coef=self.config.format_coef,
            )
            builders.append(builder)
        return builders

    def __iter__(self):
        while True:
            yield self.get_batch(self._step, 1)[0]
            self._step += 1
