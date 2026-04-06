"""Dataset adapter: curriculum-sampled RNA instances -> EnvGroupBuilders."""

from __future__ import annotations

from dataclasses import dataclass

from src.reward.reward_fn import RewardConfig
from src.training.curriculum import CurriculumPhase
from src.training.env import make_env_payload, make_group_builder
from src.training.instance_stream import OnTheFlyStream


@dataclass
class RNADatasetConfig:
    group_size: int
    reward_config: RewardConfig
    curriculum: tuple[CurriculumPhase, ...]
    format_coef: float = 0.05
    seed: int = 0


class RNADataset:
    """Infinite dataset of curriculum-sampled RNA inverse-folding instances."""

    def __init__(self, config: RNADatasetConfig, renderer) -> None:
        self.config = config
        self.renderer = renderer
        self.stream = OnTheFlyStream(seed=config.seed)

    def get_batch(self, step: int, batch_size: int) -> list:
        builders = []
        for _ in range(batch_size):
            inst = self.stream.sample(step=step, curriculum=self.config.curriculum)
            payload = make_env_payload(
                instance_id=inst.id,
                tier=inst.tier.value,
                structure=inst.structure,
                reward_config=self.config.reward_config,
            )
            builder = make_group_builder(
                payload=payload,
                num_envs=self.config.group_size,
                renderer=self.renderer,
                format_coef=self.config.format_coef,
            )
            builders.append(builder)
        return builders
