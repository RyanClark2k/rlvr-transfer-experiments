"""RNA inverse-folding environment for tinker-cookbook RL training.

Subclasses ProblemEnv with continuous reward from ViennaRNA verification.
Pattern mirrors circuits/src/training/env.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.rl.problem_env import ProblemEnv, ProblemGroupBuilder
from tinker_cookbook.rl.types import StepResult

from src.data.format import format_prompt
from src.data.structure_gen import RNAStructure
from src.reward.reward_fn import RewardConfig, compute_reward


@dataclass
class RNAEnvPayload:
    structure: RNAStructure
    prompt: str
    reward_config: RewardConfig
    instance_id: str
    tier: str


class RNAEnv(ProblemEnv):
    """One instance = one RNA inverse-folding problem."""

    def __init__(
        self,
        payload: RNAEnvPayload,
        renderer: "renderers.Renderer",
        convo_prefix=None,
        format_coef: float = 0.05,
    ) -> None:
        super().__init__(renderer=renderer, convo_prefix=convo_prefix, format_coef=format_coef)
        self.payload = payload
        self._last_breakdown = None

    def get_question(self) -> str:
        return self.payload.prompt

    def get_reference_answer(self) -> str:
        return f"(target structure, length={self.payload.structure.length})"

    def check_format(self, sample_str: str) -> bool:
        self._score(sample_str)
        return bool(self._last_breakdown and self._last_breakdown.parseable)

    def check_answer(self, sample_str: str) -> bool:
        self._score(sample_str)
        return bool(self._last_breakdown and self._last_breakdown.perfect)

    async def step(self, action, *, extra=None) -> StepResult:
        result = await super().step(action, extra=extra)
        total = self._last_breakdown.total if self._last_breakdown else 0.0
        metrics = dict(result.metrics)
        if self._last_breakdown is not None:
            b = self._last_breakdown
            metrics["parseable"] = float(b.parseable)
            metrics["seq_valid"] = float(b.seq_valid)
            metrics["match_fraction"] = b.match_fraction
            metrics["perfect"] = float(b.perfect)
            if b.mfe is not None:
                metrics["mfe"] = b.mfe
        return StepResult(
            reward=float(total),
            episode_done=result.episode_done,
            next_observation=result.next_observation,
            next_stop_condition=result.next_stop_condition,
            metrics=metrics,
            logs=result.logs,
        )

    def _score(self, sample_str: str) -> None:
        if self._last_breakdown is not None:
            return
        self._last_breakdown = compute_reward(
            target_structure=self.payload.structure.dot_bracket,
            model_output=sample_str,
            config=self.payload.reward_config,
        )


def make_env_payload(
    instance_id: str, tier: str, structure: RNAStructure, reward_config: RewardConfig,
) -> RNAEnvPayload:
    return RNAEnvPayload(
        structure=structure,
        prompt=format_prompt(structure),
        reward_config=reward_config,
        instance_id=instance_id,
        tier=tier,
    )


def make_group_builder(
    payload: RNAEnvPayload,
    num_envs: int,
    renderer: "renderers.Renderer",
    format_coef: float = 0.05,
) -> ProblemGroupBuilder:
    def env_thunk() -> RNAEnv:
        return RNAEnv(payload=payload, renderer=renderer, format_coef=format_coef)

    return ProblemGroupBuilder(
        env_thunk=env_thunk,
        num_envs=num_envs,
        dataset_name=f"rna-{payload.tier}",
    )
