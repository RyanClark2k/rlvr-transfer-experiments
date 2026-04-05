"""BoolMin environment for tinker-cookbook RL training.

Subclasses `ProblemEnv` from tinker-cookbook. The parent's `step()` computes
a binary reward (`format_coef * (correct_format - 1) + correct_answer`); we
override it to emit our continuous quality score from `compute_reward()`
while still calling `check_format` / `check_answer` for metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.rl.problem_env import ProblemEnv, ProblemGroupBuilder
from tinker_cookbook.rl.types import StepResult

from src.data.format import format_prompt
from src.data.truth_table_gen import TruthTable
from src.reward.reward_fn import RewardConfig, compute_reward
from src.solver.espresso_ref import ReferenceSolution
from src.training.instance_stream import LoadedInstance


@dataclass
class BoolMinEnvPayload:
    """Serializable state for a single environment instance."""
    truth_table: TruthTable
    reference: ReferenceSolution
    prompt: str
    reward_config: RewardConfig
    instance_id: str
    tier: str


class BoolMinEnv(ProblemEnv):
    """One instance = one truth-table minimization problem.

    Overrides `step()` to emit our continuous quality-ratio reward (rather
    than the binary default). We still implement the four abstract methods
    so parent-class logging works correctly.
    """

    def __init__(
        self,
        payload: BoolMinEnvPayload,
        renderer: "renderers.Renderer",
        convo_prefix=None,
        format_coef: float = 0.1,
    ) -> None:
        super().__init__(renderer=renderer, convo_prefix=convo_prefix, format_coef=format_coef)
        self.payload = payload
        self._last_breakdown = None  # cached per-episode (single-turn)

    # ---- ProblemEnv abstract methods ---------------------------------------

    def get_question(self) -> str:
        return self.payload.prompt

    def get_reference_answer(self) -> str:
        return self.payload.reference.render()

    def check_format(self, sample_str: str) -> bool:
        self._score(sample_str)
        return bool(self._last_breakdown and self._last_breakdown.parseable)

    def check_answer(self, sample_str: str) -> bool:
        self._score(sample_str)
        return bool(self._last_breakdown and self._last_breakdown.correct)

    # ---- Override step to emit continuous reward ---------------------------

    async def step(self, action, *, extra=None) -> StepResult:
        """Emit our continuous `compute_reward` total instead of the binary
        parent-class reward. Keeps parent's logging scaffolding by delegating,
        then replaces the reward field."""
        result = await super().step(action, extra=extra)
        # Parent has already called check_format/check_answer, which scored
        # and cached self._last_breakdown.
        total = self._last_breakdown.total if self._last_breakdown else 0.0
        # Extend metrics with our custom signals.
        metrics = dict(result.metrics)
        if self._last_breakdown is not None:
            metrics["parseable"] = float(self._last_breakdown.parseable)
            metrics["quality_ratio"] = float(self._last_breakdown.quality_ratio or 0.0)
            metrics["model_gates"] = float(self._last_breakdown.model_gates or 0)
            metrics["ref_gates"] = float(self._last_breakdown.ref_gates)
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
            truth_table=self.payload.truth_table,
            model_output=sample_str,
            reference=self.payload.reference,
            config=self.payload.reward_config,
        )


def make_env_payload(
    instance: LoadedInstance, reward_config: RewardConfig,
) -> BoolMinEnvPayload:
    return BoolMinEnvPayload(
        truth_table=instance.truth_table,
        reference=instance.reference,
        prompt=format_prompt(instance.truth_table),
        reward_config=reward_config,
        instance_id=instance.id,
        tier=instance.tier.value,
    )


def make_group_builder(
    payload: BoolMinEnvPayload,
    num_envs: int,
    renderer: "renderers.Renderer",
    format_coef: float = 0.1,
) -> ProblemGroupBuilder:
    """Build a ProblemGroupBuilder that produces `num_envs` identical
    BoolMinEnvs (one per rollout in a GRPO group)."""

    def env_thunk() -> BoolMinEnv:
        return BoolMinEnv(
            payload=payload, renderer=renderer, format_coef=format_coef,
        )

    return ProblemGroupBuilder(
        env_thunk=env_thunk,
        num_envs=num_envs,
        dataset_name=f"boolmin-{payload.tier}",
    )
