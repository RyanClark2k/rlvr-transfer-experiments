"""Difficulty curriculum scheduler.

See experiment.md §"Training Configuration" -> difficulty_curriculum.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.data.difficulty import Tier


@dataclass(frozen=True)
class CurriculumPhase:
    start_step: int
    end_step: int
    tiers: tuple[Tier, ...]
    # Optional sampling weights; None = uniform.
    weights: tuple[float, ...] | None = None


DEFAULT_CURRICULUM: tuple[CurriculumPhase, ...] = (
    CurriculumPhase(0, 1000, (Tier.EASY,)),
    CurriculumPhase(1000, 2500, (Tier.EASY, Tier.MEDIUM)),
    CurriculumPhase(2500, 5000, (Tier.EASY, Tier.MEDIUM, Tier.HARD)),
)


def active_tiers(step: int, curriculum=DEFAULT_CURRICULUM) -> tuple[Tier, ...]:
    """Return the tiers active at this training step."""
    raise NotImplementedError


def sample_tier(step: int, rng_seed: int | None = None, curriculum=DEFAULT_CURRICULUM) -> Tier:
    """Sample a tier from the active set according to phase weights."""
    raise NotImplementedError
