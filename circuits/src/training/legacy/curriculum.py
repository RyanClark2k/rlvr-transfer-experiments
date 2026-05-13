"""Difficulty curriculum scheduler.

Per experiment.md §"Training Configuration":
    phase_1: [0, 1000]       Easy only
    phase_2: [1000, 2500]    Easy + Medium
    phase_3: [2500, 5000]    Easy + Medium + Hard
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.data.difficulty import Tier


@dataclass(frozen=True)
class CurriculumPhase:
    start_step: int
    end_step: int
    tiers: tuple[Tier, ...]
    weights: tuple[float, ...] | None = None  # None = uniform over tiers


DEFAULT_CURRICULUM: tuple[CurriculumPhase, ...] = (
    CurriculumPhase(0, 1000, (Tier.EASY,)),
    CurriculumPhase(1000, 2500, (Tier.EASY, Tier.MEDIUM)),
    CurriculumPhase(2500, 5000, (Tier.EASY, Tier.MEDIUM, Tier.HARD)),
)


def active_phase(step: int, curriculum: tuple[CurriculumPhase, ...] = DEFAULT_CURRICULUM) -> CurriculumPhase:
    for phase in curriculum:
        if phase.start_step <= step < phase.end_step:
            return phase
    return curriculum[-1]  # past the end: stay on the last phase


def active_tiers(step: int, curriculum: tuple[CurriculumPhase, ...] = DEFAULT_CURRICULUM) -> tuple[Tier, ...]:
    return active_phase(step, curriculum).tiers


def sample_tier(
    step: int,
    rng: random.Random,
    curriculum: tuple[CurriculumPhase, ...] = DEFAULT_CURRICULUM,
) -> Tier:
    phase = active_phase(step, curriculum)
    if phase.weights is None:
        return rng.choice(phase.tiers)
    return rng.choices(phase.tiers, weights=phase.weights)[0]


def curriculum_from_config(phases_cfg: list[dict]) -> tuple[CurriculumPhase, ...]:
    """Parse YAML config form:
        phases:
          - { start: 0,    end: 1000, tiers: [easy] }
          - { start: 1000, end: 2500, tiers: [easy, medium] }
    """
    out = []
    for p in phases_cfg:
        tiers = tuple(Tier(t) for t in p["tiers"])
        weights = tuple(p["weights"]) if "weights" in p else None
        out.append(CurriculumPhase(
            start_step=p["start"], end_step=p["end"],
            tiers=tiers, weights=weights,
        ))
    return tuple(out)
