"""Difficulty curriculum scheduler.

Phases are step ranges that activate one or more tiers (with optional weights).
Tasks supply their own phase boundaries (see `circuits/configs/*.yaml` and
`rna/configs/*.yaml`).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from rlvr_core.tier import Tier


@dataclass(frozen=True)
class CurriculumPhase:
    start_step: int
    end_step: int
    tiers: tuple[Tier, ...]
    weights: tuple[float, ...] | None = None  # None = uniform over tiers


def active_phase(
    step: int, curriculum: tuple[CurriculumPhase, ...],
) -> CurriculumPhase:
    for phase in curriculum:
        if phase.start_step <= step < phase.end_step:
            return phase
    return curriculum[-1]


def active_tiers(
    step: int, curriculum: tuple[CurriculumPhase, ...],
) -> tuple[Tier, ...]:
    return active_phase(step, curriculum).tiers


def sample_tier(
    step: int, rng: random.Random, curriculum: tuple[CurriculumPhase, ...],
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


def phase_label(step: int, curriculum: tuple[CurriculumPhase, ...]) -> str:
    """Short string describing which phase is active at this step.

    Used in training logs to make curriculum transitions visible.
    """
    phase = active_phase(step, curriculum)
    return "+".join(t.value for t in phase.tiers)
