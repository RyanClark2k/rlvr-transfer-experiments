"""Difficulty tier definitions.

Per user direction: single-output only in training; multi-output (Expert tier)
is eval-only. Tiers characterize input count and density ranges for random
generation; actual difficulty is measured post-hoc by Espresso gate count.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tier(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXPERT = "expert"  # eval-only


@dataclass(frozen=True)
class TierSpec:
    name: Tier
    num_inputs_range: tuple[int, int]
    num_outputs_range: tuple[int, int]
    density_range: tuple[float, float]
    dont_care_prob: float
    # Target Espresso AST-node count range for Strategy B rejection sampling.
    # Calibrated empirically on uniform-random TTs at density ~0.5 — see
    # scripts/calibrate_tiers.py. Ranges are the ~p10/p90 of the uniform
    # distribution, so Strategy B rejects the extreme 20% tails (trivially
    # minimizable or near-incompressible noise) and keeps the bulk.
    ref_nodes_range: tuple[int, int]


TIER_SPECS: dict[Tier, TierSpec] = {
    Tier.EASY:   TierSpec(Tier.EASY,   (3, 4), (1, 1), (0.3, 0.7), 0.0, (  5,  28)),
    Tier.MEDIUM: TierSpec(Tier.MEDIUM, (5, 6), (1, 1), (0.3, 0.7), 0.0, ( 39, 111)),
    Tier.HARD:   TierSpec(Tier.HARD,   (7, 8), (1, 1), (0.3, 0.7), 0.0, (193, 509)),
    Tier.EXPERT: TierSpec(Tier.EXPERT, (5, 6), (2, 3), (0.3, 0.7), 0.1, ( 60, 220)),
}

TRAINING_TIERS: tuple[Tier, ...] = (Tier.EASY, Tier.MEDIUM, Tier.HARD)
EVAL_TIERS: tuple[Tier, ...] = (Tier.EASY, Tier.MEDIUM, Tier.HARD, Tier.EXPERT)
