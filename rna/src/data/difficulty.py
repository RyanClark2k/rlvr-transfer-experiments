"""RNA difficulty tier definitions.

See experiment.md §"Difficulty Tiers":
    Easy:   20-35nt,   depth 1-2
    Medium: 35-60nt,   depth 2-3
    Hard:   60-100nt,  depth 3-4
    Expert: 100-150nt, depth 4+
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Tier(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXPERT = "expert"


@dataclass(frozen=True)
class TierSpec:
    name: Tier
    length_range: tuple[int, int]       # (min, max) nucleotides
    max_depth_range: tuple[int, int]    # (min, max) nesting depth
    paired_frac_range: tuple[float, float]  # target paired fraction


TIER_SPECS: dict[Tier, TierSpec] = {
    Tier.EASY:   TierSpec(Tier.EASY,   (20, 35),   (1, 2), (0.30, 0.60)),
    Tier.MEDIUM: TierSpec(Tier.MEDIUM, (35, 60),   (2, 3), (0.35, 0.65)),
    Tier.HARD:   TierSpec(Tier.HARD,   (60, 100),  (3, 4), (0.40, 0.70)),
    Tier.EXPERT: TierSpec(Tier.EXPERT, (100, 150), (4, 6), (0.40, 0.70)),
}

TRAINING_TIERS: tuple[Tier, ...] = (Tier.EASY, Tier.MEDIUM, Tier.HARD)
EVAL_TIERS: tuple[Tier, ...] = (Tier.EASY, Tier.MEDIUM, Tier.HARD, Tier.EXPERT)
