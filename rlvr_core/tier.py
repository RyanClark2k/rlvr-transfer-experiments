"""Difficulty tier enum, shared across tasks.

Each task defines its own `TierSpec` table (BoolMin specs num_inputs/density,
RNA specs length/depth/paired_frac), but the tier labels themselves are the
same four buckets in both: easy / medium / hard / expert.
"""

from __future__ import annotations

from enum import Enum


class Tier(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXPERT = "expert"  # eval-only by convention
