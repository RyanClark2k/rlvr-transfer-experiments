"""Tests for the curriculum scheduler."""

from __future__ import annotations

import random

import pytest

from rlvr_core import (
    CurriculumPhase, Tier, active_phase, active_tiers,
    curriculum_from_config, sample_tier,
)
from rlvr_core.curriculum import phase_label


@pytest.fixture
def curr():
    return curriculum_from_config([
        {"start": 0,    "end": 100, "tiers": ["easy"]},
        {"start": 100,  "end": 250, "tiers": ["easy", "medium"]},
        {"start": 250,  "end": 500, "tiers": ["easy", "medium", "hard"]},
    ])


def test_active_phase_picks_right_bucket(curr):
    assert active_phase(0, curr).tiers == (Tier.EASY,)
    assert active_phase(99, curr).tiers == (Tier.EASY,)
    assert active_phase(100, curr).tiers == (Tier.EASY, Tier.MEDIUM)
    assert active_phase(300, curr).tiers == (Tier.EASY, Tier.MEDIUM, Tier.HARD)


def test_active_phase_clamps_past_end(curr):
    # Past the last phase, we stay on it rather than falling off.
    assert active_phase(10_000, curr).tiers == (Tier.EASY, Tier.MEDIUM, Tier.HARD)


def test_active_tiers_unwraps_phase(curr):
    assert active_tiers(50, curr) == (Tier.EASY,)
    assert active_tiers(200, curr) == (Tier.EASY, Tier.MEDIUM)


def test_sample_tier_respects_active_phase(curr):
    rng = random.Random(0)
    # Step 50 -> only EASY available.
    for _ in range(20):
        assert sample_tier(50, rng, curr) == Tier.EASY
    # Step 300 -> any of the three.
    seen = {sample_tier(300, rng, curr) for _ in range(200)}
    assert Tier.HARD in seen
    assert Tier.EASY in seen


def test_sample_tier_honors_weights():
    curr = (CurriculumPhase(
        start_step=0, end_step=100,
        tiers=(Tier.EASY, Tier.HARD),
        weights=(0.0, 1.0),  # always HARD
    ),)
    rng = random.Random(0)
    for _ in range(20):
        assert sample_tier(0, rng, curr) == Tier.HARD


def test_phase_label_renders_active(curr):
    assert phase_label(50, curr) == "easy"
    assert phase_label(150, curr) == "easy+medium"
    assert phase_label(300, curr) == "easy+medium+hard"


def test_curriculum_from_config_supports_weights():
    parsed = curriculum_from_config([
        {"start": 0, "end": 100, "tiers": ["easy", "hard"], "weights": [0.8, 0.2]},
    ])
    assert parsed[0].weights == (0.8, 0.2)
