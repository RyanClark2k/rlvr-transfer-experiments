"""Tests for the shared metric extraction.

The trajectory shape is duck-typed: anything with `.trajectories_G`,
`.final_rewards_G`, `.transitions[*].{ob.length, ac.tokens, ac.stop_reason,
reward, metrics}` works. Tinker provides these natively; here we synthesize
them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from rlvr_core import RunTotals, StepStats, compute_cost, extract_step_stats


@dataclass
class FakeAction:
    tokens: list
    stop_reason: str


@dataclass
class FakeObs:
    length: int


@dataclass
class FakeTransition:
    ob: object
    ac: object
    reward: float
    metrics: dict


@dataclass
class FakeTraj:
    transitions: list


@dataclass
class FakeGroup:
    trajectories_G: list
    final_rewards_G: list


def _trans(reward: float, metrics: dict, prompt_len: int = 50, sample_tokens: int = 20):
    return FakeTransition(
        ob=FakeObs(length=prompt_len),
        ac=FakeAction(tokens=list(range(sample_tokens)), stop_reason="stop"),
        reward=reward,
        metrics=metrics,
    )


def test_extract_step_stats_averages_task_metrics():
    groups = [FakeGroup(
        trajectories_G=[
            FakeTraj(transitions=[_trans(0.5, {"correct": 1.0, "quality_ratio": 0.8})]),
            FakeTraj(transitions=[_trans(0.3, {"correct": 0.0})]),
        ],
        final_rewards_G=[0.5, 0.3],
    )]
    stats = extract_step_stats(
        step=5, dt_sec=1.0,
        model_name="Qwen/Qwen3-4B-Instruct-2507", traj_groups=groups,
    )
    assert stats.n_trajectories == 2
    assert stats.reward_mean == pytest.approx(0.8)  # 0.5+0.5 and 0.3+0.3
    assert stats.task_metrics["correct"] == pytest.approx(0.5)
    # quality_ratio was only present in one transition -> mean of one is itself
    assert stats.task_metrics["quality_ratio"] == pytest.approx(0.8)


def test_extract_step_stats_picks_up_arbitrary_task_keys():
    """New tasks should be able to emit any float metric and have it logged
    without changes to rlvr_core."""
    groups = [FakeGroup(
        trajectories_G=[
            FakeTraj(transitions=[_trans(1.0, {"novel_metric": 0.42, "another": 0.99})]),
        ],
        final_rewards_G=[1.0],
    )]
    stats = extract_step_stats(
        step=0, dt_sec=1.0,
        model_name="Qwen/Qwen3-4B-Instruct-2507", traj_groups=groups,
    )
    assert stats.task_metrics["novel_metric"] == pytest.approx(0.42)
    assert stats.task_metrics["another"] == pytest.approx(0.99)


def test_extract_step_stats_skips_non_numeric_metrics():
    groups = [FakeGroup(
        trajectories_G=[
            FakeTraj(transitions=[_trans(0.5, {"label": "foo", "score": 0.7})]),
        ],
        final_rewards_G=[0.5],
    )]
    stats = extract_step_stats(
        step=0, dt_sec=1.0,
        model_name="Qwen/Qwen3-4B-Instruct-2507", traj_groups=groups,
    )
    assert "label" not in stats.task_metrics
    assert stats.task_metrics["score"] == pytest.approx(0.7)


def test_extract_step_stats_tracks_truncation():
    """If all rollouts hit max-tokens, hit_length_limit_rate == 1.0."""
    trunc = FakeTransition(
        ob=FakeObs(length=50),
        ac=FakeAction(tokens=list(range(2048)), stop_reason="length"),
        reward=0.0,
        metrics={},
    )
    groups = [FakeGroup(
        trajectories_G=[
            FakeTraj(transitions=[trunc]),
            FakeTraj(transitions=[trunc]),
        ],
        final_rewards_G=[0.0, 0.0],
    )]
    stats = extract_step_stats(
        step=0, dt_sec=1.0,
        model_name="Qwen/Qwen3-4B-Instruct-2507", traj_groups=groups,
    )
    assert stats.hit_length_limit_rate == pytest.approx(1.0)


def test_compute_cost_known_model():
    # 1M prefill + 1M sample + 2M train at $0.07/$0.22/$0.22 per M = 0.51
    cost = compute_cost("Qwen/Qwen3-4B-Instruct-2507", 1_000_000, 1_000_000, 2_000_000, 0)
    assert cost == pytest.approx(0.07 + 0.22 + 0.44)


def test_compute_cost_unknown_model_returns_zero():
    assert compute_cost("some/unknown-model", 1_000_000, 1_000_000, 2_000_000, 0) == 0.0


def test_run_totals_accumulates():
    totals = RunTotals()
    s1 = StepStats(step=0, dt_sec=1.0, prompt_tokens=100, sample_tokens=50,
                   train_tokens=150, cost_usd=0.01)
    s2 = StepStats(step=1, dt_sec=1.0, prompt_tokens=200, sample_tokens=100,
                   train_tokens=300, cost_usd=0.02)
    totals.add(s1)
    totals.add(s2)
    assert totals.total_prompt_tokens == 300
    assert totals.total_sample_tokens == 150
    assert totals.total_train_tokens == 450
    assert totals.total_cost_usd == pytest.approx(0.03)


def test_step_stats_to_dict_flattens_task_metrics():
    s = StepStats(step=7, dt_sec=2.0, reward_mean=0.5)
    s.task_metrics = {"correct": 0.9, "quality_ratio": 0.7}
    s.kl_metrics = {"kl_mean": 0.001}
    d = s.to_dict()
    assert d["correct"] == 0.9
    assert d["quality_ratio"] == 0.7
    assert d["kl_kl_mean"] == 0.001
    assert d["step"] == 7
