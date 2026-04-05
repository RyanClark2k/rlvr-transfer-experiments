"""Tests for the reward function."""

import pytest

pytest.importorskip("pyeda.inter")

from src.data.truth_table_gen import TruthTable  # noqa: E402
from src.reward.reward_fn import RewardConfig, compute_reward  # noqa: E402
from src.solver.espresso_ref import minimize  # noqa: E402


def _tt(num_inputs, fn):
    mask = 0
    for r in range(1 << num_inputs):
        bits = [(r >> (num_inputs - 1 - k)) & 1 for k in range(num_inputs)]
        if fn(*bits):
            mask |= 1 << r
    return TruthTable.from_output_ints(num_inputs, [mask])


# Config with no format bonus for clean pass/fail checks.
NO_BONUS = RewardConfig(correctness_weight=1.0, quality_weight=0.5, format_reward=0.0)


def test_reward_unparseable_is_zero():
    tt = _tt(2, lambda a, b: a or b)
    ref = minimize(tt)
    r = compute_reward(tt, "this is not an expression", ref, NO_BONUS)
    assert r.total == 0.0
    assert r.parseable is False
    assert r.correct is False


def test_reward_incorrect_is_zero():
    tt = _tt(2, lambda a, b: a or b)
    ref = minimize(tt)
    r = compute_reward(tt, "Y = A & B", ref, NO_BONUS)
    assert r.total == 0.0
    assert r.parseable is True
    assert r.correct is False


def test_reward_optimal_is_one():
    tt = _tt(2, lambda a, b: a or b)
    ref = minimize(tt)
    # Use the reference's own rendering as "model output".
    r = compute_reward(tt, ref.render(), ref, NO_BONUS)
    assert r.correct is True
    assert r.total == pytest.approx(1.0, abs=1e-9)
    assert r.quality_ratio == 1.0


def test_reward_bigger_circuit_penalized():
    # Truth table: Y = A | B  (Espresso will find 3 nodes: Or(A, B))
    tt = _tt(2, lambda a, b: a or b)
    ref = minimize(tt)
    # Correct but redundant: Y = (A | B) | (A & B)
    model_out = "Y = (A | B) | (A & B)"
    r = compute_reward(tt, model_out, ref, NO_BONUS)
    assert r.correct is True
    assert r.total < 1.0
    assert r.quality_ratio < 1.0


def test_reward_unknown_variables_rejected():
    tt = _tt(2, lambda a, b: a or b)
    ref = minimize(tt)
    # "banana" is parseable as Var but not in inputs; should be rejected.
    r = compute_reward(tt, "banana", ref, NO_BONUS)
    assert r.total == 0.0
    assert r.parseable is False


def test_reward_format_bonus_applied_on_wrong():
    tt = _tt(2, lambda a, b: a or b)
    ref = minimize(tt)
    cfg = RewardConfig(correctness_weight=1.0, quality_weight=0.5, format_reward=0.1)
    r = compute_reward(tt, "Y = A & B", ref, cfg)
    assert r.parseable is True and r.correct is False
    assert r.total == pytest.approx(0.1, abs=1e-9)
