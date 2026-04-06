"""Tests for RNA reward function (requires ViennaRNA)."""

import pytest

try:
    import RNA
    HAS_VIENNA = True
except ImportError:
    HAS_VIENNA = False

from src.reward.reward_fn import RewardConfig, compute_reward, parse_sequence

# ---- Parsing ---------------------------------------------------------------

def test_parse_sequence_canonical():
    assert parse_sequence("SEQUENCE = AUGCAUGC") == "AUGCAUGC"

def test_parse_sequence_lowercase():
    assert parse_sequence("sequence = augcaugc") == "AUGCAUGC"

def test_parse_sequence_fallback():
    assert parse_sequence("The answer is AUGCAUGCAUGC and more text") == "AUGCAUGCAUGC"

def test_parse_sequence_garbage():
    assert parse_sequence("no rna here") is None

def test_parse_sequence_too_short():
    # Fallback requires >=10 chars
    assert parse_sequence("AUGC") is None

# ---- Reward (requires ViennaRNA) -------------------------------------------

@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_perfect_fold():
    # Known: GGG...CCC folds to (((...)))
    target = "(((...)))"
    result = compute_reward(target, "SEQUENCE = GGGAAACCC")
    assert result.perfect is True
    assert result.total >= 1.0
    assert result.match_fraction == 1.0

@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_wrong_length():
    target = "(((...)))"
    result = compute_reward(target, "SEQUENCE = AUGC")  # 4nt vs 9nt target
    assert result.total == 0.05  # format_reward only
    assert result.seq_valid is False

@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_unparseable():
    target = "(((...)))"
    result = compute_reward(target, "I don't know")
    assert result.total == 0.0
    assert result.parseable is False

@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_wrong_fold_gets_length_bonus():
    target = "(((...)))"
    # Right length + valid alphabet but folds wrong → stepping-stone reward.
    result = compute_reward(target, "SEQUENCE = AAAAAAAAA")
    assert result.parseable is True
    assert result.seq_valid is True
    # Should get the length_match_reward (0.15) since fold is < 0.8 match.
    assert result.total == pytest.approx(0.15, abs=0.01)


@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_wrong_length_no_length_bonus():
    target = "(((...)))"
    # Wrong length → only format_reward (0.05), NOT length_match_reward.
    result = compute_reward(target, "SEQUENCE = AUGCAUGC")
    assert result.total == pytest.approx(0.05, abs=0.01)
    assert result.seq_valid is False
