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
def test_reward_wrong_fold():
    target = "(((...)))"
    # Random sequence probably doesn't fold to target.
    result = compute_reward(target, "SEQUENCE = AAAAAAAAA")
    assert result.parseable is True
    assert result.seq_valid is True
    # Might get 0 if match < 0.8 or partial if match >= 0.8
    assert 0.0 <= result.total <= 1.1
