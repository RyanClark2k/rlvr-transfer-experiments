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

def test_parse_echo_format():
    out = "Sequence:  A G G C A U G C A U"
    assert parse_sequence(out) == "AGGCAUGCAU"

def test_parse_echo_with_preamble():
    out = "Let me think...\n\nStructure: . . ( ( ( . . . ) ) )\nSequence:  A A G G G A A A C C C"
    assert parse_sequence(out) == "AAGGGAAACCC"

def test_parse_echo_takes_last():
    out = "Sequence:  A A A\nRevised:\nSequence:  G G G"
    assert parse_sequence(out) == "GGG"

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
def test_reward_wrong_length_padded_and_folded():
    target = "(((...)))"
    result = compute_reward(target, "SEQUENCE = AUGC")  # 4nt vs 9nt, padded to 9
    assert result.seq_valid is False  # original length wrong
    assert result.match_fraction >= 0.0  # but it got folded
    assert result.total > 0.0  # and scored

@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_unparseable():
    target = "(((...)))"
    result = compute_reward(target, "I don't know")
    assert result.total == 0.0
    assert result.parseable is False

@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_wrong_fold_gets_gradient():
    target = "(((...)))"
    # Right length + valid alphabet but folds wrong → smooth reward > 0.
    result = compute_reward(target, "SEQUENCE = AAAAAAAAA")
    assert result.parseable is True
    assert result.seq_valid is True
    assert result.total > 0.0


@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_wrong_length_still_folded():
    target = "(((...)))"
    # Wrong length → padded/trimmed then folded. Gets SOME score, not flat 0.05.
    result = compute_reward(target, "SEQUENCE = AUGCAUGC")
    assert result.parseable is True
    assert result.seq_valid is False  # original length was wrong
    assert result.match_fraction >= 0.0  # got a fold score
    assert result.total > 0.0


@pytest.mark.skipif(not HAS_VIENNA, reason="ViennaRNA not installed")
def test_reward_exact_length_scores_higher():
    target = "(((...)))"
    exact = compute_reward(target, "SEQUENCE = AAAAAAAAA")     # 9nt = exact
    padded = compute_reward(target, "SEQUENCE = AAAAAAA")       # 7nt, padded to 9
    assert exact.total >= padded.total
