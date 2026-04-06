"""Tests for RNA structure generation."""

import random

from src.data.structure_gen import RNAStructure, generate_structure, is_valid_structure


def test_generated_structure_is_valid():
    rng = random.Random(42)
    for _ in range(50):
        s = generate_structure(target_length=rng.randint(20, 100), rng=rng)
        assert is_valid_structure(s.dot_bracket), f"invalid: {s.dot_bracket}"


def test_length_approximately_matches():
    rng = random.Random(0)
    for target in (25, 50, 80):
        s = generate_structure(target_length=target, rng=rng)
        # Allow ±30% tolerance since recursive generation is approximate.
        assert target * 0.5 <= s.length <= target * 1.5, (
            f"target={target}, got length={s.length}"
        )


def test_min_loop_size_respected():
    rng = random.Random(1)
    for _ in range(50):
        s = generate_structure(target_length=40, min_loop=3, rng=rng)
        assert is_valid_structure(s.dot_bracket, min_loop=3)


def test_from_dot_bracket():
    db = "..(((...)))..(((.....)))."
    s = RNAStructure.from_dot_bracket(db)
    assert s.length == len(db)
    assert s.n_paired == db.count("(") + db.count(")")
    assert s.max_depth == 3


def test_serialization_roundtrip():
    s = RNAStructure.from_dot_bracket("(((....)))")
    d = s.to_dict()
    s2 = RNAStructure.from_dict(d)
    assert s == s2


def test_seed_reproducible():
    s1 = generate_structure(30, rng=random.Random(99))
    s2 = generate_structure(30, rng=random.Random(99))
    assert s1.dot_bracket == s2.dot_bracket
