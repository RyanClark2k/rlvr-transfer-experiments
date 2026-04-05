"""Tests for truth table generation."""

import random

from src.data.truth_table_gen import (
    TruthTable, default_input_names,
    generate_from_random_circuit, generate_from_random_sop, generate_random,
)


def test_default_input_names():
    assert default_input_names(3) == ("A", "B", "C")
    assert default_input_names(4) == ("A", "B", "C", "D")
    assert default_input_names(30)[:2] == ("X0", "X1")


def test_random_density_approx():
    rng = random.Random(0)
    # Large n to get good density estimate.
    tt = generate_random(num_inputs=8, density=0.5, rng=rng)
    d = tt.density()
    assert 0.4 <= d <= 0.6, f"density={d}"


def test_random_seed_reproducible():
    t1 = generate_random(5, density=0.4, rng=random.Random(42))
    t2 = generate_random(5, density=0.4, rng=random.Random(42))
    assert t1.rows == t2.rows


def test_random_dont_cares_produced():
    rng = random.Random(0)
    tt = generate_random(num_inputs=6, density=0.5, dont_care_prob=0.3, rng=rng)
    n_x = sum(1 for row in tt.rows for c in row if c == "X")
    assert n_x > 0


def test_from_random_sop_is_well_formed():
    rng = random.Random(1)
    tt = generate_from_random_sop(num_inputs=4, num_terms=3, rng=rng)
    assert tt.num_inputs == 4
    assert tt.num_outputs == 1
    assert len(tt.rows) == 16
    for row in tt.rows:
        assert row[0] in (0, 1)


def test_from_random_circuit_is_well_formed():
    rng = random.Random(2)
    tt = generate_from_random_circuit(num_inputs=4, num_gates=6, rng=rng)
    assert tt.num_inputs == 4
    assert len(tt.rows) == 16


def test_from_random_sop_multi_output():
    rng = random.Random(3)
    tt = generate_from_random_sop(num_inputs=4, num_terms=3, num_outputs=3, rng=rng)
    assert tt.num_outputs == 3
    assert len(tt.output_names) == 3
    assert all(len(row) == 3 for row in tt.rows)


def test_from_output_ints_row_ordering():
    # n=2, output mask with only bit 2 set means only row 2 (A=1,B=0) is 1.
    tt = TruthTable.from_output_ints(2, [0b0100])
    assert tt.rows[0] == (0,)
    assert tt.rows[1] == (0,)
    assert tt.rows[2] == (1,)
    assert tt.rows[3] == (0,)
