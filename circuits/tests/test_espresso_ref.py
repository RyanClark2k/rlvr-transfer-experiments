"""Tests for Espresso reference solver (requires pyeda)."""

import random

import pytest

pyeda = pytest.importorskip("pyeda.inter")

from src.data.truth_table_gen import (  # noqa: E402
    TruthTable, generate_from_random_sop,
)
from src.solver.espresso_ref import minimize  # noqa: E402
from src.solver.verify import (  # noqa: E402
    verify_against_truth_table, count_ast_nodes,
)


def _tt_from_func(num_inputs, fn):
    mask = 0
    for r in range(1 << num_inputs):
        bits = [(r >> (num_inputs - 1 - k)) & 1 for k in range(num_inputs)]
        if fn(*bits):
            mask |= 1 << r
    return TruthTable.from_output_ints(num_inputs, [mask])


def test_espresso_matches_input_tt_simple():
    tt = _tt_from_func(3, lambda a, b, c: (a and b) or c)
    sol = minimize(tt)
    assert verify_against_truth_table(sol.exprs, tt)


def test_espresso_matches_input_tt_random():
    rng = random.Random(7)
    for _ in range(10):
        tt = generate_from_random_sop(4, num_terms=3, rng=rng)
        sol = minimize(tt)
        assert verify_against_truth_table(sol.exprs, tt), (
            f"espresso output did not match tt:\n"
            f"  tt.rows = {tt.rows}\n"
            f"  solution = {sol.render()}"
        )


def test_espresso_xor2_has_two_terms():
    # XOR of 2 vars has minimal SOP = A~B + ~AB -> 2 product terms, 7 AST nodes:
    # Or(And(A, Not(B)), And(Not(A), B)) = 1 + (1+1+(1+1)) + (1+(1+1)+1) = 9?
    # Let's just check functional correctness + that node count matches expected.
    tt = _tt_from_func(2, lambda a, b: bool(a ^ b))
    sol = minimize(tt)
    assert verify_against_truth_table(sol.exprs, tt)
    # Expected: Or(And(A, ~B), And(~A, B))
    # = 1 (Or) + [1(And) + 1(A) + 1(Not) + 1(B)] + [1(And) + 1(Not) + 1(A) + 1(B)]
    # = 1 + 4 + 4 = 9
    assert sol.gate_count == 9, f"got {sol.gate_count}: {sol.render()}"


def test_espresso_constant_function():
    # Y = 0 always
    tt = TruthTable.from_output_ints(2, [0])
    sol = minimize(tt)
    assert verify_against_truth_table(sol.exprs, tt)
    assert count_ast_nodes(sol.exprs["Y"]) == 1  # single Const node
