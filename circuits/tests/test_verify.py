"""Tests for Boolean expression parser, evaluator, verifier, cost metric."""

from src.data.truth_table_gen import TruthTable
from src.solver.verify import (
    And, Const, Not, Or, Var, Xor,
    count_ast_nodes, evaluate, parse_expression, parse_multi_output,
    render, verify_against_truth_table,
)


# ---- Parser ----------------------------------------------------------------

def test_parse_simple_and():
    e = parse_expression("A & B")
    assert e == And((Var("A"), Var("B")))


def test_parse_with_output_prefix():
    e1 = parse_expression("Y = A & B")
    e2 = parse_expression("A & B")
    assert e1 == e2


def test_parse_nested_parens_and_not():
    e = parse_expression("Y = (A & ~B) | (C & D)")
    assert e == Or((
        And((Var("A"), Not(Var("B")))),
        And((Var("C"), Var("D"))),
    ))


def test_parse_accepts_alt_operators():
    e1 = parse_expression("A and not B or C")
    e2 = parse_expression("A & ~B | C")
    assert e1 == e2
    e3 = parse_expression("A * !B + C")
    assert e3 == e2


def test_parse_xor():
    e = parse_expression("A ^ B")
    assert e == Xor((Var("A"), Var("B")))


def test_parse_precedence():
    # NOT > AND > XOR > OR
    # A | B & C -> A | (B & C)
    assert parse_expression("A | B & C") == Or((Var("A"), And((Var("B"), Var("C")))))
    # A ^ B & C -> A ^ (B & C)
    assert parse_expression("A ^ B & C") == Xor((Var("A"), And((Var("B"), Var("C")))))
    # ~A & B -> (~A) & B
    assert parse_expression("~A & B") == And((Not(Var("A")), Var("B")))


def test_parse_rejects_garbage():
    assert parse_expression("this is not an expression") is None
    assert parse_expression("Y = & & &") is None
    assert parse_expression("") is None


def test_parse_extracts_last_assignment_with_preamble():
    text = "Let me think step by step...\nActually, the answer is:\nY = A | ~B"
    e = parse_expression(text)
    assert e == Or((Var("A"), Not(Var("B"))))


def test_parse_trailing_punctuation():
    assert parse_expression("Y = A & B.") == And((Var("A"), Var("B")))
    assert parse_expression("`Y = A | B`") == Or((Var("A"), Var("B")))


def test_parse_constants():
    assert parse_expression("Y = 1") == Const(True)
    assert parse_expression("Y = 0") == Const(False)


def test_parse_multi_output():
    text = "Y0 = A & B\nY1 = A | B"
    r = parse_multi_output(text, ("Y0", "Y1"))
    assert r is not None
    assert r["Y0"] == And((Var("A"), Var("B")))
    assert r["Y1"] == Or((Var("A"), Var("B")))


def test_parse_multi_output_missing_returns_none():
    text = "Y0 = A & B"
    assert parse_multi_output(text, ("Y0", "Y1")) is None


# ---- Evaluation ------------------------------------------------------------

def test_evaluate_basic():
    e = parse_expression("(A & ~B) | C")
    assert evaluate(e, {"A": True, "B": False, "C": False}) is True
    assert evaluate(e, {"A": False, "B": False, "C": False}) is False
    assert evaluate(e, {"A": False, "B": True, "C": True}) is True


def test_evaluate_xor_chain():
    e = parse_expression("A ^ B ^ C")
    # XOR of 3 vars: true iff odd parity
    for a in (False, True):
        for b in (False, True):
            for c in (False, True):
                expected = (int(a) + int(b) + int(c)) % 2 == 1
                assert evaluate(e, {"A": a, "B": b, "C": c}) is expected


# ---- Verification ----------------------------------------------------------

def _tt_from_func(num_inputs, fn):
    n_rows = 1 << num_inputs
    mask = 0
    for r in range(n_rows):
        bits = [(r >> (num_inputs - 1 - k)) & 1 for k in range(num_inputs)]
        if fn(*bits):
            mask |= 1 << r
    return TruthTable.from_output_ints(num_inputs, [mask])


def test_verify_correct_expression():
    # Y = A | B for 2 inputs
    tt = _tt_from_func(2, lambda a, b: bool(a or b))
    e = parse_expression("Y = A | B")
    assert verify_against_truth_table({"Y": e}, tt) is True


def test_verify_wrong_expression():
    tt = _tt_from_func(2, lambda a, b: bool(a or b))
    e = parse_expression("Y = A & B")
    assert verify_against_truth_table({"Y": e}, tt) is False


def test_verify_unbound_variable_fails():
    tt = _tt_from_func(2, lambda a, b: bool(a))
    e = parse_expression("Y = Q")  # unbound
    assert verify_against_truth_table({"Y": e}, tt) is False


def test_verify_dont_cares():
    # Y: X, 1, 0, X  (rows 0..3 for 2 inputs: AB=00,01,10,11)
    tt = TruthTable(
        num_inputs=2, num_outputs=1,
        input_names=("A", "B"), output_names=("Y",),
        rows=(("X",), (1,), (0,), ("X",)),
    )
    # Any expression that matches rows 01 -> 1, 10 -> 0 works.
    # E.g. Y = ~A & B  (AB=01 -> 1, AB=10 -> 0, AB=00 -> 0[X], AB=11 -> 0[X])
    e = parse_expression("Y = ~A & B")
    assert verify_against_truth_table({"Y": e}, tt) is True
    # And so does Y = B (different on don't-cares)
    e2 = parse_expression("Y = B")
    assert verify_against_truth_table({"Y": e2}, tt) is True


# ---- Cost metric -----------------------------------------------------------

def test_count_ast_nodes():
    # A -> 1
    assert count_ast_nodes(Var("A")) == 1
    # ~A -> 2
    assert count_ast_nodes(Not(Var("A"))) == 2
    # A & B -> 3
    assert count_ast_nodes(And((Var("A"), Var("B")))) == 3
    # (A & ~B) | C -> Or(And(A, Not(B)), C) = 1 + (1 + 1 + (1+1)) + 1 = 6
    e = parse_expression("(A & ~B) | C")
    assert count_ast_nodes(e) == 6


def test_count_ast_nodes_penalizes_redundancy():
    e1 = parse_expression("(A & B)")
    e2 = parse_expression("(A & B) | (A & B)")
    assert count_ast_nodes(e2) > count_ast_nodes(e1)


# ---- Render ----------------------------------------------------------------

def test_render_roundtrips():
    texts = [
        "A & B",
        "A | B",
        "~A",
        "(A & ~B) | (C & D)",
        "A ^ B ^ C",
        "~(A | B) & C",
    ]
    for t in texts:
        e = parse_expression(t)
        r = render(e)
        e2 = parse_expression(r)
        assert e == e2, f"round-trip failed for {t!r}: rendered {r!r}, re-parsed differently"
