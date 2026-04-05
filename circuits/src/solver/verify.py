"""Boolean expression parser, evaluator, and truth-table verifier.

Permissive parsing of model output — the training signal is too valuable to
discard over surface notation. Accepted operators:

    NOT: ~  !  not  NOT
    AND: &  *  and  AND
    XOR: ^          xor  XOR
    OR:  |  +  or   OR

Precedence (tightest first): NOT > AND > XOR > OR. Parentheses override.
Implicit-AND via adjacency (e.g. "AB" for "A&B") is NOT supported because it
conflicts with multi-char variable names.

Answer extraction: the full model output is scanned for `<name> = <expr>`
assignments, and the last match per output name is used. This lets the model
ramble before committing to an answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

from src.data.truth_table_gen import TruthTable


# ---- AST -------------------------------------------------------------------

@dataclass(frozen=True)
class Var:
    name: str

@dataclass(frozen=True)
class Not:
    x: "Expr"

@dataclass(frozen=True)
class And:
    xs: tuple["Expr", ...]  # n-ary, len >= 2

@dataclass(frozen=True)
class Or:
    xs: tuple["Expr", ...]  # n-ary, len >= 2

@dataclass(frozen=True)
class Xor:
    xs: tuple["Expr", ...]  # n-ary, len >= 2

@dataclass(frozen=True)
class Const:
    value: bool  # 0 / 1 literal

Expr = Union[Var, Not, And, Or, Xor, Const]


class ParseError(ValueError):
    pass


# ---- Tokenizer -------------------------------------------------------------

# Token kinds: LPAREN, RPAREN, NOT, AND, OR, XOR, VAR, CONST, EOF
_KEYWORDS = {
    "and": "AND", "AND": "AND",
    "or":  "OR",  "OR":  "OR",
    "not": "NOT", "NOT": "NOT",
    "xor": "XOR", "XOR": "XOR",
    "true": "CONST_T", "True": "CONST_T", "TRUE": "CONST_T",
    "false": "CONST_F", "False": "CONST_F", "FALSE": "CONST_F",
}

_SYMBOLS = {
    "&": "AND", "*": "AND",
    "|": "OR",  "+": "OR",
    "~": "NOT", "!": "NOT",
    "^": "XOR",
    "(": "LPAREN", ")": "RPAREN",
}

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _tokenize(src: str) -> list[tuple[str, str]]:
    """Return list of (kind, text)."""
    toks: list[tuple[str, str]] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c in _SYMBOLS:
            toks.append((_SYMBOLS[c], c))
            i += 1
            continue
        if c == "0":
            toks.append(("CONST_F", "0")); i += 1; continue
        if c == "1":
            toks.append(("CONST_T", "1")); i += 1; continue
        m = _IDENT_RE.match(src, i)
        if m:
            word = m.group(0)
            if word in _KEYWORDS:
                toks.append((_KEYWORDS[word], word))
            else:
                toks.append(("VAR", word))
            i = m.end()
            continue
        raise ParseError(f"unexpected character {c!r} at position {i}")
    toks.append(("EOF", ""))
    return toks


# ---- Recursive-descent parser ---------------------------------------------
#
# expr    := or_expr
# or_expr := xor_expr (OR xor_expr)*
# xor_expr:= and_expr (XOR and_expr)*
# and_expr:= not_expr (AND not_expr)*
# not_expr:= NOT not_expr | atom
# atom    := LPAREN expr RPAREN | VAR | CONST

class _Parser:
    def __init__(self, toks: list[tuple[str, str]]) -> None:
        self.toks = toks
        self.pos = 0

    def peek(self) -> tuple[str, str]:
        return self.toks[self.pos]

    def eat(self, kind: str) -> tuple[str, str]:
        tok = self.toks[self.pos]
        if tok[0] != kind:
            raise ParseError(f"expected {kind}, got {tok}")
        self.pos += 1
        return tok

    def parse(self) -> Expr:
        e = self.parse_or()
        if self.peek()[0] != "EOF":
            raise ParseError(f"trailing tokens: {self.toks[self.pos:]!r}")
        return e

    def parse_or(self) -> Expr:
        terms = [self.parse_xor()]
        while self.peek()[0] == "OR":
            self.eat("OR")
            terms.append(self.parse_xor())
        return terms[0] if len(terms) == 1 else Or(tuple(terms))

    def parse_xor(self) -> Expr:
        terms = [self.parse_and()]
        while self.peek()[0] == "XOR":
            self.eat("XOR")
            terms.append(self.parse_and())
        return terms[0] if len(terms) == 1 else Xor(tuple(terms))

    def parse_and(self) -> Expr:
        terms = [self.parse_not()]
        while self.peek()[0] == "AND":
            self.eat("AND")
            terms.append(self.parse_not())
        return terms[0] if len(terms) == 1 else And(tuple(terms))

    def parse_not(self) -> Expr:
        if self.peek()[0] == "NOT":
            self.eat("NOT")
            return Not(self.parse_not())
        return self.parse_atom()

    def parse_atom(self) -> Expr:
        kind, text = self.peek()
        if kind == "LPAREN":
            self.eat("LPAREN")
            e = self.parse_or()
            self.eat("RPAREN")
            return e
        if kind == "VAR":
            self.eat("VAR")
            return Var(text)
        if kind == "CONST_T":
            self.eat("CONST_T")
            return Const(True)
        if kind == "CONST_F":
            self.eat("CONST_F")
            return Const(False)
        raise ParseError(f"unexpected token {self.peek()!r}")


# ---- Answer extraction -----------------------------------------------------

# Match "<NAME> = ..." where NAME is an identifier that is plausibly the
# output symbol. We grab greedy up to end-of-line; callers strip punctuation.
_ASSIGN_RE = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:=|:=)\s*(?P<rhs>[^\n\r]+)"
)

_STRIP_TRAILING = ".,;:`\"' \t"


def _extract_assignments(text: str) -> dict[str, str]:
    """Return {name: rhs_string} keeping the LAST assignment per name."""
    out: dict[str, str] = {}
    for m in _ASSIGN_RE.finditer(text):
        name = m.group("name")
        # Skip obvious non-output keywords.
        if name.lower() in {"and", "or", "not", "xor", "true", "false"}:
            continue
        rhs = m.group("rhs").strip().rstrip(_STRIP_TRAILING)
        # Strip leading backticks / bold / quotes.
        rhs = rhs.lstrip(_STRIP_TRAILING)
        # Drop trailing parenthetical comments like "(simplified)".
        # Only if balanced: check paren balance and trim if unbalanced tail.
        out[name] = rhs
    return out


def parse_expression(text: str, output_name: str | None = None) -> Expr | None:
    """Parse a single Boolean expression from raw model output.

    If `output_name` is given, extract the RHS of `<output_name> = ...`.
    Otherwise, parse the whole text as an expression, or (if it contains `=`)
    take the last assignment's RHS.
    """
    # Try direct parse first (whole string).
    candidate: str | None = None

    assignments = _extract_assignments(text)
    if output_name is not None:
        candidate = assignments.get(output_name)
    elif assignments:
        # Default output name heuristic: single-letter starting with Y/F/Z/O.
        for preferred in ("Y", "F", "Z", "O", "out"):
            if preferred in assignments:
                candidate = assignments[preferred]
                break
        if candidate is None:
            # Take last assignment seen.
            candidate = next(reversed(assignments.values()))

    if candidate is None:
        candidate = text.strip().rstrip(_STRIP_TRAILING).lstrip(_STRIP_TRAILING)

    return _try_parse(candidate)


def _try_parse(s: str) -> Expr | None:
    if not s:
        return None
    # Try a few progressive trimmings if parse fails — model may append junk.
    attempts = [s]
    # Trim to last balanced-paren RHS token chunk.
    # Simpler: try progressively shorter prefixes by dropping trailing tokens.
    for _ in range(3):
        # Strip trailing non-expression chars.
        trimmed = s.rstrip(_STRIP_TRAILING + ")")
        if trimmed != s and trimmed:
            attempts.append(trimmed)
            s = trimmed
        else:
            break
    for a in attempts:
        try:
            toks = _tokenize(a)
            return _Parser(toks).parse()
        except ParseError:
            continue
    return None


def parse_multi_output(text: str, output_names: tuple[str, ...]) -> dict[str, Expr] | None:
    """Parse a multi-output answer. Returns None if any expected output name
    is missing or any RHS fails to parse."""
    assignments = _extract_assignments(text)
    out: dict[str, Expr] = {}
    for name in output_names:
        if name not in assignments:
            return None
        expr = _try_parse(assignments[name])
        if expr is None:
            return None
        out[name] = expr
    return out


# ---- Evaluation ------------------------------------------------------------

def evaluate(expr: Expr, assignment: dict[str, bool]) -> bool:
    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Var):
        if expr.name not in assignment:
            raise KeyError(f"unbound variable {expr.name!r}")
        return assignment[expr.name]
    if isinstance(expr, Not):
        return not evaluate(expr.x, assignment)
    if isinstance(expr, And):
        return all(evaluate(c, assignment) for c in expr.xs)
    if isinstance(expr, Or):
        return any(evaluate(c, assignment) for c in expr.xs)
    if isinstance(expr, Xor):
        acc = False
        for c in expr.xs:
            acc ^= evaluate(c, assignment)
        return acc
    raise TypeError(f"unknown expr {expr!r}")


def verify_against_truth_table(
    exprs: dict[str, Expr],
    tt: TruthTable,
) -> bool:
    """Return True iff exprs match tt on every row (don't-cares always match).

    `exprs` must cover every output name in `tt`. Unbound variables (names in
    expr but not in tt.input_names) cause verification to fail."""
    if set(exprs.keys()) != set(tt.output_names):
        return False
    input_names = tt.input_names
    n = tt.num_inputs
    for row_idx, row in enumerate(tt.rows):
        # Build assignment: input_names[0] is MSB of row_idx.
        assignment = {
            name: bool((row_idx >> (n - 1 - k)) & 1)
            for k, name in enumerate(input_names)
        }
        for out_idx, out_name in enumerate(tt.output_names):
            expected = row[out_idx]
            if expected == "X":
                continue
            try:
                actual = evaluate(exprs[out_name], assignment)
            except KeyError:
                return False
            if bool(expected) != actual:
                return False
    return True


# ---- Cost metric -----------------------------------------------------------

def variables_used(expr: Expr) -> set[str]:
    """Return the set of variable names referenced by the expression."""
    if isinstance(expr, Const):
        return set()
    if isinstance(expr, Var):
        return {expr.name}
    if isinstance(expr, Not):
        return variables_used(expr.x)
    if isinstance(expr, (And, Or, Xor)):
        out: set[str] = set()
        for c in expr.xs:
            out |= variables_used(c)
        return out
    raise TypeError(f"unknown expr {expr!r}")


def count_ast_nodes(expr: Expr) -> int:
    """Total AST node count. Each operator and each leaf is 1.

    Examples:
        A            -> 1
        ~A           -> 2
        A & B        -> 3  (And, A, B)
        (A & ~B) | C -> 6  (Or, And, A, Not, B, C)
    """
    if isinstance(expr, (Var, Const)):
        return 1
    if isinstance(expr, Not):
        return 1 + count_ast_nodes(expr.x)
    if isinstance(expr, (And, Or, Xor)):
        return 1 + sum(count_ast_nodes(c) for c in expr.xs)
    raise TypeError(f"unknown expr {expr!r}")


# Keep old name as alias so reward code reads naturally.
count_gates = count_ast_nodes


def count_gates_multi(exprs: dict[str, Expr]) -> int:
    """Sum of AST nodes across outputs (no CSE discount)."""
    return sum(count_ast_nodes(e) for e in exprs.values())


# ---- Rendering (for reference solutions, debug) ---------------------------

def render(expr: Expr) -> str:
    """Render an AST in canonical `& | ~` notation."""
    return _render(expr, parent_prec=0)


_PREC = {"OR": 1, "XOR": 2, "AND": 3, "NOT": 4, "ATOM": 5}

def _render(e: Expr, parent_prec: int) -> str:
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Const):
        return "1" if e.value else "0"
    if isinstance(e, Not):
        s = "~" + _render(e.x, _PREC["NOT"])
        return s
    if isinstance(e, And):
        s = " & ".join(_render(c, _PREC["AND"]) for c in e.xs)
        return f"({s})" if parent_prec > _PREC["AND"] else s
    if isinstance(e, Xor):
        s = " ^ ".join(_render(c, _PREC["XOR"]) for c in e.xs)
        return f"({s})" if parent_prec > _PREC["XOR"] else s
    if isinstance(e, Or):
        s = " | ".join(_render(c, _PREC["OR"]) for c in e.xs)
        return f"({s})" if parent_prec > _PREC["OR"] else s
    raise TypeError(f"unknown expr {e!r}")
