"""Espresso reference solver via PyEDA.

Takes a TruthTable -> returns a minimal sum-of-products as our AST, plus
the AST-node count used for reward scoring.

Note on gate count: we parse Espresso's output with our own parser and count
AST nodes (not PyEDA's internal literal count). This keeps the reward metric
consistent between model output and reference, and lets the model potentially
beat Espresso with a cleverer factorization (it would still need to be
equivalent, which verification enforces).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.data.truth_table_gen import TruthTable
from src.solver.verify import (
    Expr, Const, Or,
    count_ast_nodes, parse_expression, render,
)

if TYPE_CHECKING:
    pass  # pyeda imported lazily inside minimize()


@dataclass(frozen=True)
class ReferenceSolution:
    exprs: dict[str, Expr]
    gate_count: int
    source: str = "espresso"

    def render(self) -> str:
        """Canonical `<name> = <expr>` rendering, one per output."""
        return "\n".join(f"{name} = {render(e)}" for name, e in self.exprs.items())


def minimize(tt: TruthTable) -> ReferenceSolution:
    """Run Espresso on each output of `tt` and return the minimized SOP."""
    # Lazy import so tests that don't need pyeda don't require it installed.
    from pyeda.inter import exprvars, truthtable, espresso_tts

    n = tt.num_inputs
    # PyEDA convention: X[0] is LSB by default. Our convention: input_names[0]
    # is MSB. Create pyeda vars in reverse order so pyeda's X[n-1] corresponds
    # to our input_names[0]. Then we can feed the bitstring in row-MSB order.
    X = exprvars("x", n)

    exprs_out: dict[str, Expr] = {}
    total_nodes = 0
    for out_idx, out_name in enumerate(tt.output_names):
        # Build pyeda TT bit string. pyeda's truthtable maps position r to
        # input assignment (X[0]=bit0(r), X[1]=bit1(r), ...). Our row index r
        # uses input_names[0] as MSB, so input_names[k] corresponds to
        # pyeda variable X[n-1-k]. Because we pass the output at position r
        # unchanged, no permutation of r is needed — we just need to name
        # pyeda's X[i] as input_names[n-1-i] when converting back.
        pyeda_bits: list[str] = [""] * (1 << n)
        for r in range(1 << n):
            c = tt.rows[r][out_idx]
            pyeda_bits[r] = "-" if c == "X" else str(c)
        f = truthtable(X, "".join(pyeda_bits))
        (fm,) = espresso_tts(f)

        # Render pyeda expression and re-parse with our parser for consistency.
        # pyeda str uses lowercase x_0, x_1 ... — we substitute back to our
        # input names (remember the reversal).
        pyeda_str = _pyeda_to_str(fm)
        # Map x[i] -> tt.input_names[n-1-i]
        name_map = {f"x[{i}]": tt.input_names[n - 1 - i] for i in range(n)}
        for k, v in sorted(name_map.items(), key=lambda kv: -len(kv[0])):
            pyeda_str = pyeda_str.replace(k, v)
        expr = parse_expression(pyeda_str)
        if expr is None:
            # Fallback: if pyeda returned a constant or an unusual form, handle.
            expr = _pyeda_fallback_to_expr(fm)
        exprs_out[out_name] = expr
        total_nodes += count_ast_nodes(expr)

    return ReferenceSolution(exprs=exprs_out, gate_count=total_nodes)


def _pyeda_to_str(e) -> str:
    """Render a pyeda expression using our operator set."""
    s = str(e)
    # pyeda uses: Or(...), And(...), Not(x)  OR  textual form with operators
    # Depending on version. Prefer the string form: pyeda 0.29 str() returns
    # things like "Or(And(~x[0], x[1]), And(x[0], ~x[1]))" for SOP.
    # We'll convert function-call form to infix.
    return _pyeda_funcform_to_infix(s)


def _pyeda_funcform_to_infix(s: str) -> str:
    # Minimal converter: handles Or(..., ..., ...) / And(..., ..., ...) / Not(...)
    # Tolerates whitespace.
    i = 0

    def parse():
        nonlocal i
        while i < len(s) and s[i].isspace():
            i += 1
        # Tilde prefix (pyeda's Not literal form): ~x[3]
        if i < len(s) and s[i] == "~":
            i += 1
            return "~" + parse()
        # Identifier / function name
        j = i
        while j < len(s) and (s[j].isalnum() or s[j] in "_[]"):
            j += 1
        name = s[i:j]
        if not name:
            raise ValueError(f"cannot parse pyeda expr at pos {i}: {s!r}")
        i = j
        if i < len(s) and s[i] == "(":
            i += 1  # consume (
            args = []
            while True:
                args.append(parse())
                while i < len(s) and s[i].isspace():
                    i += 1
                if i < len(s) and s[i] == ",":
                    i += 1
                    continue
                if i < len(s) and s[i] == ")":
                    i += 1
                    break
            if name == "Or":
                return "(" + " | ".join(args) + ")"
            if name == "And":
                return "(" + " & ".join(args) + ")"
            if name == "Not":
                return "~" + args[0]
            if name == "Xor":
                return "(" + " ^ ".join(args) + ")"
            # Unknown function — fall through.
            return name + "(" + ",".join(args) + ")"
        return name

    return parse()


def _pyeda_fallback_to_expr(e) -> Expr:
    """Handle constants returned by pyeda (always-0 / always-1 functions)."""
    from pyeda.inter import expr as pyeda_expr  # noqa: F401
    s = str(e).strip()
    if s in ("0", "False"):
        return Const(False)
    if s in ("1", "True"):
        return Const(True)
    # As last resort, return Or() of empty (shouldn't happen).
    raise ValueError(f"cannot convert pyeda expression: {s}")


# ---- Caching ---------------------------------------------------------------

def _tt_hash(tt: TruthTable) -> str:
    payload = {
        "n": tt.num_inputs,
        "m": tt.num_outputs,
        "rows": [list(r) for r in tt.rows],
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def minimize_cached(tt: TruthTable, cache_dir: str | None = None) -> ReferenceSolution:
    if cache_dir is None:
        return minimize(tt)
    os.makedirs(cache_dir, exist_ok=True)
    key = _tt_hash(tt)
    path = os.path.join(cache_dir, f"{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        # Re-parse the cached rendered expressions.
        exprs = {}
        for name, rendered in data["exprs"].items():
            e = parse_expression(rendered)
            if e is None:
                break
            exprs[name] = e
        else:
            return ReferenceSolution(
                exprs=exprs, gate_count=data["gate_count"], source=data.get("source", "espresso")
            )
    sol = minimize(tt)
    with open(path, "w") as f:
        json.dump(
            {
                "exprs": {name: render(e) for name, e in sol.exprs.items()},
                "gate_count": sol.gate_count,
                "source": sol.source,
            },
            f,
        )
    return sol
