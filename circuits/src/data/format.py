"""Prompt formatting: TruthTable -> text prompt shown to the model.

Canonical notation is `& | ~` (the parser accepts many more variants). The
example in the prompt shows the canonical form so the model has a target.
"""

from __future__ import annotations

from src.data.truth_table_gen import TruthTable


def format_prompt(tt: TruthTable) -> str:
    n = tt.num_inputs
    m = tt.num_outputs
    input_list = ", ".join(tt.input_names)
    output_list = ", ".join(tt.output_names)
    s = "s" if m > 1 else ""
    table = format_table_ascii(tt)
    answer_goal, answer_fmt = _answer_spec(tt.output_names)
    return (
        f"Given the following truth table for a Boolean function with {n} "
        f"input{'s' if n > 1 else ''} ({input_list}) and {m} output{s} "
        f"({output_list}):\n\n"
        f"{table}\n\n"
        f"Find a minimal sum-of-products Boolean expression for {answer_goal}.\n"
        f"Express your answer as: {answer_fmt}\n"
        f"Use & for AND, | for OR, ~ for NOT. "
        f"Example: Y = (A & ~B) | (C & D)"
    )


def _answer_spec(output_names: tuple[str, ...]) -> tuple[str, str]:
    if len(output_names) == 1:
        o = output_names[0]
        return o, f"{o} = <expression>"
    goal = " and ".join(output_names)
    fmt = "\n".join(f"{o} = <expression>" for o in output_names)
    return goal, fmt


def format_table_ascii(tt: TruthTable) -> str:
    in_header = " ".join(tt.input_names)
    out_header = " ".join(tt.output_names)
    header = f"{in_header} | {out_header}"
    lines = [header]
    n = tt.num_inputs
    for r, row in enumerate(tt.rows):
        in_bits = " ".join(str((r >> (n - 1 - k)) & 1) for k in range(n))
        out_bits = " ".join(str(c) for c in row)
        lines.append(f"{in_bits} | {out_bits}")
    return "\n".join(lines)
