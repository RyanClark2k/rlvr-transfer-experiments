"""Prompt formatting: RNAStructure -> text prompt for the model.

Key design decision: we provide the length explicitly and annotate paired
positions because LLMs cannot reliably count characters in a dot-bracket
string. 75% of failures in the initial smoke test were pure length mismatch.

The annotated format gives the model:
  1. Explicit target length
  2. Each position numbered with its structure character
  3. Which positions pair with which (and must be complementary)
  4. A template showing the output format with the correct number of slots
"""

from __future__ import annotations

from src.data.structure_gen import RNAStructure


def format_prompt(structure: RNAStructure) -> str:
    db = structure.dot_bracket
    n = len(db)
    pairs = _find_pairs(db)

    # Build the position-by-position annotation.
    lines = []
    for i, c in enumerate(db):
        pos = i + 1  # 1-indexed for readability
        if c == "(":
            partner = pairs[i] + 1
            lines.append(f"  {pos:3d}: (  paired with position {partner} — place a base pair (G-C, A-U, or G-U)")
        elif c == ")":
            partner = pairs[i] + 1
            lines.append(f"  {pos:3d}: )  paired with position {partner}")
        else:
            lines.append(f"  {pos:3d}: .  unpaired — any nucleotide")

    annotation = "\n".join(lines)

    # Build a template with underscores to make length unambiguous.
    template = "_" * n

    return (
        f"Design an RNA sequence of exactly {n} nucleotides (A, U, G, C) that folds "
        f"into the following secondary structure:\n"
        f"\n"
        f"Target structure ({n} positions):\n"
        f"{db}\n"
        f"\n"
        f"Position guide:\n"
        f"{annotation}\n"
        f"\n"
        f"Rules:\n"
        f"- Your sequence must be exactly {n} characters long\n"
        f"- Paired positions must form Watson-Crick (G-C, A-U) or wobble (G-U) base pairs\n"
        f"- The sequence must fold into the target structure as its minimum free energy (MFE) structure\n"
        f"\n"
        f"Express your answer as: SEQUENCE = <{n} nucleotides>\n"
        f"Template: SEQUENCE = {template}"
    )


def _find_pairs(db: str) -> dict[int, int]:
    """Return {i: j} for each paired position (both directions)."""
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for i, c in enumerate(db):
        if c == "(":
            stack.append(i)
        elif c == ")":
            j = stack.pop()
            pairs[i] = j
            pairs[j] = i
    return pairs
