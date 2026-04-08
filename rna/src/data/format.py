"""Prompt formatting: RNAStructure -> text prompt for the model.

Uses the echo-back format: the model fills in one nucleotide per position,
aligned with the structure characters. This makes length mismatches
structurally impossible — each structure character maps to exactly one
nucleotide in the output.

Space-separated single characters tokenize cleanly on Qwen3 (1 token per
nucleotide: ĠA, ĠG, ĠC, ĠU).
"""

from __future__ import annotations

from src.data.structure_gen import RNAStructure


def format_prompt(structure: RNAStructure) -> str:
    db = structure.dot_bracket
    n = len(db)
    pairs = _find_pairs(db)

    # Spaced structure line.
    spaced_struct = " ".join(db)

    # Pair annotation: which positions pair with which.
    pair_notes = []
    for i, c in enumerate(db):
        pos = i + 1
        if c == "(":
            partner = pairs[i] + 1
            pair_notes.append(f"  Position {pos} pairs with position {partner} (must be complementary: G-C, A-U, or G-U)")
        elif c == ")":
            partner = pairs[i] + 1
            pair_notes.append(f"  Position {pos} pairs with position {partner}")
    pair_annotation = "\n".join(pair_notes)

    # Underscore template, spaced.
    template = " ".join("_" * n)

    return (
        f"Design an RNA sequence of exactly {n} nucleotides that folds into "
        f"this secondary structure:\n"
        f"\n"
        f"Structure: {spaced_struct}\n"
        f"\n"
        f"Paired positions:\n"
        f"{pair_annotation}\n"
        f"\n"
        f"Rules:\n"
        f"- Fill in exactly one nucleotide (A, U, G, or C) per position\n"
        f"- Paired positions must form Watson-Crick (G-C, A-U) or wobble (G-U) base pairs\n"
        f"- The sequence must fold into the target structure as its MFE structure\n"
        f"\n"
        f"Write your answer by filling in the template below (one letter per position, "
        f"space-separated):\n"
        f"\n"
        f"Structure: {spaced_struct}\n"
        f"Sequence:  {template}"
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
