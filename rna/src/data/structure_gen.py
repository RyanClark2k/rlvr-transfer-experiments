"""Random RNA secondary structure generation in dot-bracket notation.

Generates valid structures with controllable length, nesting depth, and
paired-fraction density. Every generated structure has:
  - Balanced parentheses
  - Minimum hairpin loop size of 3 (thermodynamic constraint)
  - Minimum stem length of 3 base pairs (stability)

See experiment.md §"Instance Generation".
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RNAStructure:
    """A single RNA secondary structure instance."""
    dot_bracket: str
    length: int
    n_paired: int
    n_unpaired: int
    max_depth: int

    @property
    def paired_fraction(self) -> float:
        return self.n_paired / self.length if self.length > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "dot_bracket": self.dot_bracket,
            "length": self.length,
            "n_paired": self.n_paired,
            "n_unpaired": self.n_unpaired,
            "max_depth": self.max_depth,
            "paired_fraction": round(self.paired_fraction, 3),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RNAStructure":
        return cls(
            dot_bracket=d["dot_bracket"],
            length=d["length"],
            n_paired=d["n_paired"],
            n_unpaired=d["n_unpaired"],
            max_depth=d["max_depth"],
        )

    @classmethod
    def from_dot_bracket(cls, db: str) -> "RNAStructure":
        depth = 0
        max_d = 0
        n_paired = 0
        for c in db:
            if c == "(":
                depth += 1
                max_d = max(max_d, depth)
                n_paired += 1
            elif c == ")":
                depth -= 1
                n_paired += 1
        return cls(
            dot_bracket=db,
            length=len(db),
            n_paired=n_paired,
            n_unpaired=len(db) - n_paired,
            max_depth=max_d,
        )


def generate_structure(
    target_length: int,
    min_stem: int = 3,
    max_stem: int = 8,
    min_loop: int = 3,
    max_loop: int = 8,
    min_unpaired_flank: int = 0,
    max_unpaired_flank: int = 5,
    max_depth: int = 4,
    rng: random.Random | None = None,
) -> RNAStructure:
    """Generate a random valid dot-bracket structure near `target_length`.

    Uses a recursive descent: at each level, emit optional unpaired flanks,
    then either a hairpin (at max depth) or nested substructures.
    """
    rng = rng or random.Random()
    db = _generate(
        target_length=target_length,
        min_stem=min_stem, max_stem=max_stem,
        min_loop=min_loop, max_loop=max_loop,
        min_flank=min_unpaired_flank, max_flank=max_unpaired_flank,
        max_depth=max_depth, depth=0, rng=rng,
    )
    return RNAStructure.from_dot_bracket(db)


def _generate(
    target_length: int,
    min_stem: int, max_stem: int,
    min_loop: int, max_loop: int,
    min_flank: int, max_flank: int,
    max_depth: int, depth: int,
    rng: random.Random,
) -> str:
    """Recursive structure builder."""
    if target_length <= 0:
        return ""

    # Minimum possible element: stem(min_stem*2) + loop(min_loop)
    min_element = min_stem * 2 + min_loop
    if target_length < min_element:
        # Not enough room for a stem-loop; emit unpaired.
        return "." * target_length

    parts: list[str] = []
    remaining = target_length

    # Leading unpaired flank.
    flank = min(rng.randint(min_flank, max_flank), remaining - min_element)
    flank = max(0, flank)
    parts.append("." * flank)
    remaining -= flank

    # How many stem-loops to attempt at this level.
    n_elements = 1
    if remaining >= min_element * 2:
        n_elements = rng.randint(1, min(3, remaining // min_element))

    for i in range(n_elements):
        if i == n_elements - 1:
            budget = remaining
        else:
            reserved = min_element * (n_elements - i - 1)
            hi = remaining - reserved
            if hi < min_element:
                # Not enough room for this + subsequent elements; emit unpaired.
                parts.append("." * remaining)
                remaining = 0
                break
            budget = rng.randint(min_element, hi)
        budget = max(budget, min_element)

        max_stem_here = min(max_stem, (budget - min_loop) // 2)
        if max_stem_here < min_stem:
            # Can't fit a stem-loop; emit unpaired.
            parts.append("." * budget)
            remaining -= budget
            continue
        stem_len = rng.randint(min_stem, max_stem_here)
        inner_budget = budget - stem_len * 2

        if depth + 1 >= max_depth or inner_budget <= max_loop:
            # Hairpin loop: just unpaired.
            loop_len = min(inner_budget, rng.randint(min_loop, max_loop))
            inner = "." * loop_len
        else:
            # Recurse: nested substructure inside this stem.
            inner = _generate(
                target_length=inner_budget,
                min_stem=min_stem, max_stem=max_stem,
                min_loop=min_loop, max_loop=max_loop,
                min_flank=0, max_flank=max(0, max_flank - 1),
                max_depth=max_depth, depth=depth + 1,
                rng=rng,
            )

        element = "(" * stem_len + inner + ")" * stem_len
        parts.append(element)
        remaining -= len(element)

        # Inter-element unpaired spacer.
        if i < n_elements - 1 and remaining > min_element:
            spacer = min(rng.randint(1, max(1, max_flank)), remaining - min_element)
            parts.append("." * spacer)
            remaining -= spacer

    # Trailing unpaired.
    if remaining > 0:
        parts.append("." * remaining)

    return "".join(parts)


def is_valid_structure(db: str, min_loop: int = 3, min_stem: int = 1) -> bool:
    """Validate a dot-bracket string: balanced parens, min loop size."""
    stack: list[int] = []
    for i, c in enumerate(db):
        if c == "(":
            stack.append(i)
        elif c == ")":
            if not stack:
                return False
            j = stack.pop()
            if i - j - 1 < min_loop:
                return False
        elif c != ".":
            return False
    return len(stack) == 0
