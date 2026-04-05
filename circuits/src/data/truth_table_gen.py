"""Truth table instance generation.

Generates single-output Boolean function instances via three strategies.
See experiment.md §"Instance Generation" and the user-specified strategy
breakdown in the design conversation:

    Strategy A (random SOP)        -- training, ~50%
    Strategy B (random TT + filter)-- training, ~50%, done in pool generation
                                      via espresso_ref + rejection sampling
    Strategy C (random circuit)    -- eval only, 20-25% of in-domain eval set

Truth-table convention: for an n-input table, row index `r` in [0, 2^n) has
input_names[0] as MSB and input_names[n-1] as LSB. That is:

    assignment[input_names[k]] = bool((r >> (n - 1 - k)) & 1)

Generation is implemented via bitvector arithmetic over length-2^n integers
(each bit = one row). This keeps the module free of dependencies on the
expression parser.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal


Bit = Literal[0, 1]
DontCare = Literal["X"]
Cell = Bit | DontCare


# ---- TruthTable ------------------------------------------------------------

@dataclass(frozen=True)
class TruthTable:
    num_inputs: int
    num_outputs: int
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]  # length 2^num_inputs

    def __post_init__(self) -> None:
        if len(self.input_names) != self.num_inputs:
            raise ValueError("input_names length != num_inputs")
        if len(self.output_names) != self.num_outputs:
            raise ValueError("output_names length != num_outputs")
        if len(self.rows) != (1 << self.num_inputs):
            raise ValueError(f"expected {1 << self.num_inputs} rows, got {len(self.rows)}")
        for row in self.rows:
            if len(row) != self.num_outputs:
                raise ValueError("row width != num_outputs")
            for c in row:
                if c not in (0, 1, "X"):
                    raise ValueError(f"bad cell {c!r}")

    def density(self, output_idx: int = 0) -> float:
        """Fraction of (non-X) rows where output is 1."""
        ones = sum(1 for row in self.rows if row[output_idx] == 1)
        defined = sum(1 for row in self.rows if row[output_idx] != "X")
        return ones / defined if defined else 0.0

    def output_bitstring(self, output_idx: int = 0, dc_as: str = "-") -> str:
        """Render one output column as a string of '0'/'1'/dc_as, row 0 first."""
        return "".join(
            dc_as if (c := row[output_idx]) == "X" else str(c) for row in self.rows
        )

    @classmethod
    def from_output_ints(
        cls,
        num_inputs: int,
        output_masks: list[int],
        dc_mask: int = 0,
        input_names: tuple[str, ...] | None = None,
        output_names: tuple[str, ...] | None = None,
    ) -> "TruthTable":
        """Build a TruthTable from per-output length-2^n bitmasks.

        For each row r, output k is bit r of output_masks[k]. Don't-cares are
        given by a shared `dc_mask` (bit r set -> row r is 'X' for all outputs).
        """
        m = len(output_masks)
        n_rows = 1 << num_inputs
        inputs = input_names or default_input_names(num_inputs)
        outputs = output_names or default_output_names(m)
        rows: list[tuple[Cell, ...]] = []
        for r in range(n_rows):
            if (dc_mask >> r) & 1:
                rows.append(("X",) * m)
            else:
                rows.append(tuple(
                    (1 if (mask >> r) & 1 else 0)  # type: ignore[list-item]
                    for mask in output_masks
                ))
        return cls(
            num_inputs=num_inputs,
            num_outputs=m,
            input_names=inputs,
            output_names=outputs,
            rows=tuple(rows),
        )


    # ---- Serialization (for JSONL pool storage) ---------------------------

    def to_dict(self) -> dict:
        return {
            "num_inputs": self.num_inputs,
            "num_outputs": self.num_outputs,
            "input_names": list(self.input_names),
            "output_names": list(self.output_names),
            "rows": [list(r) for r in self.rows],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TruthTable":
        return cls(
            num_inputs=d["num_inputs"],
            num_outputs=d["num_outputs"],
            input_names=tuple(d["input_names"]),
            output_names=tuple(d["output_names"]),
            rows=tuple(tuple(r) for r in d["rows"]),
        )


def default_input_names(n: int) -> tuple[str, ...]:
    """('A', 'B', ...) for n<=26, else ('X0', 'X1', ...)."""
    if n <= 26:
        return tuple(chr(ord("A") + i) for i in range(n))
    return tuple(f"X{i}" for i in range(n))


def default_output_names(m: int) -> tuple[str, ...]:
    if m == 1:
        return ("Y",)
    return tuple(f"Y{i}" for i in range(m))


# ---- Bitvector helpers -----------------------------------------------------

def _input_masks(num_inputs: int) -> list[int]:
    """Return masks[i] where bit r is set iff input i (0 = MSB) is 1 at row r.

    These are the "columns" of the truth table for each input variable.
    """
    n = num_inputs
    full = (1 << (1 << n)) - 1
    masks: list[int] = []
    for i in range(n):
        mask = 0
        # For input i, bit r is set iff (r >> (n-1-i)) & 1 == 1.
        shift = n - 1 - i
        for r in range(1 << n):
            if (r >> shift) & 1:
                mask |= 1 << r
        masks.append(mask)
    _ = full  # kept for clarity; not used externally
    return masks


def _full_mask(num_inputs: int) -> int:
    return (1 << (1 << num_inputs)) - 1


# ---- Strategy A: random SOP -> truth table --------------------------------

def generate_from_random_sop(
    num_inputs: int,
    num_terms: int,
    literals_per_term: tuple[int, int] = (2, 4),
    rng: random.Random | None = None,
    num_outputs: int = 1,
) -> TruthTable:
    """Sample a random SOP expression of target complexity, return its TT.

    Args:
        num_inputs: n.
        num_terms: number of AND-terms OR'd together.
        literals_per_term: (min, max) literals per product term.
        rng: random source.

    Each product term chooses k variables uniformly at random from the n
    inputs, each polarity flipped with p=0.5. Overlapping/redundant terms are
    allowed (Espresso will simplify them in the reference solution).
    """
    rng = rng or random.Random()
    in_masks = _input_masks(num_inputs)
    full = _full_mask(num_inputs)

    output_masks: list[int] = []
    for _ in range(num_outputs):
        sop_mask = 0
        for _ in range(num_terms):
            k = rng.randint(
                max(1, literals_per_term[0]),
                min(num_inputs, literals_per_term[1]),
            )
            vars_chosen = rng.sample(range(num_inputs), k)
            term = full
            for v in vars_chosen:
                pos = rng.random() < 0.5
                term &= in_masks[v] if pos else (full ^ in_masks[v])
            sop_mask |= term
        output_masks.append(sop_mask)

    return TruthTable.from_output_ints(num_inputs, output_masks)


# ---- Uniform-random TT (raw input to Strategy B) --------------------------

def generate_random(
    num_inputs: int,
    num_outputs: int = 1,
    density: float = 0.5,
    dont_care_prob: float = 0.0,
    rng: random.Random | None = None,
) -> TruthTable:
    """Uniformly random truth table with target output density.

    Each cell is 1 with probability `density`, 0 otherwise; then a coin flip
    with p=dont_care_prob promotes to 'X'. Used as raw input for Strategy B.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError(f"density must be in [0,1], got {density}")
    if not 0.0 <= dont_care_prob <= 1.0:
        raise ValueError(f"dont_care_prob must be in [0,1], got {dont_care_prob}")
    rng = rng or random.Random()
    n_rows = 1 << num_inputs
    output_masks: list[int] = []
    for _ in range(num_outputs):
        mask = 0
        for r in range(n_rows):
            if rng.random() < density:
                mask |= 1 << r
        output_masks.append(mask)
    dc_mask = 0
    if dont_care_prob > 0:
        for r in range(n_rows):
            if rng.random() < dont_care_prob:
                dc_mask |= 1 << r
    return TruthTable.from_output_ints(num_inputs, output_masks, dc_mask=dc_mask)


# ---- Strategy C: random circuit composition -------------------------------

def generate_from_random_circuit(
    num_inputs: int,
    num_gates: int,
    rng: random.Random | None = None,
    gate_types: tuple[str, ...] = ("AND", "OR", "XOR", "NOT"),
) -> TruthTable:
    """Sample a random circuit (DAG of 2-input gates) and return its TT.

    Starts with the `num_inputs` primary-input wires, then repeatedly picks
    two existing wires and applies a random gate, producing a new wire. The
    last wire created is the output.
    """
    rng = rng or random.Random()
    in_masks = _input_masks(num_inputs)
    full = _full_mask(num_inputs)
    wires: list[int] = list(in_masks)
    for _ in range(num_gates):
        op = rng.choice(gate_types)
        if op == "NOT":
            a = rng.randrange(len(wires))
            wires.append(full ^ wires[a])
        else:
            a = rng.randrange(len(wires))
            b = rng.randrange(len(wires))
            if op == "AND":
                wires.append(wires[a] & wires[b])
            elif op == "OR":
                wires.append(wires[a] | wires[b])
            elif op == "XOR":
                wires.append((wires[a] & (full ^ wires[b])) | ((full ^ wires[a]) & wires[b]))
            else:
                raise ValueError(f"unknown gate {op}")
    out = wires[-1]
    return TruthTable.from_output_ints(num_inputs, [out])
