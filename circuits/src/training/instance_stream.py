"""Streaming sampler over the pre-generated training pools.

Each tier's JSONL pool (from `scripts.generate_training_pools`) is memory-
mapped as an index of byte offsets so we can random-access instances without
loading 147 MB into RAM. Per training step, the curriculum picks a tier and
we draw an instance from that tier's pool.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

from src.data.difficulty import Tier
from src.data.truth_table_gen import TruthTable
from src.solver.espresso_ref import ReferenceSolution
from src.solver.verify import (
    Expr, parse_expression, parse_multi_output,
)
from src.training.curriculum import CurriculumPhase, sample_tier


@dataclass(frozen=True)
class LoadedInstance:
    id: str
    tier: Tier
    strategy: str
    truth_table: TruthTable
    reference: ReferenceSolution
    density: float
    raw: dict  # original JSON dict, kept for logging

    @classmethod
    def from_json(cls, d: dict) -> "LoadedInstance":
        tt = TruthTable.from_dict(d["truth_table"])
        # Re-parse the stored reference SOP back into Expr form.
        if tt.num_outputs == 1:
            e = parse_expression(d["reference_sop"])
            if e is None:
                raise ValueError(f"could not re-parse reference for {d['id']!r}")
            exprs: dict[str, Expr] = {tt.output_names[0]: e}
        else:
            parsed = parse_multi_output(d["reference_sop"], tt.output_names)
            if parsed is None:
                raise ValueError(f"could not re-parse multi-output reference for {d['id']!r}")
            exprs = parsed
        ref = ReferenceSolution(
            exprs=exprs,
            gate_count=d["reference_ast_nodes"],
            source="espresso-pool",
        )
        return cls(
            id=d["id"],
            tier=Tier(d["tier"]),
            strategy=d["strategy"],
            truth_table=tt,
            reference=ref,
            density=d["density"],
            raw=d,
        )


class JsonlIndex:
    """Byte-offset index over a JSONL file for random access."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.offsets: list[int] = []
        with open(path, "rb") as f:
            offset = 0
            for line in f:
                self.offsets.append(offset)
                offset += len(line)

    def __len__(self) -> int:
        return len(self.offsets)

    def read(self, idx: int) -> dict:
        with open(self.path, "rb") as f:
            f.seek(self.offsets[idx])
            line = f.readline()
        return json.loads(line)


class InstanceStream:
    """Curriculum-aware sampler over per-tier JSONL pools."""

    def __init__(
        self,
        pool_dir: str,
        tiers: tuple[Tier, ...] = (Tier.EASY, Tier.MEDIUM, Tier.HARD),
    ) -> None:
        self.indexes: dict[Tier, JsonlIndex] = {}
        for t in tiers:
            path = os.path.join(pool_dir, f"{t.value}.jsonl")
            if not os.path.exists(path):
                raise FileNotFoundError(f"training pool not found: {path}")
            self.indexes[t] = JsonlIndex(path)

    def sample(
        self,
        step: int,
        curriculum: tuple[CurriculumPhase, ...],
        rng: random.Random,
    ) -> LoadedInstance:
        tier = sample_tier(step, rng, curriculum)
        idx = self.indexes[tier]
        row = idx.read(rng.randrange(len(idx)))
        return LoadedInstance.from_json(row)

    def tier_sizes(self) -> dict[Tier, int]:
        return {t: len(idx) for t, idx in self.indexes.items()}
