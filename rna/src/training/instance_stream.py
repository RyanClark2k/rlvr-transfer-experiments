"""Instance streaming for RNA training.

RNA uses on-the-fly generation rather than pre-generated JSONL pools because:
  - ViennaRNA verification is fast (<5ms per instance)
  - No Espresso-like reference solver that needs pre-computation
  - Structure generation is trivial

However, we ALSO support loading from JSONL pools (for frozen eval sets or
for reproducibility if desired).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from src.data.difficulty import Tier, TierSpec, TIER_SPECS
from src.data.structure_gen import RNAStructure, generate_structure
from src.training.curriculum import CurriculumPhase, sample_tier


@dataclass(frozen=True)
class Instance:
    id: str
    tier: Tier
    structure: RNAStructure

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "tier": self.tier.value,
            "structure": self.structure.to_dict(),
        }


class OnTheFlyStream:
    """Curriculum-aware on-the-fly instance generator."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self._counter = 0

    def sample(self, step: int, curriculum: tuple[CurriculumPhase, ...]) -> Instance:
        tier = sample_tier(step, self.rng, curriculum)
        spec = TIER_SPECS[tier]
        length = self.rng.randint(*spec.length_range)
        max_depth = self.rng.randint(*spec.max_depth_range)
        structure = generate_structure(
            target_length=length, max_depth=max_depth, rng=self.rng,
        )
        inst = Instance(
            id=f"{tier.value}_{self._counter:08d}",
            tier=tier,
            structure=structure,
        )
        self._counter += 1
        return inst


class JsonlStream:
    """Stream from a pre-generated JSONL file (for eval sets)."""

    def __init__(self, path: str) -> None:
        self.instances: list[Instance] = []
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                self.instances.append(Instance(
                    id=d["id"],
                    tier=Tier(d["tier"]),
                    structure=RNAStructure.from_dict(d["structure"]),
                ))

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> Instance:
        return self.instances[idx]
