"""Generation of instance pools (training and eval).

For each instance we persist:
    - id, tier, strategy   (provenance)
    - the TruthTable        (serialized)
    - metadata              (density, seed, source params)
    - reference solution    (rendered SOP + AST-node count)

All generation is seeded for reproducibility.

Strategies:
    A: random SOP -> TT                    (training; biased toward SOP-shaped TTs)
    B: random TT -> accept if Espresso's   (training; unbiased)
       node count is in tier.ref_nodes_range
    C: random circuit -> TT                (eval-only; structural variety)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator

from src.data.difficulty import Tier, TierSpec, TIER_SPECS
from src.data.truth_table_gen import (
    TruthTable,
    generate_from_random_circuit,
    generate_from_random_sop,
    generate_random,
)
from src.solver.espresso_ref import minimize
from src.solver.verify import render


@dataclass
class Instance:
    id: str
    tier: str
    strategy: str  # "A" | "B" | "C"
    truth_table: TruthTable
    reference_sop: str
    reference_ast_nodes: int
    density: float
    num_inputs: int
    num_outputs: int
    seed: int
    # Free-form generator parameters for analysis / debugging.
    params: dict

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "tier": self.tier,
            "strategy": self.strategy,
            "num_inputs": self.num_inputs,
            "num_outputs": self.num_outputs,
            "density": self.density,
            "reference_sop": self.reference_sop,
            "reference_ast_nodes": self.reference_ast_nodes,
            "seed": self.seed,
            "params": self.params,
            "truth_table": self.truth_table.to_dict(),
        }


# ---- Strategy A -----------------------------------------------------------

def _sample_strategy_a(spec: TierSpec, rng: random.Random) -> tuple[TruthTable, dict]:
    n = rng.randint(*spec.num_inputs_range)
    m = rng.randint(*spec.num_outputs_range)
    # Number of terms scaled to input count.
    max_terms = max(2, min(2 ** (n - 1), 2 * n))
    num_terms = rng.randint(2, max_terms)
    lits = (max(1, n // 3), max(2, (2 * n) // 3))
    tt = generate_from_random_sop(
        num_inputs=n, num_terms=num_terms, literals_per_term=lits,
        num_outputs=m, rng=rng,
    )
    return tt, {"num_terms": num_terms, "literals_per_term": list(lits), "num_outputs": m}


# ---- Strategy B -----------------------------------------------------------

def _sample_strategy_b(
    spec: TierSpec, rng: random.Random, max_attempts: int = 200,
) -> tuple[TruthTable, dict, int] | None:
    """Rejection-sample a uniform-random TT until Espresso's gate count lands
    in the tier's ref_nodes_range. Returns (tt, params, ref_nodes) or None."""
    lo, hi = spec.ref_nodes_range
    for attempt in range(max_attempts):
        n = rng.randint(*spec.num_inputs_range)
        m = rng.randint(*spec.num_outputs_range)
        density = rng.uniform(*spec.density_range)
        tt = generate_random(
            num_inputs=n,
            num_outputs=m,
            density=density,
            dont_care_prob=spec.dont_care_prob,
            rng=rng,
        )
        # Reject near-constant first output to avoid boundary cases.
        d = tt.density(0)
        if d < 0.15 or d > 0.85:
            continue
        ref = minimize(tt)
        nodes = ref.gate_count
        if lo <= nodes <= hi:
            return tt, {"density": density, "attempt": attempt, "num_outputs": m}, nodes
    return None


# ---- Strategy C -----------------------------------------------------------

def _sample_strategy_c(spec: TierSpec, rng: random.Random) -> tuple[TruthTable, dict]:
    n = rng.randint(*spec.num_inputs_range)
    # Scale number of gates with tier target.
    mid = (spec.ref_nodes_range[0] + spec.ref_nodes_range[1]) // 2
    num_gates = max(2, rng.randint(max(2, mid // 2), max(3, mid)))
    tt = generate_from_random_circuit(num_inputs=n, num_gates=num_gates, rng=rng)
    return tt, {"num_gates": num_gates}


# ---- Top-level generators -------------------------------------------------

def generate_training_pool(
    tier: Tier,
    count: int,
    strategy_mix: dict[str, float] | None = None,
    rng_seed: int = 0,
    id_prefix: str | None = None,
) -> Iterator[Instance]:
    """Yield `count` training instances for the given tier.

    `strategy_mix` maps strategy label -> weight. Defaults to 50/50 A/B.
    """
    mix = strategy_mix or {"A": 0.5, "B": 0.5}
    strategies = list(mix.keys())
    weights = [mix[s] for s in strategies]
    spec = TIER_SPECS[tier]
    prefix = id_prefix or f"{tier.value}"

    # Use a master RNG to draw per-instance seeds (gives stable reruns).
    master = random.Random(rng_seed)
    i = 0
    attempts_skipped = 0
    while i < count:
        seed = master.randrange(2 ** 63)
        rng = random.Random(seed)
        strategy = rng.choices(strategies, weights=weights)[0]

        if strategy == "A":
            tt, params = _sample_strategy_a(spec, rng)
            ref = minimize(tt)
            nodes = ref.gate_count
        elif strategy == "B":
            result = _sample_strategy_b(spec, rng)
            if result is None:
                attempts_skipped += 1
                continue
            tt, params, nodes = result
            ref = minimize(tt)  # re-run for rendering (cached if minimize_cached used)
        elif strategy == "C":
            tt, params = _sample_strategy_c(spec, rng)
            ref = minimize(tt)
            nodes = ref.gate_count
        else:
            raise ValueError(f"unknown strategy {strategy}")

        # Drop trivial outputs (all-0 / all-1) for A and C.
        d = tt.density()
        if d in (0.0, 1.0):
            attempts_skipped += 1
            continue

        inst = Instance(
            id=f"{prefix}_{i:06d}",
            tier=tier.value,
            strategy=strategy,
            truth_table=tt,
            reference_sop=ref.render(),
            reference_ast_nodes=nodes,
            density=d,
            num_inputs=tt.num_inputs,
            num_outputs=tt.num_outputs,
            seed=seed,
            params=params,
        )
        yield inst
        i += 1


def generate_eval_set(
    tier: Tier,
    count: int,
    strategy_c_fraction: float = 0.25,
    rng_seed: int = 0,
    id_prefix: str | None = None,
) -> Iterator[Instance]:
    """Generate an eval set for a tier. The remainder after Strategy C is
    split 50/50 between A and B."""
    c_count = int(count * strategy_c_fraction)
    ab_count = count - c_count
    # A/B mix for the non-C portion:
    yield from generate_training_pool(
        tier=tier, count=ab_count,
        strategy_mix={"A": 0.5, "B": 0.5},
        rng_seed=rng_seed, id_prefix=id_prefix,
    )
    # Strategy C portion:
    master = random.Random(rng_seed + 1)
    spec = TIER_SPECS[tier]
    prefix = id_prefix or f"{tier.value}"
    for i in range(c_count):
        seed = master.randrange(2 ** 63)
        rng = random.Random(seed)
        tt, params = _sample_strategy_c(spec, rng)
        d = tt.density()
        if d in (0.0, 1.0):
            # retry once
            seed = master.randrange(2 ** 63)
            rng = random.Random(seed)
            tt, params = _sample_strategy_c(spec, rng)
            d = tt.density()
        ref = minimize(tt)
        yield Instance(
            id=f"{prefix}_C_{i:05d}",
            tier=tier.value, strategy="C",
            truth_table=tt,
            reference_sop=ref.render(),
            reference_ast_nodes=ref.gate_count,
            density=d,
            num_inputs=tt.num_inputs,
            num_outputs=tt.num_outputs,
            seed=seed,
            params=params,
        )
