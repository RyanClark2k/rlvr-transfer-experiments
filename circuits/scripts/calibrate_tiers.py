"""Empirical difficulty calibration.

Samples random truth tables per tier and reports the distribution of
Espresso AST-node counts. Use this to tune the `ref_nodes_range` bounds
in src/data/difficulty.py.

Usage:
    python -m scripts.calibrate_tiers --samples 200
"""

from __future__ import annotations

import argparse
import random
import statistics
import time

from src.data.difficulty import Tier, TIER_SPECS, TRAINING_TIERS
from src.data.truth_table_gen import generate_random
from src.solver.espresso_ref import minimize


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    print(f"{'tier':8s} {'n_samples':>10s} {'n_in':>5s}  "
          f"{'min':>4s} {'p10':>5s} {'p50':>5s} {'p90':>5s} {'max':>4s}  "
          f"{'avg_sec':>8s}")
    print("-" * 78)
    for tier in TRAINING_TIERS:
        spec = TIER_SPECS[tier]
        rng = random.Random(args.seed + hash(tier.value) % 10000)
        nodes: list[int] = []
        ns: list[int] = []
        t0 = time.time()
        for _ in range(args.samples):
            n = rng.randint(*spec.num_inputs_range)
            density = rng.uniform(*spec.density_range)
            tt = generate_random(
                num_inputs=n, num_outputs=1,
                density=density, dont_care_prob=spec.dont_care_prob, rng=rng,
            )
            d = tt.density()
            if d in (0.0, 1.0):
                continue
            ref = minimize(tt)
            nodes.append(ref.gate_count)
            ns.append(n)
        nodes.sort()
        if not nodes:
            print(f"{tier.value:8s} no samples")
            continue
        k = len(nodes)
        p = lambda q: nodes[max(0, min(k - 1, int(q * k)))]
        avg_t = (time.time() - t0) / args.samples
        print(
            f"{tier.value:8s} {k:>10d} "
            f"{statistics.mean(ns):>5.1f}  "
            f"{nodes[0]:>4d} {p(0.1):>5d} {p(0.5):>5d} {p(0.9):>5d} {nodes[-1]:>4d}  "
            f"{avg_t:>8.3f}"
        )


if __name__ == "__main__":
    main()
