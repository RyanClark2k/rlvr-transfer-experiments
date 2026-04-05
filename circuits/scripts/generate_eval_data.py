"""Generate and freeze the fixed eval datasets.

Outputs:
    data/boolmin_eval_500.jsonl  -- 125 per tier (easy, medium, hard, expert)
                                     20-25% Strategy C per tier
    data/ood_eval_100.jsonl      -- 100 instances, 9-10 inputs, Strategy A+B
"""

from __future__ import annotations

import argparse
import json
import os
import time

from src.data.difficulty import Tier, TierSpec, TIER_SPECS, EVAL_TIERS
from src.data.pool_gen import generate_eval_set, generate_training_pool


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data")
    p.add_argument("--per-tier", type=int, default=125)
    p.add_argument("--strategy-c-fraction", type=float, default=0.25)
    p.add_argument("--ood-count", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- BoolMin-Eval ----
    eval_path = os.path.join(args.out_dir, "boolmin_eval_500.jsonl")
    print(f"=== BoolMin-Eval -> {eval_path} ({args.per_tier} per tier) ===")
    t0 = time.time()
    with open(eval_path, "w") as f:
        for tier in EVAL_TIERS:
            print(f"  tier={tier.value}")
            gen = generate_eval_set(
                tier=tier, count=args.per_tier,
                strategy_c_fraction=args.strategy_c_fraction,
                rng_seed=args.seed + hash(tier.value) % 10_000,
                id_prefix=f"eval_{tier.value}",
            )
            for inst in gen:
                f.write(json.dumps(inst.to_dict()) + "\n")
    print(f"  done in {time.time() - t0:.1f}s")

    # ---- OOD (9-10 inputs) ----
    # Build an ad-hoc TierSpec beyond the training range.
    ood_spec = TierSpec(
        name=Tier.HARD,
        num_inputs_range=(9, 10),
        num_outputs_range=(1, 1),
        density_range=(0.3, 0.7),
        dont_care_prob=0.0,
        ref_nodes_range=(40, 150),
    )
    # Temporarily inject the OOD spec, generate, then restore.
    ood_path = os.path.join(args.out_dir, "ood_eval_100.jsonl")
    print(f"=== OOD (9-10 inputs) -> {ood_path} ({args.ood_count} inst) ===")
    saved = TIER_SPECS[Tier.HARD]
    TIER_SPECS[Tier.HARD] = ood_spec
    try:
        t0 = time.time()
        with open(ood_path, "w") as f:
            gen = generate_training_pool(
                tier=Tier.HARD, count=args.ood_count,
                strategy_mix={"A": 0.5, "B": 0.5},
                rng_seed=args.seed + 99,
                id_prefix="ood",
            )
            for inst in gen:
                f.write(json.dumps(inst.to_dict()) + "\n")
        print(f"  done in {time.time() - t0:.1f}s")
    finally:
        TIER_SPECS[Tier.HARD] = saved


if __name__ == "__main__":
    main()
