"""Generate training pools per tier and write to JSONL.

Example:
    python -m scripts.generate_training_pools \\
        --out-dir data/training_pools \\
        --per-tier 50000 \\
        --tiers easy,medium,hard

Output: data/training_pools/<tier>.jsonl  (one JSON object per line)
"""

from __future__ import annotations

import argparse
import json
import os
import time

from src.data.difficulty import Tier, TRAINING_TIERS
from src.data.pool_gen import generate_training_pool


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/training_pools")
    p.add_argument("--per-tier", type=int, default=50_000)
    p.add_argument(
        "--tiers", default=",".join(t.value for t in TRAINING_TIERS),
        help="comma-separated tier names",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--mix", default="A:0.5,B:0.5",
        help="strategy mix, e.g. 'A:0.5,B:0.5' or 'A:1.0'",
    )
    p.add_argument("--log-every", type=int, default=500)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mix = _parse_mix(args.mix)
    tiers = [Tier(t.strip()) for t in args.tiers.split(",") if t.strip()]

    for tier in tiers:
        out_path = os.path.join(args.out_dir, f"{tier.value}.jsonl")
        print(f"=== tier={tier.value} count={args.per_tier} -> {out_path} ===")
        t0 = time.time()
        with open(out_path, "w") as f:
            gen = generate_training_pool(
                tier=tier, count=args.per_tier,
                strategy_mix=mix, rng_seed=args.seed + hash(tier.value) % 10_000,
            )
            for i, inst in enumerate(gen, 1):
                f.write(json.dumps(inst.to_dict()) + "\n")
                if i % args.log_every == 0:
                    dt = time.time() - t0
                    rate = i / dt
                    eta = (args.per_tier - i) / rate if rate > 0 else 0
                    print(
                        f"  [{tier.value}] {i}/{args.per_tier} "
                        f"({rate:.1f}/s, ETA {eta:.0f}s)"
                    )
        print(f"  done in {time.time() - t0:.1f}s")


def _parse_mix(s: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in s.split(","):
        label, w = part.strip().split(":")
        out[label.strip()] = float(w)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


if __name__ == "__main__":
    main()
