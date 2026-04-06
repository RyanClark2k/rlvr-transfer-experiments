"""Visualize a training run's trajectory from train_log.jsonl.

Usage:
    python -m analysis.plot_run runs/smoke/latest
    python -m analysis.plot_run runs/trial/2026-04-05_12-34-56
"""

from __future__ import annotations

import argparse
import json
import os


def load_log(run_dir: str) -> list[dict]:
    path = os.path.join(run_dir, "train_log.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f]


def plot(run_dir: str) -> None:
    import matplotlib.pyplot as plt

    rows = load_log(run_dir)
    steps = [r["step"] for r in rows]

    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    fig.suptitle(f"training trajectory — {run_dir}", fontsize=12)

    # Rewards + correct/parseable rate
    ax = axes[0, 0]
    ax.plot(steps, [r["reward_mean"] for r in rows], label="reward_mean", linewidth=2)
    ax.fill_between(
        steps,
        [r["reward_mean"] - r["reward_std"] for r in rows],
        [r["reward_mean"] + r["reward_std"] for r in rows],
        alpha=0.15, label="±1σ",
    )
    ax.plot(steps, [r["correct_rate"] for r in rows], label="correct_rate", linewidth=1)
    ax.plot(steps, [r["parseable_rate"] for r in rows], label="parseable_rate", linewidth=1)
    ax.set_ylabel("reward / rate")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("reward + correctness")

    # Quality ratio
    ax = axes[0, 1]
    ax.plot(steps, [r["quality_ratio_mean"] for r in rows], label="q (correct only)", color="green")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3, label="Espresso")
    ax.set_ylabel("quality ratio")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("quality vs. espresso")

    # Response length
    ax = axes[1, 0]
    ax.plot(steps, [r["response_len_mean"] for r in rows], label="mean", linewidth=2)
    ax.plot(steps, [r["response_len_max"] for r in rows], label="max", alpha=0.6)
    ax.set_ylabel("response tokens")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("response length")

    # Truncation
    ax = axes[1, 1]
    ax.plot(steps, [r["hit_length_limit_rate"] * 100 for r in rows], color="red", linewidth=2)
    ax.set_ylabel("% rollouts truncated")
    ax.set_ylim(0, max(20, max((r["hit_length_limit_rate"] * 100 for r in rows), default=0) * 1.2))
    ax.grid(alpha=0.3)
    ax.set_title("runaway-CoT rate")

    # Model gates vs ref gates (expression complexity)
    ax = axes[2, 0]
    ax.plot(steps, [r["model_gates_mean"] for r in rows], label="model (correct only)")
    ax.plot(steps, [r["ref_gates_mean"] for r in rows], label="reference", linestyle="--")
    ax.set_ylabel("AST nodes")
    ax.set_xlabel("step")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("circuit size")

    # Cumulative cost
    ax = axes[2, 1]
    ax.plot(steps, [r["cum_cost_usd"] for r in rows], color="purple", linewidth=2)
    ax.set_ylabel("cumulative USD")
    ax.set_xlabel("step")
    ax.grid(alpha=0.3)
    ax.set_title(f"cost (${rows[-1]['cum_cost_usd']:.2f} total)")

    plt.tight_layout()
    out_path = os.path.join(run_dir, "trajectory.png")
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    print(f"saved {out_path}")

    # Also print a text summary.
    first, last = rows[0], rows[-1]
    print()
    print(f"=== {run_dir} ===")
    print(f"{len(rows)} steps, total cost ${last['cum_cost_usd']:.2f}")
    print(f"reward:       {first['reward_mean']:.3f} → {last['reward_mean']:.3f}")
    print(f"correct_rate: {first['correct_rate']:.2f}  → {last['correct_rate']:.2f}")
    print(f"parseable:    {first['parseable_rate']:.2f}  → {last['parseable_rate']:.2f}")
    print(f"quality:      {first['quality_ratio_mean']:.2f}  → {last['quality_ratio_mean']:.2f}")
    print(f"resp_len:     {first['response_len_mean']:.0f}   → {last['response_len_mean']:.0f}")
    trunc_rates = [r["hit_length_limit_rate"] for r in rows]
    print(f"trunc rate:   mean {sum(trunc_rates)/len(trunc_rates)*100:.1f}%, "
          f"max {max(trunc_rates)*100:.1f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    args = p.parse_args()
    plot(args.run_dir)


if __name__ == "__main__":
    main()
