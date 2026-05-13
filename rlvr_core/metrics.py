"""Per-step metric extraction, cost accounting, and rollout sampling.

The task-specific metrics that `<Task>Env.step()` emits (e.g. BoolMin's
`correct` / `quality_ratio` / `model_gates`, RNA's `perfect` / `match_fraction`
/ `mfe`) flow into `StepStats.task_metrics` as a flat dict. The shared loop
averages every float-valued key it sees, so adding a new metric in a task's
env requires no change here.

Core fields that ARE specialised in the dataclass: reward stats, response
length, token counts, cost, KL telemetry — these are the same for any GRPO
run against Tinker.
"""

from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from rlvr_core.pricing import compute_cost


@dataclass
class StepStats:
    """Aggregated metrics for one training step."""
    step: int
    dt_sec: float

    # Rollout counts.
    n_groups: int = 0
    n_trajectories: int = 0

    # Token counts (this step only).
    prompt_tokens: int = 0
    sample_tokens: int = 0
    train_tokens: int = 0
    kl_prefill_tokens: int = 0

    # Cost (this step only).
    cost_usd: float = 0.0

    # Reward distribution.
    reward_mean: float = 0.0
    reward_std: float = 0.0
    reward_min: float = 0.0
    reward_max: float = 0.0

    # Response length / stop reason distribution.
    response_len_mean: float = 0.0
    response_len_max: int = 0
    hit_length_limit_rate: float = 0.0

    # Whatever the env emits in `tr.metrics` (float-valued). Averaged across
    # trajectories. Task-specific keys live here: `correct`, `parseable`,
    # `quality_ratio`, `model_gates`, `perfect`, `match_fraction`, `mfe`, etc.
    task_metrics: dict[str, float] = field(default_factory=dict)

    # KL tracking (from `incorporate_kl_penalty` return dict).
    kl_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        base = {
            "step": self.step,
            "dt_sec": self.dt_sec,
            "n_groups": self.n_groups,
            "n_trajectories": self.n_trajectories,
            "prompt_tokens": self.prompt_tokens,
            "sample_tokens": self.sample_tokens,
            "train_tokens": self.train_tokens,
            "kl_prefill_tokens": self.kl_prefill_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "reward_mean": round(self.reward_mean, 4),
            "reward_std": round(self.reward_std, 4),
            "reward_min": round(self.reward_min, 4),
            "reward_max": round(self.reward_max, 4),
            "response_len_mean": round(self.response_len_mean, 1),
            "response_len_max": self.response_len_max,
            "hit_length_limit_rate": round(self.hit_length_limit_rate, 4),
        }
        for k, v in self.task_metrics.items():
            base[k] = round(v, 4) if isinstance(v, float) else v
        for k, v in self.kl_metrics.items():
            base[f"kl_{k}"] = v
        return base


def extract_step_stats(
    step: int,
    dt_sec: float,
    model_name: str,
    traj_groups: list,
    kl_metrics: dict | None = None,
    kl_enabled: bool = False,
) -> StepStats:
    """Walk trajectory groups and aggregate per-step metrics.

    Every float-coercible value in `transition.metrics` is averaged into
    `StepStats.task_metrics` under its original key. Tasks need only ensure
    their env emits the keys they want logged.
    """
    stats = StepStats(step=step, dt_sec=dt_sec, n_groups=len(traj_groups))
    if kl_metrics:
        stats.kl_metrics = dict(kl_metrics)

    rewards: list[float] = []
    response_lens: list[int] = []
    hit_length: list[float] = []
    task_metric_lists: dict[str, list[float]] = defaultdict(list)

    for g in traj_groups:
        for traj, fr in zip(g.trajectories_G, g.final_rewards_G):
            traj_reward = sum(tr.reward for tr in traj.transitions) + fr
            rewards.append(traj_reward)
            stats.n_trajectories += 1

            if traj.transitions:
                stats.prompt_tokens += traj.transitions[0].ob.length
                for tr in traj.transitions:
                    n_tok = len(tr.ac.tokens)
                    stats.sample_tokens += n_tok
                    response_lens.append(n_tok)
                    hit_length.append(
                        1.0 if tr.ac.stop_reason == "length" else 0.0,
                    )

            for tr in traj.transitions:
                m = tr.metrics or {}
                for k, v in m.items():
                    try:
                        task_metric_lists[k].append(float(v))
                    except (TypeError, ValueError):
                        continue  # non-numeric metric; skip from aggregation

    stats.train_tokens = stats.prompt_tokens + stats.sample_tokens
    if kl_enabled:
        # KL ref queries logprobs for prompt+sample tokens (prefill-priced).
        stats.kl_prefill_tokens = stats.train_tokens
    stats.cost_usd = compute_cost(
        model_name,
        stats.prompt_tokens, stats.sample_tokens,
        stats.train_tokens, stats.kl_prefill_tokens,
    )

    if rewards:
        stats.reward_mean = statistics.mean(rewards)
        stats.reward_std = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
        stats.reward_min = min(rewards)
        stats.reward_max = max(rewards)
    if response_lens:
        stats.response_len_mean = statistics.mean(response_lens)
        stats.response_len_max = max(response_lens)
    if hit_length:
        stats.hit_length_limit_rate = statistics.mean(hit_length)
    for k, vals in task_metric_lists.items():
        if vals:
            stats.task_metrics[k] = statistics.mean(vals)

    return stats


def dump_sample_rollouts(
    step: int,
    traj_groups: list,
    renderer,
    out_dir: str,
    max_samples: int = 4,
) -> None:
    """Save a few decoded rollouts per step for eyeballing model output."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rollouts_step_{step:06d}.jsonl")
    rows: list[dict] = []
    count = 0
    for g in traj_groups:
        for traj, fr in zip(g.trajectories_G, g.final_rewards_G):
            if count >= max_samples:
                break
            if not traj.transitions:
                continue
            first = traj.transitions[0]
            rows.append({
                "step": step,
                "reward": sum(tr.reward for tr in traj.transitions) + fr,
                "metrics": dict(first.metrics),
                "response": _decode_tokens(renderer, first.ac.tokens),
                "response_len_tokens": len(first.ac.tokens),
                "stop_reason": first.ac.stop_reason,
            })
            count += 1
        if count >= max_samples:
            break
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _decode_tokens(renderer, tokens: list[int]) -> str:
    try:
        return renderer.tokenizer.decode(tokens)
    except Exception:
        try:
            return renderer.tokenizer.decode(tokens, skip_special_tokens=True)
        except Exception:
            return f"<decode failed, {len(tokens)} tokens>"


@dataclass
class RunTotals:
    """Cumulative counters across the run."""
    total_cost_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_sample_tokens: int = 0
    total_train_tokens: int = 0
    total_kl_prefill_tokens: int = 0

    def add(self, s: StepStats) -> None:
        self.total_cost_usd += s.cost_usd
        self.total_prompt_tokens += s.prompt_tokens
        self.total_sample_tokens += s.sample_tokens
        self.total_train_tokens += s.train_tokens
        self.total_kl_prefill_tokens += s.kl_prefill_tokens
