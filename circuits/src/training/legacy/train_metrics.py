"""Per-step metric extraction and cost tracking for training runs.

We log everything needed to analyze why training is working (or not) and to
back-derive actual token-cost-per-step so we can plan the full pilot budget.
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass, field


# Tinker pricing per million tokens. Keep in sync with model_name.
# Source: user's Tinker dashboard (logged 2026-04-04).
MODEL_PRICING: dict[str, dict[str, float]] = {
    # name: {prefill, sample, train} in $/M tokens
    "Qwen/Qwen3-4B-Instruct-2507": {"prefill": 0.07, "sample": 0.22, "train": 0.22},
    "Qwen/Qwen3-8B":              {"prefill": 0.13, "sample": 0.40, "train": 0.40},
    "Qwen/Qwen3-32B":             {"prefill": 0.49, "sample": 1.47, "train": 1.47},
    "meta-llama/Llama-3.2-1B":    {"prefill": 0.03, "sample": 0.09, "train": 0.09},
    "meta-llama/Llama-3.2-3B":    {"prefill": 0.06, "sample": 0.18, "train": 0.18},
    "meta-llama/Llama-3.1-8B":    {"prefill": 0.13, "sample": 0.40, "train": 0.40},
}


@dataclass
class StepStats:
    """Aggregated metrics for one training step."""
    step: int
    dt_sec: float

    # Rollout counts
    n_groups: int = 0
    n_trajectories: int = 0

    # Token counts (this step only)
    prompt_tokens: int = 0      # sum over all rollouts
    sample_tokens: int = 0      # generated tokens across all rollouts
    train_tokens: int = 0       # prompt+sample over all rollouts (fwd/bwd)
    kl_prefill_tokens: int = 0  # KL reference queries

    # Cost (this step only)
    cost_usd: float = 0.0

    # Reward distribution
    reward_mean: float = 0.0
    reward_std: float = 0.0
    reward_min: float = 0.0
    reward_max: float = 0.0

    # Task-specific metrics (from BoolMinEnv.step metrics dict)
    format_rate: float = 0.0       # chat-template parse_success AND check_format
    parseable_rate: float = 0.0    # our parser could extract an expression
    correct_rate: float = 0.0
    quality_ratio_mean: float = 0.0   # among correct rollouts
    model_gates_mean: float = 0.0      # among correct rollouts
    ref_gates_mean: float = 0.0

    # Response length / stop reason distribution
    response_len_mean: float = 0.0
    response_len_max: int = 0
    hit_length_limit_rate: float = 0.0  # fraction of rollouts that hit max_tokens

    # KL tracking (from incorporate_kl_penalty return dict)
    kl_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step": self.step, "dt_sec": self.dt_sec,
            "n_groups": self.n_groups, "n_trajectories": self.n_trajectories,
            "prompt_tokens": self.prompt_tokens,
            "sample_tokens": self.sample_tokens,
            "train_tokens": self.train_tokens,
            "kl_prefill_tokens": self.kl_prefill_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "reward_mean": round(self.reward_mean, 4),
            "reward_std": round(self.reward_std, 4),
            "reward_min": round(self.reward_min, 4),
            "reward_max": round(self.reward_max, 4),
            "format_rate": round(self.format_rate, 4),
            "parseable_rate": round(self.parseable_rate, 4),
            "correct_rate": round(self.correct_rate, 4),
            "quality_ratio_mean": round(self.quality_ratio_mean, 4),
            "model_gates_mean": round(self.model_gates_mean, 2),
            "ref_gates_mean": round(self.ref_gates_mean, 2),
            "response_len_mean": round(self.response_len_mean, 1),
            "response_len_max": self.response_len_max,
            "hit_length_limit_rate": round(self.hit_length_limit_rate, 4),
            **{f"kl_{k}": v for k, v in self.kl_metrics.items()},
        }


def compute_cost(
    model_name: str,
    prompt_tokens: int, sample_tokens: int, train_tokens: int, kl_prefill_tokens: int,
) -> float:
    pricing = MODEL_PRICING.get(model_name)
    if pricing is None:
        return 0.0  # unknown pricing; caller can add to MODEL_PRICING
    return (
        prompt_tokens    * pricing["prefill"] / 1_000_000
        + sample_tokens  * pricing["sample"]  / 1_000_000
        + train_tokens   * pricing["train"]   / 1_000_000
        + kl_prefill_tokens * pricing["prefill"] / 1_000_000
    )


def extract_step_stats(
    step: int, dt_sec: float, model_name: str,
    traj_groups: list, kl_metrics: dict | None = None, kl_enabled: bool = False,
) -> StepStats:
    """Walk the trajectory groups and aggregate metrics."""
    stats = StepStats(step=step, dt_sec=dt_sec, n_groups=len(traj_groups))
    if kl_metrics:
        stats.kl_metrics = dict(kl_metrics)

    rewards: list[float] = []
    formats: list[float] = []
    parseables: list[float] = []
    corrects: list[float] = []
    quality_ratios: list[float] = []  # only when correct
    model_gates: list[float] = []     # only when correct
    ref_gates: list[float] = []
    response_lens: list[int] = []
    hit_length: list[float] = []

    for g in traj_groups:
        # Per-trajectory reward (sum of transition rewards + final)
        for traj, fr in zip(g.trajectories_G, g.final_rewards_G):
            traj_reward = sum(tr.reward for tr in traj.transitions) + fr
            rewards.append(traj_reward)
            stats.n_trajectories += 1

            # Tokens: prompt comes from initial observation, response from actions.
            # First transition's `ob` is the initial prompt. `length` is a
            # property on ModelInput (not a method).
            if traj.transitions:
                stats.prompt_tokens += traj.transitions[0].ob.length
                for tr in traj.transitions:
                    n_tok = len(tr.ac.tokens)
                    stats.sample_tokens += n_tok
                    response_lens.append(n_tok)
                    hit_length.append(1.0 if tr.ac.stop_reason == "length" else 0.0)

            # Metrics from our BoolMinEnv.step():
            for tr in traj.transitions:
                m = tr.metrics or {}
                if "format" in m:
                    formats.append(float(m["format"]))
                if "parseable" in m:
                    parseables.append(float(m["parseable"]))
                if "correct" in m:
                    corrects.append(float(m["correct"]))
                    if m["correct"] and "quality_ratio" in m:
                        quality_ratios.append(float(m["quality_ratio"]))
                        if "model_gates" in m:
                            model_gates.append(float(m["model_gates"]))
                if "ref_gates" in m:
                    ref_gates.append(float(m["ref_gates"]))

    stats.train_tokens = stats.prompt_tokens + stats.sample_tokens
    if kl_enabled:
        # KL reference queries logprobs for prompt+sample tokens.
        stats.kl_prefill_tokens = stats.train_tokens
    stats.cost_usd = compute_cost(
        model_name, stats.prompt_tokens, stats.sample_tokens,
        stats.train_tokens, stats.kl_prefill_tokens,
    )

    if rewards:
        stats.reward_mean = statistics.mean(rewards)
        stats.reward_std = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
        stats.reward_min = min(rewards)
        stats.reward_max = max(rewards)
    if formats:
        stats.format_rate = statistics.mean(formats)
    if parseables:
        stats.parseable_rate = statistics.mean(parseables)
    if corrects:
        stats.correct_rate = statistics.mean(corrects)
    if quality_ratios:
        stats.quality_ratio_mean = statistics.mean(quality_ratios)
    if model_gates:
        stats.model_gates_mean = statistics.mean(model_gates)
    if ref_gates:
        stats.ref_gates_mean = statistics.mean(ref_gates)
    if response_lens:
        stats.response_len_mean = statistics.mean(response_lens)
        stats.response_len_max = max(response_lens)
    if hit_length:
        stats.hit_length_limit_rate = statistics.mean(hit_length)

    return stats


def dump_sample_rollouts(
    step: int, traj_groups: list, renderer, out_dir: str, max_samples: int = 4,
) -> None:
    """Save a few decoded rollouts per step so we can eyeball model output."""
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
            text = _decode_tokens(renderer, first.ac.tokens)
            row = {
                "step": step,
                "reward": sum(tr.reward for tr in traj.transitions) + fr,
                "metrics": dict(first.metrics),
                "response": text,
                "response_len_tokens": len(first.ac.tokens),
                "stop_reason": first.ac.stop_reason,
            }
            rows.append(row)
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
