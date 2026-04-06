"""Per-step metric extraction and cost tracking for RNA training runs.

Ported from circuits/src/training/train_metrics.py with RNA-specific metrics.
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass, field

MODEL_PRICING: dict[str, dict[str, float]] = {
    "Qwen/Qwen3-4B-Instruct-2507": {"prefill": 0.07, "sample": 0.22, "train": 0.22},
    "Qwen/Qwen3-8B":              {"prefill": 0.13, "sample": 0.40, "train": 0.40},
    "meta-llama/Llama-3.2-1B":    {"prefill": 0.03, "sample": 0.09, "train": 0.09},
    "meta-llama/Llama-3.2-3B":    {"prefill": 0.06, "sample": 0.18, "train": 0.18},
}


@dataclass
class StepStats:
    step: int
    dt_sec: float
    n_groups: int = 0
    n_trajectories: int = 0
    prompt_tokens: int = 0
    sample_tokens: int = 0
    train_tokens: int = 0
    kl_prefill_tokens: int = 0
    cost_usd: float = 0.0
    reward_mean: float = 0.0
    reward_std: float = 0.0
    reward_min: float = 0.0
    reward_max: float = 0.0
    # RNA-specific
    format_rate: float = 0.0
    parseable_rate: float = 0.0
    seq_valid_rate: float = 0.0
    match_fraction_mean: float = 0.0
    perfect_rate: float = 0.0        # exact structure match
    mfe_mean: float = 0.0
    response_len_mean: float = 0.0
    response_len_max: int = 0
    hit_length_limit_rate: float = 0.0
    kl_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "step": self.step, "dt_sec": self.dt_sec,
            "n_groups": self.n_groups, "n_trajectories": self.n_trajectories,
            "prompt_tokens": self.prompt_tokens,
            "sample_tokens": self.sample_tokens,
            "train_tokens": self.train_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "reward_mean": round(self.reward_mean, 4),
            "reward_std": round(self.reward_std, 4),
            "reward_min": round(self.reward_min, 4),
            "reward_max": round(self.reward_max, 4),
            "format_rate": round(self.format_rate, 4),
            "parseable_rate": round(self.parseable_rate, 4),
            "seq_valid_rate": round(self.seq_valid_rate, 4),
            "match_fraction_mean": round(self.match_fraction_mean, 4),
            "perfect_rate": round(self.perfect_rate, 4),
            "mfe_mean": round(self.mfe_mean, 2),
            "response_len_mean": round(self.response_len_mean, 1),
            "response_len_max": self.response_len_max,
            "hit_length_limit_rate": round(self.hit_length_limit_rate, 4),
            **{f"kl_{k}": v for k, v in self.kl_metrics.items()},
        }


def compute_cost(model_name, prompt_tokens, sample_tokens, train_tokens, kl_prefill_tokens):
    pricing = MODEL_PRICING.get(model_name)
    if pricing is None:
        return 0.0
    return (
        prompt_tokens * pricing["prefill"] / 1_000_000
        + sample_tokens * pricing["sample"] / 1_000_000
        + train_tokens * pricing["train"] / 1_000_000
        + kl_prefill_tokens * pricing["prefill"] / 1_000_000
    )


def extract_step_stats(step, dt_sec, model_name, traj_groups, kl_metrics=None, kl_enabled=False):
    stats = StepStats(step=step, dt_sec=dt_sec, n_groups=len(traj_groups))
    if kl_metrics:
        stats.kl_metrics = dict(kl_metrics)

    rewards, formats, parseables, seq_valids = [], [], [], []
    match_fracs, perfects, mfes = [], [], []
    response_lens, hit_length = [], []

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
                    hit_length.append(1.0 if tr.ac.stop_reason == "length" else 0.0)
            for tr in traj.transitions:
                m = tr.metrics or {}
                if "format" in m: formats.append(float(m["format"]))
                if "parseable" in m: parseables.append(float(m["parseable"]))
                if "seq_valid" in m: seq_valids.append(float(m["seq_valid"]))
                if "match_fraction" in m: match_fracs.append(float(m["match_fraction"]))
                if "perfect" in m: perfects.append(float(m["perfect"]))
                if "mfe" in m: mfes.append(float(m["mfe"]))

    stats.train_tokens = stats.prompt_tokens + stats.sample_tokens
    if kl_enabled:
        stats.kl_prefill_tokens = stats.train_tokens
    stats.cost_usd = compute_cost(model_name, stats.prompt_tokens, stats.sample_tokens, stats.train_tokens, stats.kl_prefill_tokens)

    if rewards:
        stats.reward_mean = statistics.mean(rewards)
        stats.reward_std = statistics.stdev(rewards) if len(rewards) > 1 else 0.0
        stats.reward_min = min(rewards)
        stats.reward_max = max(rewards)
    if formats: stats.format_rate = statistics.mean(formats)
    if parseables: stats.parseable_rate = statistics.mean(parseables)
    if seq_valids: stats.seq_valid_rate = statistics.mean(seq_valids)
    if match_fracs: stats.match_fraction_mean = statistics.mean(match_fracs)
    if perfects: stats.perfect_rate = statistics.mean(perfects)
    if mfes: stats.mfe_mean = statistics.mean(mfes)
    if response_lens:
        stats.response_len_mean = statistics.mean(response_lens)
        stats.response_len_max = max(response_lens)
    if hit_length: stats.hit_length_limit_rate = statistics.mean(hit_length)
    return stats


def dump_sample_rollouts(step, traj_groups, renderer, out_dir, max_samples=4):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rollouts_step_{step:06d}.jsonl")
    rows = []
    count = 0
    for g in traj_groups:
        for traj, fr in zip(g.trajectories_G, g.final_rewards_G):
            if count >= max_samples:
                break
            if not traj.transitions:
                continue
            first = traj.transitions[0]
            try:
                text = renderer.tokenizer.decode(first.ac.tokens)
            except Exception:
                text = f"<decode failed, {len(first.ac.tokens)} tokens>"
            rows.append({
                "step": step,
                "reward": sum(tr.reward for tr in traj.transitions) + fr,
                "metrics": dict(first.metrics),
                "response": text,
                "response_len_tokens": len(first.ac.tokens),
                "stop_reason": first.ac.stop_reason,
            })
            count += 1
        if count >= max_samples:
            break
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


@dataclass
class RunTotals:
    total_cost_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_sample_tokens: int = 0
    total_train_tokens: int = 0
    total_kl_prefill_tokens: int = 0

    def add(self, s: StepStats):
        self.total_cost_usd += s.cost_usd
        self.total_prompt_tokens += s.prompt_tokens
        self.total_sample_tokens += s.sample_tokens
        self.total_train_tokens += s.train_tokens
        self.total_kl_prefill_tokens += s.kl_prefill_tokens
