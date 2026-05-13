"""Tinker token pricing for cost accounting.

Source: Tinker dashboard (logged 2026-04-04). Keep this table in sync with
the `model_name` you train against; unknown models return cost=0 (which lets
the run continue and surfaces as a "$0.00" in logs).
"""

from __future__ import annotations


# Per-million-token rates: {prefill, sample, train} in USD.
MODEL_PRICING: dict[str, dict[str, float]] = {
    "Qwen/Qwen3-4B-Instruct-2507": {"prefill": 0.07, "sample": 0.22, "train": 0.22},
    "Qwen/Qwen3-8B":               {"prefill": 0.13, "sample": 0.40, "train": 0.40},
    "Qwen/Qwen3-32B":              {"prefill": 0.49, "sample": 1.47, "train": 1.47},
    "meta-llama/Llama-3.2-1B":     {"prefill": 0.03, "sample": 0.09, "train": 0.09},
    "meta-llama/Llama-3.2-3B":     {"prefill": 0.06, "sample": 0.18, "train": 0.18},
    "meta-llama/Llama-3.1-8B":     {"prefill": 0.13, "sample": 0.40, "train": 0.40},
}


def compute_cost(
    model_name: str,
    prompt_tokens: int,
    sample_tokens: int,
    train_tokens: int,
    kl_prefill_tokens: int,
) -> float:
    pricing = MODEL_PRICING.get(model_name)
    if pricing is None:
        return 0.0
    return (
        prompt_tokens      * pricing["prefill"] / 1_000_000
        + sample_tokens    * pricing["sample"]  / 1_000_000
        + train_tokens     * pricing["train"]   / 1_000_000
        + kl_prefill_tokens * pricing["prefill"] / 1_000_000
    )
