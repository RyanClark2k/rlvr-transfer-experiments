"""In-domain evaluation on the BoolMin-Eval 500 set.

Runs the frozen eval set through Tinker inference, scores with our
reward function, and reports per-tier metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from src.data.format import format_prompt
from src.data.truth_table_gen import TruthTable
from src.reward.reward_fn import RewardConfig, compute_reward
from src.solver.verify import (
    parse_expression, parse_multi_output, verify_against_truth_table,
    count_ast_nodes,
)
from src.solver.espresso_ref import ReferenceSolution


@dataclass
class EvalResult:
    instance_id: str
    tier: str
    prompt: str
    completion: str
    parseable: bool
    correct: bool
    quality_ratio: float | None
    model_gates: int | None
    ref_gates: int
    reward: float


def load_eval_set(path: str = "data/boolmin_eval_500.jsonl") -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def score_completion(instance: dict, completion: str, reward_config: RewardConfig = RewardConfig()) -> EvalResult:
    """Score a single completion against a BoolMin eval instance."""
    tt = TruthTable.from_dict(instance["truth_table"])
    prompt = format_prompt(tt)

    # Rebuild reference.
    if tt.num_outputs == 1:
        ref_expr = parse_expression(instance["reference_sop"])
        ref_exprs = {tt.output_names[0]: ref_expr} if ref_expr else {}
    else:
        ref_exprs = parse_multi_output(instance["reference_sop"], tt.output_names) or {}

    ref = ReferenceSolution(
        exprs=ref_exprs,
        gate_count=instance["reference_ast_nodes"],
        source="espresso-pool",
    )

    breakdown = compute_reward(tt, completion, ref, reward_config)

    return EvalResult(
        instance_id=instance["id"],
        tier=instance["tier"],
        prompt=prompt,
        completion=completion,
        parseable=breakdown.parseable,
        correct=breakdown.correct,
        quality_ratio=breakdown.quality_ratio,
        model_gates=breakdown.model_gates,
        ref_gates=breakdown.ref_gates,
        reward=breakdown.total,
    )


def aggregate_results(results: list[EvalResult]) -> dict:
    """Aggregate eval results by tier and overall.

    Also exposes top-level `n` / `n_correct` / `accuracy` matching the schema
    used by the cross-domain benchmarks, so a generic summary reader gets a
    headline number from `summary["benchmarks"]["boolmin"]["accuracy"]`
    without having to know about the per-tier nesting.
    """
    tiers: dict[str, list[EvalResult]] = {}
    for r in results:
        tiers.setdefault(r.tier, []).append(r)
    tiers["overall"] = results

    summary: dict = {}
    for tier, items in sorted(tiers.items()):
        n = len(items)
        correct = [r for r in items if r.correct]
        summary[tier] = {
            "n": n,
            "parseable_rate": sum(1 for r in items if r.parseable) / n,
            "correct_rate": len(correct) / n,
            "avg_reward": sum(r.reward for r in items) / n,
            "avg_quality_ratio": (
                sum(r.quality_ratio for r in correct if r.quality_ratio is not None) / len(correct)
                if correct else 0.0
            ),
            "optimal_rate": (
                sum(1 for r in correct if r.quality_ratio is not None and r.quality_ratio >= 1.0) / n
            ),
        }
    overall = summary["overall"]
    summary["n"] = overall["n"]
    summary["n_correct"] = round(overall["correct_rate"] * overall["n"])
    summary["accuracy"] = overall["correct_rate"]
    return summary
