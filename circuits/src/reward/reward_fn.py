"""GRPO reward function for BoolMin-RLVR.

Scalar reward in [0, 1 + format_bonus]:

    unparseable or incorrect -> format_reward (if parseable) else 0.0
    correct                  -> quality = min(ref_gates / model_gates, 1.0)
                                  (+ format_reward if format_weight > 0)

See experiment.md §"Reward Function Design".
"""

from __future__ import annotations

from dataclasses import dataclass

from src.data.truth_table_gen import TruthTable
from src.solver.espresso_ref import ReferenceSolution
from src.solver.verify import (
    count_ast_nodes, count_gates_multi, parse_expression, parse_multi_output,
    variables_used, verify_against_truth_table,
)


@dataclass(frozen=True)
class RewardConfig:
    correctness_weight: float = 1.0
    quality_weight: float = 0.5
    format_reward: float = 0.1


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    parseable: bool
    correct: bool
    model_gates: int | None
    ref_gates: int
    quality_ratio: float | None


def compute_reward(
    truth_table: TruthTable,
    model_output: str,
    reference: ReferenceSolution,
    config: RewardConfig = RewardConfig(),
) -> RewardBreakdown:
    # --- Parse ---
    if truth_table.num_outputs == 1:
        out_name = truth_table.output_names[0]
        expr = parse_expression(model_output, output_name=out_name)
        exprs = {out_name: expr} if expr is not None else None
    else:
        exprs = parse_multi_output(model_output, truth_table.output_names)

    if exprs is None or any(v is None for v in exprs.values()):
        return RewardBreakdown(
            total=0.0, parseable=False, correct=False,
            model_gates=None, ref_gates=reference.gate_count, quality_ratio=None,
        )

    # Reject expressions that reference variables not in the TT. Without this,
    # a model could output any bare identifier ("banana") and collect the
    # format bonus.
    allowed_vars = set(truth_table.input_names)
    used: set[str] = set()
    for e in exprs.values():
        used |= variables_used(e)
    if not used.issubset(allowed_vars):
        return RewardBreakdown(
            total=0.0, parseable=False, correct=False,
            model_gates=None, ref_gates=reference.gate_count, quality_ratio=None,
        )

    # --- Verify ---
    try:
        correct = verify_against_truth_table(exprs, truth_table)
    except Exception:
        correct = False

    if truth_table.num_outputs == 1:
        model_gates = count_ast_nodes(next(iter(exprs.values())))
    else:
        model_gates = count_gates_multi(exprs)

    if not correct:
        # Parseable but wrong: tiny format bonus only, scaled by weight.
        return RewardBreakdown(
            total=config.format_reward,
            parseable=True, correct=False,
            model_gates=model_gates, ref_gates=reference.gate_count,
            quality_ratio=None,
        )

    # --- Score quality ---
    ratio = reference.gate_count / max(model_gates, 1)
    quality = min(ratio, 1.0)
    total = (
        config.correctness_weight * 1.0
        * (
            # Interpolate: at quality_weight=0, reward = correctness only (1.0).
            # At quality_weight=1, reward = quality.
            # General form: (1 - w) + w * quality
            (1.0 - config.quality_weight) + config.quality_weight * quality
        )
        + config.format_reward
    )
    # Cap at 1.0 + format_reward for sanity.
    total = min(total, 1.0 + config.format_reward)

    return RewardBreakdown(
        total=total, parseable=True, correct=True,
        model_gates=model_gates, ref_gates=reference.gate_count,
        quality_ratio=quality,
    )


def batch_compute_rewards(
    truth_tables: list[TruthTable],
    model_outputs: list[str],
    references: list[ReferenceSolution],
    config: RewardConfig = RewardConfig(),
) -> list[RewardBreakdown]:
    return [
        compute_reward(tt, out, ref, config)
        for tt, out, ref in zip(truth_tables, model_outputs, references)
    ]
