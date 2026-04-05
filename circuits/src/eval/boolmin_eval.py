"""In-domain evaluation on the fixed BoolMin-Eval set.

Metrics (per tier + overall):
    - Correctness Rate
    - Avg Quality Ratio (among correct)
    - Optimal Rate (quality_ratio == 1.0)
    - Format Compliance (parseable)

See experiment.md §"In-Domain Evaluation".
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvalMetrics:
    tier: str
    n: int
    correctness_rate: float
    avg_quality_ratio: float
    optimal_rate: float
    format_compliance: float


def evaluate(
    model_outputs_path: str,
    eval_set_path: str,
) -> list[EvalMetrics]:
    """Score model outputs against the fixed eval set."""
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
