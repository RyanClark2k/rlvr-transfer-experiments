"""Cross-domain transfer evaluation.

Runs the trained model against standard reasoning benchmarks listed in
experiment.md §"Cross-Domain Reasoning Transfer", via lm-evaluation-harness
(https://github.com/EleutherAI/lm-evaluation-harness).

Benchmarks: MATH-500, GSM8K, AIME 2024, ARC-Challenge, MMLU-Pro, BBH,
LiveCodeBench, NPHardEval subset.
"""

from __future__ import annotations

from dataclasses import dataclass


BENCHMARKS: tuple[str, ...] = (
    "math_500",
    "gsm8k",
    "aime_2024",
    "arc_challenge",
    "mmlu_pro",
    "bbh",
    "livecodebench",
    "nphardeval",
)


@dataclass
class TransferResult:
    benchmark: str
    metric: str
    base_score: float
    trained_score: float
    delta: float


def run_benchmarks(
    model_path: str,
    base_model_path: str,
    benchmarks: tuple[str, ...] = BENCHMARKS,
    output_dir: str = "results/transfer",
) -> list[TransferResult]:
    """Run each benchmark against both base and trained model, return deltas."""
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
