"""Shared GRPO/Tinker training core for paired RLVR experiments.

The training loop, metric extraction, cost accounting, curriculum scheduling,
and checkpoint plumbing are identical across both BoolMin and RNA inverse-
folding runs. They live here. Each task (under circuits/ and rna/) provides
its own data pipeline, reward function, environment, and evaluation; both
plug into this core via the entry point in `rlvr_core.trainer.run_training`.
"""

from rlvr_core.curriculum import (
    CurriculumPhase, active_phase, active_tiers, curriculum_from_config,
    sample_tier,
)
from rlvr_core.metrics import (
    RunTotals, StepStats, dump_sample_rollouts, extract_step_stats,
)
from rlvr_core.pricing import MODEL_PRICING, compute_cost
from rlvr_core.tier import Tier
from rlvr_core.trainer import TrainConfig, run_training

__all__ = [
    "CurriculumPhase", "MODEL_PRICING", "RunTotals", "StepStats", "Tier",
    "TrainConfig", "active_phase", "active_tiers", "compute_cost",
    "curriculum_from_config", "dump_sample_rollouts", "extract_step_stats",
    "run_training", "sample_tier",
]
