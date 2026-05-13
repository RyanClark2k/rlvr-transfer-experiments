"""GRPO training entry point for BoolMin-RLVR.

Thin wrapper around `rlvr_core.run_training`. This file is responsible for:
  - parsing the task-specific YAML config (reward weights, pool dir)
  - constructing the BoolMin dataset
  - rendering the BoolMin-specific log line
  - implementing dry-run

Everything algorithm-side (training loop, KL, metric extraction, checkpoints,
cost accounting) lives in `rlvr_core/`.
"""

from __future__ import annotations

import argparse
import asyncio
import random
from dataclasses import asdict, dataclass

import yaml

from rlvr_core import (
    CurriculumPhase, StepStats, TrainConfig, curriculum_from_config,
    run_training,
)

from src.data.format import format_prompt
from src.reward.reward_fn import RewardConfig, compute_reward
from src.training.instance_stream import InstanceStream


@dataclass
class BoolMinTrainSpec:
    """All knobs for a BoolMin training run.

    Bundles shared `TrainConfig` with BoolMin's task-specific config (reward
    weights, pre-generated pool dir).
    """
    train: TrainConfig
    reward_config: RewardConfig
    pool_dir: str


def load_config(path: str) -> BoolMinTrainSpec:
    with open(path) as f:
        cfg = yaml.safe_load(f)

    reward_cfg = RewardConfig(
        correctness_weight=cfg["reward"]["correctness_weight"],
        quality_weight=cfg["reward"]["quality_weight"],
        format_reward=cfg["reward"]["format_reward"],
    )
    curriculum = curriculum_from_config(cfg["curriculum"]["phases"])

    train_cfg = TrainConfig(
        model_name=cfg["model"]["name"],
        lora_rank=cfg["model"].get("lora_rank", 32),
        learning_rate=cfg["training"]["learning_rate"],
        batch_size=cfg["training"]["batch_size"],
        group_size=cfg["training"]["num_generations"],
        max_new_tokens=cfg["model"]["max_new_tokens"],
        kl_coeff=cfg["training"]["kl_coeff"],
        kl_discount=cfg["training"].get("kl_discount", 1.0),
        gradient_steps=cfg["training"]["gradient_steps"],
        warmup_steps=cfg["training"]["warmup_steps"],
        temperature=cfg["training"].get("temperature", 1.0),
        curriculum=curriculum,
        output_dir=cfg["output"]["dir"],
        save_every=cfg["output"]["save_every"],
        log_every=cfg["output"].get("log_every", 10),
        seed=cfg.get("seed", 0),
        resume_from=cfg.get("resume_from", None),
    )

    return BoolMinTrainSpec(
        train=train_cfg,
        reward_config=reward_cfg,
        pool_dir=cfg.get("data", {}).get("pool_dir", "data/training_pools"),
    )


def format_step(stats: StepStats) -> str:
    """BoolMin-flavored log line: surface correctness, quality ratio, lengths."""
    m = stats.task_metrics
    return (
        f"r={stats.reward_mean:.3f}±{stats.reward_std:.3f} "
        f"parse={m.get('parseable', 0):.2f} "
        f"correct={m.get('correct', 0):.2f} "
        f"q={m.get('quality_ratio', 0):.2f} "
        f"resp_len={stats.response_len_mean:.0f}"
        f"(max={stats.response_len_max}) "
        f"tok={stats.sample_tokens}/{stats.prompt_tokens} "
        f"${stats.cost_usd:.3f}"
    )


def _build_dataset_factory(spec: BoolMinTrainSpec):
    """Returns a closure that builds the BoolMin dataset given a renderer."""

    # Imported here so `--dry-run` doesn't drag in tinker-cookbook.
    from src.training.dataset import BoolMinDataset, BoolMinDatasetConfig

    def build(renderer):
        return BoolMinDataset(
            config=BoolMinDatasetConfig(
                pool_dir=spec.pool_dir,
                group_size=spec.train.group_size,
                reward_config=spec.reward_config,
                curriculum=spec.train.curriculum,
                format_coef=spec.reward_config.format_reward,
                seed=spec.train.seed,
            ),
            renderer=renderer,
        )
    return build


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true",
                   help="validate dataset + reward without calling Tinker")
    args = p.parse_args()

    spec = load_config(args.config)
    t = spec.train
    print(f"[config] loaded {args.config}:")
    print(f"  model={t.model_name} rank={t.lora_rank} lr={t.learning_rate}")
    print(f"  batch={t.batch_size} G={t.group_size} steps={t.gradient_steps}")

    if args.dry_run:
        _dry_run(spec)
        return

    asyncio.run(run_training(
        spec.train,
        task_name="boolmin",
        build_dataset=_build_dataset_factory(spec),
        format_step=format_step,
        extra_config_dump={
            "reward_config": asdict(spec.reward_config),
            "pool_dir": spec.pool_dir,
        },
    ))


def _dry_run(spec: BoolMinTrainSpec) -> None:
    stream = InstanceStream(pool_dir=spec.pool_dir)
    print(f"[dry-run] tier sizes: {stream.tier_sizes()}")
    rng = random.Random(spec.train.seed)
    for step in (0, 1200, 3000):
        inst = stream.sample(step=step, curriculum=spec.train.curriculum, rng=rng)
        prompt = format_prompt(inst.truth_table)
        br = compute_reward(
            truth_table=inst.truth_table,
            model_output=inst.reference.render(),
            reference=inst.reference,
            config=spec.reward_config,
        )
        print(
            f"[dry-run] step={step:5d} tier={inst.tier.value:7s} "
            f"n_in={inst.truth_table.num_inputs} "
            f"ref_nodes={inst.reference.gate_count} "
            f"self_reward={br.total:.3f}",
        )
        print(f"  prompt[:120]: {prompt[:120].replace(chr(10), ' / ')}...")


if __name__ == "__main__":
    main()
