"""GRPO training loop for RNA-RLVR on Tinker.

Ported from circuits/src/training/grpo_train.py with all lessons learned:
  - Timestamped run dirs
  - Checkpoint verification (save_state -> result -> log path)
  - Cost tracking per step
  - Truncation handling (warn, abort if catastrophic)
  - await on incorporate_kl_penalty (it's async)
  - _strip_mask on Datums before forward_backward

Usage:
    python -m src.training.grpo_train --config configs/train_main.yaml
    python -m src.training.grpo_train --config configs/smoke.yaml --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import time
from dataclasses import asdict, dataclass

import yaml

from src.data.format import format_prompt
from src.data.structure_gen import generate_structure
from src.reward.reward_fn import RewardConfig, compute_reward
from src.training.curriculum import CurriculumPhase, curriculum_from_config
from src.training.train_metrics import (
    RunTotals, extract_step_stats, dump_sample_rollouts,
)

# Deferred: these import tinker at module level; only needed for real training.
# from src.training.dataset import RNADataset, RNADatasetConfig


@dataclass
class TrainConfig:
    model_name: str
    lora_rank: int
    learning_rate: float
    batch_size: int
    group_size: int
    max_new_tokens: int
    kl_coeff: float
    kl_discount: float
    gradient_steps: int
    warmup_steps: int
    temperature: float
    reward_config: RewardConfig
    curriculum: tuple[CurriculumPhase, ...]
    output_dir: str
    save_every: int
    log_every: int
    seed: int
    resume_from: str | None = None


def load_config(path: str) -> TrainConfig:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    reward_cfg = RewardConfig(
        match_threshold=cfg["reward"]["match_threshold"],
        stability_bonus_weight=cfg["reward"]["stability_bonus_weight"],
        format_reward=cfg["reward"]["format_reward"],
        length_match_reward=cfg["reward"].get("length_match_reward", 0.15),
    )
    curriculum = curriculum_from_config(cfg["curriculum"]["phases"])
    return TrainConfig(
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
        reward_config=reward_cfg,
        curriculum=curriculum,
        output_dir=cfg["output"]["dir"],
        save_every=cfg["output"]["save_every"],
        log_every=cfg["output"].get("log_every", 1),
        seed=cfg.get("seed", 0),
        resume_from=cfg.get("resume_from", None),
    )


async def train(cfg: TrainConfig) -> None:
    import tinker
    from tinker import AdamParams
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.data_processing import (
        assemble_training_data, compute_advantages, remove_constant_reward_groups,
    )
    from tinker_cookbook.rl.metrics import incorporate_kl_penalty
    from tinker_cookbook.rl.rollouts import do_group_rollout
    from src.training.dataset import RNADataset, RNADatasetConfig

    def _strip_mask(d):
        return tinker.Datum(
            model_input=d.model_input,
            loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items() if k != "mask"},
        )

    # Timestamped run dir.
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(cfg.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    latest_link = os.path.join(cfg.output_dir, "latest")
    if os.path.islink(latest_link) or os.path.exists(latest_link):
        try: os.remove(latest_link)
        except IsADirectoryError: pass
    try: os.symlink(timestamp, latest_link)
    except OSError: pass
    cfg.output_dir = run_dir
    _dump_config(cfg)
    print(f"[init] run dir: {run_dir}")

    svc = tinker.ServiceClient()
    if cfg.resume_from:
        tc = await svc.create_training_client_from_state_with_optimizer_async(
            path=cfg.resume_from,
        )
        print(f"[init] resumed from checkpoint (with optimizer): {cfg.resume_from}")
    else:
        tc = await svc.create_lora_training_client_async(
            base_model=cfg.model_name, rank=cfg.lora_rank,
        )
        print(f"[init] training client: {cfg.model_name} (LoRA rank {cfg.lora_rank})")

    tokenizer = tc.get_tokenizer()
    renderer_name = model_info.get_recommended_renderer_name(cfg.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)
    print(f"[init] renderer: {renderer_name}")

    dataset = RNADataset(
        config=RNADatasetConfig(
            group_size=cfg.group_size,
            reward_config=cfg.reward_config,
            curriculum=cfg.curriculum,
            format_coef=cfg.reward_config.format_reward,
            seed=cfg.seed,
        ),
        renderer=renderer,
    )

    sc = await tc.save_weights_and_get_sampling_client_async(name="init")
    ref_sc = sc if cfg.kl_coeff > 0 else None

    log_rows: list[dict] = []
    totals = RunTotals()
    catastrophic_trunc_streak = 0

    for step in range(cfg.gradient_steps):
        t0 = time.time()

        policy = TinkerTokenCompleter(
            sampling_client=sc,
            max_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
        )
        builders = dataset.get_batch(step=step, batch_size=cfg.batch_size)

        # Rollouts (G per prompt), concurrently.
        traj_groups = await asyncio.gather(*[
            do_group_rollout(env_group_builder=b, policy=policy) for b in builders
        ])
        traj_groups = remove_constant_reward_groups(traj_groups)
        if not traj_groups:
            print(f"[step {step}] all groups had constant rewards, skipping")
            continue

        advantages = compute_advantages(traj_groups)
        data_D, _ = assemble_training_data(traj_groups, advantages)

        kl_metrics: dict = {}
        if ref_sc is not None:
            kl_metrics = await incorporate_kl_penalty(
                data_D, ref_sc,
                kl_penalty_coef=cfg.kl_coeff,
                kl_discount_factor=cfg.kl_discount,
            )

        fb_fut = await tc.forward_backward_async(
            data=[_strip_mask(d) for d in data_D], loss_fn="importance_sampling",
        )
        opt_fut = await tc.optim_step_async(AdamParams(learning_rate=cfg.learning_rate))
        fb_fut.result()
        opt_fut.result()

        sc = await tc.save_weights_and_get_sampling_client_async(name=f"step_{step}")

        dt = time.time() - t0
        stats = extract_step_stats(
            step=step, dt_sec=dt, model_name=cfg.model_name,
            traj_groups=traj_groups, kl_metrics=kl_metrics,
            kl_enabled=ref_sc is not None,
        )
        totals.add(stats)
        row = stats.to_dict()
        row["cum_cost_usd"] = round(totals.total_cost_usd, 4)
        row["phase"] = _phase_label(step, cfg.curriculum)
        log_rows.append(row)

        if stats.hit_length_limit_rate > 0.0:
            print(
                f"  ⚠️ {stats.hit_length_limit_rate:.0%} of rollouts hit "
                f"max_new_tokens={cfg.max_new_tokens} (runaway CoT)."
            )
        if stats.hit_length_limit_rate >= 0.5:
            catastrophic_trunc_streak += 1
            if catastrophic_trunc_streak >= 3:
                _dump_log(log_rows, cfg.output_dir)
                raise RuntimeError(
                    f"[step {step}] ≥50% truncation for {catastrophic_trunc_streak} "
                    f"consecutive steps. Aborting."
                )
        else:
            catastrophic_trunc_streak = 0

        if step % cfg.log_every == 0:
            print(
                f"[step {step:5d}] r={stats.reward_mean:.3f}±{stats.reward_std:.3f} "
                f"parse={stats.parseable_rate:.2f} perfect={stats.perfect_rate:.2f} "
                f"match={stats.match_fraction_mean:.2f} "
                f"resp_len={stats.response_len_mean:.0f}(max={stats.response_len_max}) "
                f"tok={stats.sample_tokens}/{stats.prompt_tokens} "
                f"${stats.cost_usd:.3f} cum=${totals.total_cost_usd:.2f} "
                f"dt={dt:.0f}s"
            )

        _dump_log(log_rows, cfg.output_dir)

        if step % max(1, cfg.log_every) == 0:
            dump_sample_rollouts(
                step=step, traj_groups=traj_groups, renderer=renderer,
                out_dir=os.path.join(cfg.output_dir, "sample_rollouts"),
            )

        if step and step % cfg.save_every == 0:
            ckpt_path = await _save_checkpoint(tc, f"step_{step:06d}", cfg.output_dir)
            row["checkpoint"] = ckpt_path

    final_path = await _save_checkpoint(tc, "final", cfg.output_dir)
    _dump_log(log_rows, cfg.output_dir)
    print(f"[done] {cfg.gradient_steps} steps, total cost ${totals.total_cost_usd:.2f}")
    print(f"  tokens: prompt={totals.total_prompt_tokens:,} sample={totals.total_sample_tokens:,}")
    print(f"  final checkpoint: {final_path}")


# ---- Helpers ---------------------------------------------------------------

async def _save_checkpoint(tc, name: str, run_dir: str) -> str:
    fut = await tc.save_state_async(name=name)
    resp = fut.result()
    path = resp.path
    print(f"[checkpoint] {name} -> {path}")
    ckpt_log = os.path.join(run_dir, "checkpoints.jsonl")
    with open(ckpt_log, "a") as f:
        f.write(json.dumps({"name": name, "path": path}) + "\n")
    return path


def _phase_label(step, curriculum):
    for phase in curriculum:
        if phase.start_step <= step < phase.end_step:
            return "+".join(t.value for t in phase.tiers)
    return "+".join(t.value for t in curriculum[-1].tiers)


def _dump_config(cfg):
    path = os.path.join(cfg.output_dir, "train_config.json")
    with open(path, "w") as f:
        d = {
            **{k: v for k, v in asdict(cfg).items() if k not in ("reward_config", "curriculum")},
            "reward_config": asdict(cfg.reward_config),
            "curriculum": [
                {"start": p.start_step, "end": p.end_step, "tiers": [t.value for t in p.tiers]}
                for p in cfg.curriculum
            ],
        }
        json.dump(d, f, indent=2)


def _dump_log(rows, out_dir):
    with open(os.path.join(out_dir, "train_log.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


# ---- CLI -------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    print(f"[config] loaded {args.config}:")
    print(f"  model={cfg.model_name} rank={cfg.lora_rank} lr={cfg.learning_rate}")
    print(f"  batch={cfg.batch_size} G={cfg.group_size} steps={cfg.gradient_steps}")

    if args.dry_run:
        _dry_run(cfg)
        return

    asyncio.run(train(cfg))


def _dry_run(cfg: TrainConfig) -> None:
    import random
    from src.data.difficulty import TIER_SPECS
    from src.training.instance_stream import OnTheFlyStream

    stream = OnTheFlyStream(seed=cfg.seed)
    rng = random.Random(cfg.seed)
    for step in (0, 1000, 2500):
        inst = stream.sample(step=step, curriculum=cfg.curriculum)
        prompt = format_prompt(inst.structure)
        # Self-test: can we fold a known-good sequence?
        print(
            f"[dry-run] step={step:5d} tier={inst.tier.value:7s} "
            f"len={inst.structure.length} depth={inst.structure.max_depth} "
            f"paired={inst.structure.paired_fraction:.2f}"
        )
        print(f"  structure: {inst.structure.dot_bracket[:80]}{'...' if len(inst.structure.dot_bracket) > 80 else ''}")
        print(f"  prompt[:120]: {prompt[:120].replace(chr(10), ' / ')}...")


if __name__ == "__main__":
    main()
