"""GRPO training loop for BoolMin-RLVR on Tinker.

Structure mirrors the canonical GRPO pattern in `docs/tinker_notes.md`:
    1. Build TrainingClient + initial SamplingClient
    2. Loop:
         a. Sample batch of prompts from curriculum-driven dataset
         b. Roll out G completions per prompt via do_group_rollout
         c. Compute advantages, assemble Datum list
         d. Incorporate KL penalty if kl_coeff > 0
         e. forward_backward_async + optim_step_async (overlapped)
         f. Refresh sampling client with new weights

Usage:
    python -m src.training.grpo_train --config configs/train_3b.yaml
    python -m src.training.grpo_train --config configs/train_3b.yaml --dry-run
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
from src.reward.reward_fn import RewardConfig, compute_reward
from src.training.curriculum import CurriculumPhase, curriculum_from_config
from src.training.dataset import BoolMinDataset, BoolMinDatasetConfig
from src.training.instance_stream import InstanceStream
from src.training.train_metrics import (
    RunTotals, StepStats, dump_sample_rollouts, extract_step_stats,
)


# ---- Config ----------------------------------------------------------------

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
    pool_dir: str
    reward_config: RewardConfig
    curriculum: tuple[CurriculumPhase, ...]
    output_dir: str
    save_every: int
    log_every: int
    seed: int
    resume_from: str | None = None  # Tinker checkpoint path to resume from


def load_config(path: str) -> TrainConfig:
    with open(path) as f:
        cfg = yaml.safe_load(f)

    reward_cfg = RewardConfig(
        correctness_weight=cfg["reward"]["correctness_weight"],
        quality_weight=cfg["reward"]["quality_weight"],
        format_reward=cfg["reward"]["format_reward"],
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
        pool_dir=cfg.get("data", {}).get("pool_dir", "data/training_pools"),
        reward_config=reward_cfg,
        curriculum=curriculum,
        output_dir=cfg["output"]["dir"],
        save_every=cfg["output"]["save_every"],
        log_every=cfg["output"].get("log_every", 10),
        seed=cfg.get("seed", 0),
        resume_from=cfg.get("resume_from", None),
    )


# ---- Main training loop ----------------------------------------------------

async def train(cfg: TrainConfig) -> None:
    import tinker
    from tinker import AdamParams, SamplingParams
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.data_processing import (
        assemble_training_data, compute_advantages, remove_constant_reward_groups,
    )
    from tinker_cookbook.rl.metrics import incorporate_kl_penalty
    from tinker_cookbook.rl.rollouts import do_group_rollout

    def _strip_mask(d):
        # The Tinker server rejects a "mask" key in loss_fn_inputs; the
        # cookbook's train_step strips it before the API call.
        return tinker.Datum(
            model_input=d.model_input,
            loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items() if k != "mask"},
        )

    # Each run writes to a fresh timestamped subdirectory inside output_dir
    # so prior runs are never clobbered. `latest` symlink points at the most
    # recent run for convenience.
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(cfg.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    latest_link = os.path.join(cfg.output_dir, "latest")
    if os.path.islink(latest_link) or os.path.exists(latest_link):
        try:
            os.remove(latest_link)
        except IsADirectoryError:
            pass  # legacy non-symlink directory; leave it alone
    try:
        os.symlink(timestamp, latest_link)
    except OSError:
        pass  # symlinks not available; no big deal
    cfg.output_dir = run_dir
    _dump_config(cfg)
    print(f"[init] run dir: {run_dir}")

    # 1. Service + training client.
    svc = tinker.ServiceClient()
    if cfg.resume_from:
        # Resume from checkpoint with optimizer state preserved.
        tc = await svc.create_training_client_from_state_with_optimizer_async(
            path=cfg.resume_from,
        )
        print(f"[init] resumed from checkpoint (with optimizer): {cfg.resume_from}")
    else:
        tc = await svc.create_lora_training_client_async(
            base_model=cfg.model_name, rank=cfg.lora_rank,
        )
        print(f"[init] training client: {cfg.model_name} (LoRA rank {cfg.lora_rank})")

    # 2. Renderer (matched to the base model) + dataset.
    tokenizer = tc.get_tokenizer()
    renderer_name = model_info.get_recommended_renderer_name(cfg.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)
    print(f"[init] renderer: {renderer_name}")

    dataset = BoolMinDataset(
        config=BoolMinDatasetConfig(
            pool_dir=cfg.pool_dir,
            group_size=cfg.group_size,
            reward_config=cfg.reward_config,
            curriculum=cfg.curriculum,
            format_coef=cfg.reward_config.format_reward,
            seed=cfg.seed,
        ),
        renderer=renderer,
    )
    print(f"[init] dataset tier sizes = {dataset.stream.tier_sizes()}")

    # 3. Initial sampling client + KL reference (base model snapshot).
    sc = await tc.save_weights_and_get_sampling_client_async(name="init")
    ref_sc = None
    if cfg.kl_coeff > 0:
        # KL reference = base model weights, captured right after init and
        # never updated. Same snapshot as `sc` on step 0.
        ref_sc = sc

    sampling_params = SamplingParams(
        max_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
    )

    # 4. Training loop.
    log_rows: list[dict] = []
    totals = RunTotals()
    catastrophic_trunc_streak = 0
    for step in range(cfg.gradient_steps):
        t0 = time.time()

        # Policy wraps the sampling client with decode settings.
        policy = TinkerTokenCompleter(
            sampling_client=sc,
            max_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
        )

        # 4a. Batch of builders (one per prompt, each produces G envs).
        builders = dataset.get_batch(step=step, batch_size=cfg.batch_size)

        # 4b. Rollouts (G per prompt), concurrently.
        traj_groups = await asyncio.gather(*[
            do_group_rollout(env_group_builder=b, policy=policy)
            for b in builders
        ])

        # 4c. Filter constant-reward groups (zero-gradient).
        traj_groups = remove_constant_reward_groups(traj_groups)
        if not traj_groups:
            print(f"[step {step}] all groups had constant rewards, skipping update")
            continue

        # 4d. Advantages + Datum assembly.
        advantages = compute_advantages(traj_groups)
        data_D, _metadata = assemble_training_data(traj_groups, advantages)

        # 4e. KL penalty (async; queries ref model for logprobs).
        kl_metrics: dict = {}
        if ref_sc is not None:
            kl_metrics = await incorporate_kl_penalty(
                data_D, ref_sc,
                kl_penalty_coef=cfg.kl_coeff,
                kl_discount_factor=cfg.kl_discount,
            )

        # 4f. Forward-backward + optim step, overlapped.
        fb_fut = await tc.forward_backward_async(
            data=[_strip_mask(d) for d in data_D], loss_fn="importance_sampling",
        )
        opt_fut = await tc.optim_step_async(
            AdamParams(learning_rate=cfg.learning_rate),
        )
        fb_fut.result()
        opt_fut.result()

        # 4g. Refresh sampler with updated weights.
        sc = await tc.save_weights_and_get_sampling_client_async(name=f"step_{step}")

        # 4h. Aggregate metrics + cost + log.
        dt = time.time() - t0
        stats = extract_step_stats(
            step=step, dt_sec=dt, model_name=cfg.model_name,
            traj_groups=traj_groups, kl_metrics=kl_metrics, kl_enabled=ref_sc is not None,
        )
        totals.add(stats)
        row = stats.to_dict()
        row["cum_cost_usd"] = round(totals.total_cost_usd, 4)
        row["phase"] = _phase_label(step, cfg.curriculum)
        log_rows.append(row)

        # Truncated rollouts score through the normal reward path. They
        # usually emit no answer → ~0 reward → GRPO's group-relative advantage
        # naturally pushes the model away from runaway generation. We only
        # abort if truncation becomes catastrophic (≥50% for several steps),
        # which would indicate something fundamentally broken.
        if stats.hit_length_limit_rate > 0.0:
            print(
                f"  ⚠️ {stats.hit_length_limit_rate:.0%} of rollouts hit "
                f"max_new_tokens={cfg.max_new_tokens} (runaway CoT). "
                f"Scoring through reward fn; expect low rewards on those."
            )
        if stats.hit_length_limit_rate >= 0.5:
            catastrophic_trunc_streak += 1
            if catastrophic_trunc_streak >= 3:
                _dump_log(log_rows, cfg.output_dir)
                raise RuntimeError(
                    f"[step {step}] ≥50% truncation for {catastrophic_trunc_streak} "
                    f"consecutive steps. Something is fundamentally broken. "
                    f"Investigate before wasting more credits."
                )
        else:
            catastrophic_trunc_streak = 0

        if step % cfg.log_every == 0:
            print(
                f"[step {step:5d}] r={stats.reward_mean:.3f}±{stats.reward_std:.3f} "
                f"parse={stats.parseable_rate:.2f} correct={stats.correct_rate:.2f} "
                f"q={stats.quality_ratio_mean:.2f} "
                f"resp_len={stats.response_len_mean:.0f}"
                f"(max={stats.response_len_max}) "
                f"tok={stats.sample_tokens}/{stats.prompt_tokens} "
                f"${stats.cost_usd:.3f} cum=${totals.total_cost_usd:.2f} "
                f"dt={dt:.0f}s"
            )

        # Persist log every step (cheap, and survives crashes).
        _dump_log(log_rows, cfg.output_dir)

        # Save sample rollouts periodically for eyeballing.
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
    print(
        f"  tokens: prompt={totals.total_prompt_tokens:,} "
        f"sample={totals.total_sample_tokens:,} train={totals.total_train_tokens:,} "
        f"kl_ref={totals.total_kl_prefill_tokens:,}"
    )
    print(f"  final checkpoint: {final_path}")


# ---- Helpers ---------------------------------------------------------------

async def _save_checkpoint(tc, name: str, run_dir: str) -> str:
    """Save training state and return the Tinker checkpoint path.

    Blocks until the save completes and verifies we got a valid path back.
    Also writes the path to a local checkpoints.jsonl for reference.
    """
    fut = await tc.save_state_async(name=name)
    resp = fut.result()
    path = resp.path
    print(f"[checkpoint] {name} -> {path}")
    # Persist checkpoint paths locally so we can find them later.
    ckpt_log = os.path.join(run_dir, "checkpoints.jsonl")
    with open(ckpt_log, "a") as f:
        f.write(json.dumps({"name": name, "path": path}) + "\n")
    return path


def _phase_label(step: int, curriculum: tuple[CurriculumPhase, ...]) -> str:
    for phase in curriculum:
        if phase.start_step <= step < phase.end_step:
            return "+".join(t.value for t in phase.tiers)
    return "+".join(t.value for t in curriculum[-1].tiers)


def _dump_config(cfg: TrainConfig) -> None:
    path = os.path.join(cfg.output_dir, "train_config.json")
    with open(path, "w") as f:
        d = {
            **{k: v for k, v in asdict(cfg).items()
               if k not in ("reward_config", "curriculum")},
            "reward_config": asdict(cfg.reward_config),
            "curriculum": [
                {"start": p.start_step, "end": p.end_step,
                 "tiers": [t.value for t in p.tiers]}
                for p in cfg.curriculum
            ],
        }
        json.dump(d, f, indent=2)


def _dump_log(rows: list[dict], out_dir: str) -> None:
    path = os.path.join(out_dir, "train_log.jsonl")
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


# ---- CLI -------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true",
                   help="validate dataset + reward without calling Tinker")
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
    stream = InstanceStream(pool_dir=cfg.pool_dir)
    print(f"[dry-run] tier sizes: {stream.tier_sizes()}")
    rng = random.Random(cfg.seed)
    for step in (0, 1200, 3000):
        inst = stream.sample(step=step, curriculum=cfg.curriculum, rng=rng)
        prompt = format_prompt(inst.truth_table)
        br = compute_reward(
            truth_table=inst.truth_table,
            model_output=inst.reference.render(),
            reference=inst.reference,
            config=cfg.reward_config,
        )
        print(f"[dry-run] step={step:5d} tier={inst.tier.value:7s} "
              f"n_in={inst.truth_table.num_inputs} ref_nodes={inst.reference.gate_count} "
              f"self_reward={br.total:.3f}")
        print(f"  prompt[:120]: {prompt[:120].replace(chr(10), ' / ')}...")


if __name__ == "__main__":
    main()
