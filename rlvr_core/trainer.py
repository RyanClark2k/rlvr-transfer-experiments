"""GRPO training loop on Tinker.

Structure mirrors the canonical GRPO pattern documented in tinker-cookbook:

    1. Build TrainingClient + initial SamplingClient
    2. Loop:
        a. Sample batch of prompts from curriculum-driven dataset
        b. Roll out G completions per prompt via `do_group_rollout`
        c. Compute advantages, assemble Datum list
        d. Incorporate KL penalty if kl_coeff > 0
        e. forward_backward_async + optim_step_async (overlapped)
        f. Refresh sampling client with new weights

The loop is task-agnostic. Each task plugs in via:
  - `build_dataset(renderer) -> Dataset`   provides curriculum-driven batches
                                            of `ProblemGroupBuilder`s. The
                                            dataset captures task-specific
                                            reward config and instance source.
  - `format_step(stats) -> str`            renders a one-line stdout summary
                                            highlighting the metrics this
                                            task cares about.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from rlvr_core.checkpoint import save_checkpoint
from rlvr_core.curriculum import CurriculumPhase, phase_label
from rlvr_core.metrics import (
    RunTotals, StepStats, dump_sample_rollouts, extract_step_stats,
)


@dataclass
class TrainConfig:
    """Shared training hyperparameters. Task-specific config (reward weights,
    pool dirs, etc.) lives on the task side and is captured in the
    `build_dataset` closure plus the optional `extra_config_dump`.
    """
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
    curriculum: tuple[CurriculumPhase, ...]
    output_dir: str
    save_every: int
    log_every: int
    seed: int
    resume_from: str | None = None  # Tinker checkpoint path


def _default_format_step(stats: StepStats) -> str:
    """Fallback formatter when a task doesn't supply its own.

    Surfaces only the shared fields; task-specific metrics still go into the
    JSONL log via `stats.to_dict()`.
    """
    return (
        f"r={stats.reward_mean:.3f}±{stats.reward_std:.3f} "
        f"resp_len={stats.response_len_mean:.0f}"
        f"(max={stats.response_len_max}) "
        f"tok={stats.sample_tokens}/{stats.prompt_tokens} "
        f"${stats.cost_usd:.3f}"
    )


async def run_training(
    cfg: TrainConfig,
    *,
    task_name: str,
    build_dataset: Callable[[Any], Any],
    format_step: Callable[[StepStats], str] | None = None,
    extra_config_dump: dict | None = None,
) -> None:
    """Run GRPO training for `cfg.gradient_steps` steps.

    Args:
      cfg:              Shared training hyperparameters.
      task_name:        Short label for stdout ("boolmin", "rna", ...).
      build_dataset:    Closure that takes a renderer and returns a Dataset
                        with `get_batch(step, batch_size) -> list[builder]`.
      format_step:      Task-specific one-line summary formatter.
      extra_config_dump: Optional dict merged into `train_config.json` so
                        task-specific config (reward weights, pool paths)
                        gets persisted alongside the shared fields.
    """
    # Tinker import is deferred to keep dry-run / smoke imports light.
    import tinker
    from tinker import AdamParams, SamplingParams
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.data_processing import (
        assemble_training_data, compute_advantages, remove_constant_reward_groups,
    )
    from tinker_cookbook.rl.metrics import incorporate_kl_penalty
    from tinker_cookbook.rl.rollouts import do_group_rollout

    fmt = format_step or _default_format_step

    def _strip_mask(d):
        # Tinker server rejects "mask" in loss_fn_inputs; the cookbook's
        # train_step strips it before the API call.
        return tinker.Datum(
            model_input=d.model_input,
            loss_fn_inputs={k: v for k, v in d.loss_fn_inputs.items() if k != "mask"},
        )

    # Timestamped run dir + `latest` symlink for convenience. Prior runs are
    # never clobbered.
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
        pass
    cfg.output_dir = run_dir
    _dump_config(cfg, extra_config_dump)
    print(f"[init] task={task_name} run dir: {run_dir}")

    # Training client (resume preserves optimizer state).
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

    # Renderer matched to the base model.
    tokenizer = tc.get_tokenizer()
    renderer_name = model_info.get_recommended_renderer_name(cfg.model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)
    print(f"[init] renderer: {renderer_name}")

    # Task-specific dataset (captures reward config, instance source).
    dataset = build_dataset(renderer)

    # Initial sampling client + KL reference (base-model snapshot, never
    # updated when KL is on).
    sc = await tc.save_weights_and_get_sampling_client_async(name="init")
    ref_sc = sc if cfg.kl_coeff > 0 else None

    sampling_params = SamplingParams(
        max_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
    )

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

        # Batch of EnvGroupBuilders (one per prompt; each produces G envs).
        builders = dataset.get_batch(step=step, batch_size=cfg.batch_size)

        # Rollouts (G per prompt), concurrently.
        traj_groups = await asyncio.gather(*[
            do_group_rollout(env_group_builder=b, policy=policy)
            for b in builders
        ])

        # Drop zero-gradient groups (constant reward across all G rollouts).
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

        # Forward-backward + optim step, overlapped.
        fb_fut = await tc.forward_backward_async(
            data=[_strip_mask(d) for d in data_D], loss_fn="importance_sampling",
        )
        opt_fut = await tc.optim_step_async(
            AdamParams(learning_rate=cfg.learning_rate),
        )
        fb_fut.result()
        opt_fut.result()

        # Refresh sampler with updated weights.
        sc = await tc.save_weights_and_get_sampling_client_async(
            name=f"step_{step}",
        )

        # Aggregate metrics + cost + log.
        dt = time.time() - t0
        stats = extract_step_stats(
            step=step, dt_sec=dt, model_name=cfg.model_name,
            traj_groups=traj_groups, kl_metrics=kl_metrics,
            kl_enabled=ref_sc is not None,
        )
        totals.add(stats)
        row = stats.to_dict()
        row["cum_cost_usd"] = round(totals.total_cost_usd, 4)
        row["phase"] = phase_label(step, cfg.curriculum)
        log_rows.append(row)

        # Truncation watchdog: warn if any rollouts hit max_tokens; abort if
        # ≥50% truncated for 3+ consecutive steps (something is broken).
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
                    f"[step {step}] ≥50% truncation for "
                    f"{catastrophic_trunc_streak} consecutive steps. "
                    f"Aborting before more credits are wasted."
                )
        else:
            catastrophic_trunc_streak = 0

        if step % cfg.log_every == 0:
            print(
                f"[step {step:5d}] {fmt(stats)} "
                f"cum=${totals.total_cost_usd:.2f} dt={dt:.0f}s"
            )

        # Persist log every step (cheap, survives crashes).
        _dump_log(log_rows, cfg.output_dir)

        if step % max(1, cfg.log_every) == 0:
            dump_sample_rollouts(
                step=step, traj_groups=traj_groups, renderer=renderer,
                out_dir=os.path.join(cfg.output_dir, "sample_rollouts"),
            )

        if step and step % cfg.save_every == 0:
            ckpt_path = await save_checkpoint(
                tc, f"step_{step:06d}", cfg.output_dir,
            )
            row["checkpoint"] = ckpt_path

    final_path = await save_checkpoint(tc, "final", cfg.output_dir)
    _dump_log(log_rows, cfg.output_dir)
    print(f"[done] {cfg.gradient_steps} steps, total cost ${totals.total_cost_usd:.2f}")
    print(
        f"  tokens: prompt={totals.total_prompt_tokens:,} "
        f"sample={totals.total_sample_tokens:,} "
        f"train={totals.total_train_tokens:,} "
        f"kl_ref={totals.total_kl_prefill_tokens:,}"
    )
    print(f"  final checkpoint: {final_path}")


def _dump_config(cfg: TrainConfig, extra: dict | None) -> None:
    path = os.path.join(cfg.output_dir, "train_config.json")
    d = {
        **{k: v for k, v in asdict(cfg).items() if k != "curriculum"},
        "curriculum": [
            {"start": p.start_step, "end": p.end_step,
             "tiers": [t.value for t in p.tiers]}
            for p in cfg.curriculum
        ],
        "git": _git_state(),
    }
    if extra:
        d["task_config"] = extra
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def _git_state() -> dict[str, str | bool]:
    """Capture the producing commit and whether the working tree was dirty.

    Best-effort: returns {"available": False} if not in a git repo or git is
    not installed. Never raises — a missing git state shouldn't abort training.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        # `git status --porcelain` is empty when the tree is clean.
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip())
        return {"available": True, "sha": sha, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"available": False}


def _dump_log(rows: list[dict], out_dir: str) -> None:
    path = os.path.join(out_dir, "train_log.jsonl")
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
