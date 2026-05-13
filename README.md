# rlvr-transfer-experiments

Paired RLVR experiments on Qwen3-4B — same model, same algorithm (GRPO via
Tinker), matched training budget, varying only the task domain. The two
checkpoints produce opposite-sign cross-domain transfer to general reasoning.

| Task | In-domain learning | GPQA Diamond transfer (vs. base) |
|---|---|---|
| **BoolMin** — Boolean circuit minimization, Espresso verifier  | monotonic improvement | **+3.5pp** (step-50: +1.5pp → step-250: +3.5pp) |
| **RNAmin** — RNA inverse folding, ViennaRNA verifier            | 30% → 52% perfect solve | **−4.1pp** |

Same algorithm, same model, same budget. Task choice flips the sign. That's
the result.

> **n=1 per condition.** GPQA Diamond is 198 questions, so the ±3.5–4.1pp
> deltas above each rest on a single training seed. The BoolMin monotonic
> growth from +1.5 (step 50) to +3.5 (step 250) is the strongest evidence
> the BoolMin effect is real rather than sampling noise, but a second seed
> is the right way to firm up the claim. A seed-42 replication of the
> 250-step BoolMin run is in flight (`circuits/configs/trial_seed42.yaml`,
> `circuits/runs/trial_seed42/`); this README will be updated with the
> two-seed mean once it lands.

## Repo layout

```
rlvr_core/                shared GRPO training loop, metrics, cost accounting,
                          curriculum scheduler, Tinker checkpoint plumbing
circuits/                 BoolMin task — pyEDA/Espresso verifier, data pools,
                          reward function, environment, eval
rna/                      RNAmin task — ViennaRNA verifier, on-the-fly
                          structure generation, reward function, environment,
                          eval
```

See `ARCHITECTURE.md` for the rationale behind the shared core and what's
intentionally task-specific.

## Install

Each task lives in its own venv (the `src/` package name collides between
tasks so they can't share an env). `rlvr_core` is installed as a path
dependency from each task.

```bash
# BoolMin
cd circuits
uv venv
uv pip install -e . --extra train --extra eval
python -m src.training.grpo_train --config configs/train_3b.yaml --dry-run

# RNAmin (separate venv, separate dir)
cd rna
uv venv
uv pip install -e . --extra train --extra eval
python -m src.training.grpo_train --config configs/train_main.yaml --dry-run
```

`--extra train` pulls in `tinker` and `tinker-cookbook` for real training;
omit it for analysis/dry-runs only.

## Reproducing the published results

The blog posts cite specific run dirs and eval results under each task's
`results/` directory. The originals that produced those numbers are preserved
under `<task>/src/training/legacy/` — see `ARCHITECTURE.md` for why.

## Run shapes

Both tasks use the same training command shape and produce the same on-disk
layout:

```
<task>/runs/<run-id>/<timestamp>/
├── train_config.json        full hyperparameter snapshot
├── train_log.jsonl          per-step metrics (token counts, cost, rewards,
│                             task-specific extras like quality_ratio or
│                             match_fraction)
├── checkpoints.jsonl        list of Tinker checkpoint paths
└── sample_rollouts/         decoded rollouts every `log_every` steps
```

This is enforced by `rlvr_core/trainer.py` — both tasks log identically,
which is why the cross-task comparison plots in the blog posts are
apples-to-apples.

## Tests

```bash
# shared training core
cd /path/to/repo && python -m pytest rlvr_core/tests/

# per-task (verifier, data gen, reward fn)
cd circuits && python -m pytest tests/
cd rna && python -m pytest tests/
```
