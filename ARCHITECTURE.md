# Architecture

## What's shared vs what's task-specific

The two experiments share an algorithm (GRPO via Tinker) but not a domain.
The algorithm scaffolding — training loop, KL handling, metric extraction,
cost accounting, curriculum scheduling, checkpoint plumbing — lives in
`rlvr_core/`. The domain pieces — verifier, instance generation, reward
function, environment — live under each task.

```
rlvr_core/
├── trainer.py           run_training() — the GRPO loop
├── metrics.py           StepStats, extract_step_stats, RunTotals, sample dump
├── curriculum.py        CurriculumPhase, sample_tier, phase_label
├── tier.py              Tier enum (easy / medium / hard / expert)
├── pricing.py           Tinker per-model token pricing + compute_cost
└── checkpoint.py        save_checkpoint helper

circuits/src/
├── data/                truth-table generation, training-pool builder
├── solver/              Espresso reference + boolean expression verifier
├── reward/reward_fn.py  continuous reward (correct + quality_ratio + format)
├── training/
│   ├── grpo_train.py    thin CLI: parses config, builds dataset, calls
│   │                    rlvr_core.run_training
│   ├── env.py           BoolMinEnv (ProblemEnv subclass with continuous reward)
│   ├── dataset.py       streams (instance → payload → ProblemGroupBuilder)
│   ├── instance_stream.py  byte-offset-indexed JSONL pool sampler
│   └── legacy/          pre-refactor originals — see below
└── eval/                in-domain + transfer-eval (GPQA, MATH, etc.)

rna/src/
├── data/                on-the-fly RNA structure generation
├── reward/reward_fn.py  continuous reward (match_fraction + perfect + format)
├── training/
│   ├── grpo_train.py    thin CLI: same shape as circuits, calls rlvr_core
│   ├── env.py           RNAEnv (ProblemEnv subclass)
│   ├── dataset.py       same shape as circuits, RNA payload type
│   ├── instance_stream.py  on-the-fly generator (no pre-generated pool)
│   └── legacy/          pre-refactor originals
└── eval/                in-domain ViennaRNA evaluation
```

### The plug-in contract

Each task's `grpo_train.py` is a thin CLI that:

1. parses a task-specific YAML config (its reward weights, optional pool dir)
2. builds a task-specific `Dataset` (which produces `ProblemGroupBuilder`s
   carrying that task's `Env` and reward fn)
3. defines a task-specific log-line formatter
4. calls `rlvr_core.run_training(cfg, build_dataset=..., format_step=...,
   task_name=...)`

The training loop is task-agnostic. Metrics flow through generically — every
float-valued key in the env's `tr.metrics` is auto-collected into
`StepStats.task_metrics`. To add a new metric a task only has to emit the
key from its env; no shared-core change is needed.

### Why the two tasks live in one repo

The finding is the *comparison*: matched algorithm + matched model + matched
budget, opposite-sign transfer. Splitting them into separate repos would
hide the matched-pair framing. Putting them side by side with a shared
training core makes the experimental control physical: anyone reading
`rlvr_core/trainer.py` can see that nothing about the algorithm differs
between the runs.

## The `legacy/` directories

The originals of `grpo_train.py`, `train_metrics.py`, and `curriculum.py` are
preserved under `<task>/src/training/legacy/`. They produced the published
results.

### Why they exist as forks in the first place

During the training campaign, RNA was forked from circuits while BoolMin was
still running. The fork let me incorporate lessons from BoolMin's run (KL
penalty awaiting, `_strip_mask` on Datums, checkpoint verification, cost
tracking, truncation watchdog) into RNA without destabilising the
in-progress BoolMin training. Bug fixes that landed in one fork were
back-ported manually to the other, often days later. By the time both runs
finished there were two near-identical 400-line files that had drifted in
small ways — the inevitable end state of two forks worked on under deadline.

### Why they're still in the repo

Reproducibility. The bit-for-bit code that produced the published GPQA
deltas matters. The refactor into `rlvr_core/` happened *after* the runs
completed; the shared core is behaviourally equivalent (verified by
`pytest`-able unit tests for metric extraction and curriculum scheduling)
but it isn't byte-for-byte the same code path. Anyone reproducing the
results from the original Tinker checkpoints should use `legacy/`.

### What new work should use

`rlvr_core/`. The legacy directories are frozen — don't modify them, don't
import from them. New experiments plug into `run_training` via the same
thin-CLI pattern that `circuits/src/training/grpo_train.py` and
`rna/src/training/grpo_train.py` already demonstrate.

## Design decisions worth surfacing

**`StepStats.task_metrics` is a flat dict, not a typed dataclass.** Each
task's env emits whatever it wants in `tr.metrics`, and the shared loop
averages every float-valued key. This trades a tiny amount of type safety
for the property that a new metric in a task's env shows up in the JSONL
log without touching `rlvr_core` at all. Wrong trade for a library, right
trade for a research harness.

**`TrainConfig` doesn't carry the reward config.** Each task's reward config
has a different schema (BoolMin: correctness/quality/format weights; RNA:
match_threshold, stability_bonus, length_match_reward). The reward config
is captured in the `build_dataset` closure and persisted alongside
`train_config.json` via the `extra_config_dump` parameter. The shared
trainer never has to know what fields a reward config has.

**The `Tier` enum is shared.** Both tasks use the same four-bucket labelling
(easy / medium / hard / expert). The `TierSpec` table — what those tiers
mean concretely (input count and density for BoolMin, length and depth for
RNA) — is task-specific.

**`instance_stream.py` is intentionally NOT shared.** BoolMin reads from
pre-generated JSONL pools because Espresso reference solutions are expensive
to compute upfront. RNA generates structures on the fly because ViennaRNA
verification is millisecond-cheap. Forcing both behind a single abstraction
would do violence to one of them. They both implement
`sample(step, curriculum) -> Instance`; that's the only shared contract.

**`env.py` is intentionally NOT shared.** The ProblemEnv subclasses both
follow the same pattern (override `step()` to emit continuous reward +
task-specific metrics) but the task-specific metric extraction is the whole
point — abstracting it would re-introduce the duplication in a different
form. Two ~120-line task envs that share a clear pattern is healthier than
one ~200-line "generic" env stuffed with config switches.
