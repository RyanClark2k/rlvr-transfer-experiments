# BoolMin-RLVR

Boolean Circuit Minimization as RLVR Training for General Reasoning.

See `experiment.md` for the full research design.

## Layout

- `src/data/` — truth-table instance generation, difficulty tiers, prompt formatting
- `src/solver/` — Espresso/ABC reference solvers, expression parser and verifier
- `src/reward/` — GRPO reward function and reward server
- `src/training/` — training loop and curriculum scheduler
- `src/eval/` — in-domain and cross-domain evaluation
- `configs/` — YAML training/eval configs
- `scripts/` — launch scripts
- `tests/` — unit tests

## Status

Skeleton only. See `experiment.md` §"Implementation Priority Order".
