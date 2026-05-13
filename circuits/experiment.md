# BoolMin-RLVR: Boolean Circuit Minimization as RLVR Training for General Reasoning

## Research Question

Does training language models via Reinforcement Learning with Verifiable Rewards (RLVR) on Boolean circuit minimization — an NP-complete inverse design task with trivial forward verification — improve general reasoning capabilities beyond the training domain?

## Motivation

Current RLVR training for reasoning models relies heavily on math (GSM8K, MATH, AIME) and code (LiveCodeBench) domains. NP-Engine (2025) showed that training on NP-hard combinatorial optimization transfers to general reasoning, but used classical CO problems (TSP, knapsack, etc.) that may overlap with pretraining data. Boolean circuit minimization from truth tables offers a cleaner test because:

1. **Unlikely to be in pretraining data** — truth-table-to-minimal-circuit is not a standard benchmark or textbook exercise format
2. **NP-complete** — logic minimization is provably hard (equivalent to minimum set cover)
3. **Trivially verifiable** — simulate the candidate circuit against the truth table in O(2^n) time
4. **Continuously scorable** — gate count relative to Espresso/ABC reference solution gives a quality gradient
5. **Unlimited instance generation** — random truth tables with controllable difficulty
6. **Requires compositional reasoning** — identifying shared subexpressions, don't-care exploitation, multi-level factorization

---

## Task Formulation

### Input Format

The model receives a truth table as a text prompt:

```
Given the following truth table for a Boolean function with 4 inputs (A, B, C, D) and 1 output (Y):

A B C D | Y
0 0 0 0 | 1
0 0 0 1 | 0
0 0 1 0 | 1
0 0 1 1 | 1
0 1 0 0 | 0
0 1 0 1 | 0
0 1 1 0 | 1
0 1 1 1 | 0
1 0 0 0 | 1
1 0 0 1 | 0
1 0 1 0 | 1
1 0 1 1 | 1
1 1 0 0 | 1
1 1 0 1 | 0
1 1 1 0 | 1
1 1 1 1 | 1

Find a minimal sum-of-products Boolean expression for Y.
Express your answer as: Y = <expression>
Use & for AND, | for OR, ~ for NOT. Example: Y = (A & ~B) | (C & D)
```

### Output Format

The model outputs a Boolean expression:

```
Y = (~B & ~D) | (C & ~D) | (A & C)
```

### Verification (Reward Signal)

1. **Correctness check (binary)**: Parse the expression, evaluate it for all 2^n input combinations, compare against the truth table. If any row mismatches, reward = 0.
2. **Quality score (continuous)**: If correct, compute `reward = reference_gate_count / model_gate_count`. A perfect match to Espresso = 1.0. Larger (worse) solutions get < 1.0. This can optionally be combined: `reward = correctness * quality_ratio`.

### Reference Solver

Use **Espresso** (via PyEDA's Python bindings) as the reference minimizer. Espresso is a well-established heuristic that produces near-optimal two-level SOP minimizations. For multi-level optimization, **ABC** can be used as an additional reference point.

---

## Instance Generation

### Difficulty Tiers

| Tier | Inputs | Outputs | ~Truth Table Rows | Estimated Difficulty |
|------|--------|---------|-------------------|---------------------|
| Easy | 3-4 | 1 | 8-16 | Warmup, solvable by inspection |
| Medium | 5-6 | 1 | 32-64 | Requires systematic minimization |
| Hard | 7-8 | 1 | 128-256 | Beyond manual Karnaugh maps |
| Expert | 5-6 | 2-3 | 32-64, multi-output | Shared subexpression optimization |

### Generation Strategy

For each difficulty tier:

1. **Random truth tables**: Sample output bits uniformly at random with a target density parameter `p ∈ [0.2, 0.8]` (fraction of minterms that are 1). Extreme densities (near 0 or 1) are trivially minimizable, so control this.
2. **Structured truth tables**: Generate truth tables from known circuits of target complexity, then present only the truth table. This ensures non-trivial minimization exists.
3. **Don't-care variants**: For a subset of instances, include don't-care entries (`X`) in the truth table, which allows further minimization opportunities and tests a different reasoning skill.

### Dataset Sizes

| Split | Purpose | Size |
|-------|---------|------|
| RLVR Training Pool | On-the-fly generation during training | Unlimited (generated per batch) |
| In-Domain Eval (BoolMin-Eval) | Fixed eval set for circuit minimization | 500 instances (125 per tier) |
| Held-Out Difficulty | Larger instances (9-10 inputs) not seen in training | 100 instances |

---

## Training Pipeline

### Base Models

**Originally targeted** (not available on Tinker's served list):
| Model | Parameters |
|-------|-----------|
| Qwen2.5-3B-Base | 3B |
| Qwen2.5-7B-Base | 7B |
| Qwen3-4B-Base | 4B |

**Actual models used** — Tinker only serves a subset of Qwen3, and no small
Qwen3 base models. We use the instruct-tuned variants instead:

| Model | Parameters | $/M tokens | Role |
|-------|-----------|------------|------|
| Qwen3-4B-Instruct-2507 | 4B | $0.22 | Smoke test + pilot |
| Qwen3-8B | 8B | $0.40 | Main experiment |
| Llama-3.2-1B | 1B | $0.09 | Cheapest fallback (needs HF_TOKEN) |

Trade-off: instruct-tuned models have already been RL'd on general tasks, so
"does RLVR improve reasoning?" is a slightly weaker claim than on base models.
Partially mitigated by the novelty of Boolean-minimization distribution. See
`docs/tinker_notes.md` §"Verified API corrections" for the served-model list.

### Training Configuration

**Algorithm**: GRPO (Group Relative Policy Optimization), following DeepSeek-R1 / NP-Engine

**Key Hyperparameters** (starting points, will need tuning):

```yaml
training:
  algorithm: GRPO
  learning_rate: 1e-6
  batch_size: 256          # prompts per batch
  num_generations: 8       # rollouts per prompt (G in GRPO)
  max_new_tokens: 2048     # enough for reasoning + expression
  kl_coeff: 0.01           # KL penalty coefficient
  entropy_bonus: 0.01      # prevent mode collapse
  gradient_steps: 5000     # primary training run
  warmup_steps: 100

reward:
  correctness_weight: 1.0  # binary: expression matches truth table
  quality_weight: 0.5      # continuous: gate count ratio (only if correct)
  format_reward: 0.1       # small bonus for parseable output format

difficulty_curriculum:
  phase_1: [0, 1000]       # Easy only (3-4 inputs)
  phase_2: [1000, 2500]    # Easy + Medium (3-6 inputs)
  phase_3: [2500, 5000]    # All tiers (3-8 inputs)
```

### Reward Function Design

```python
def compute_reward(truth_table, model_output, reference_solution):
    """
    Returns reward in [0, 1].
    """
    # Step 1: Parse the model's Boolean expression
    expr = parse_boolean_expression(model_output)
    if expr is None:
        return 0.0  # Unparseable -> zero reward

    # Step 2: Verify correctness against truth table
    for row in truth_table:
        inputs, expected_output = row
        actual_output = evaluate_expression(expr, inputs)
        if actual_output != expected_output:
            return 0.0  # Any mismatch -> zero reward

    # Step 3: Compute quality score
    model_gates = count_gates(expr)        # literals + operators
    ref_gates = count_gates(reference_solution)

    quality = min(ref_gates / model_gates, 1.0)  # cap at 1.0

    return quality  # Correct solutions scored by efficiency
```

### Infrastructure

Use **tinker** from Thinking Machines Lab (supports GRPO with custom reward functions).

See https://tinker-docs.thinkingmachines.ai/tinker/ for documentation
See https://github.com/thinking-machines-lab/tinker for SDK codebase
See https://github.com/thinking-machines-lab/tinker-cookbook for post-training examples

The reward function runs as a separate process:

1. Training framework generates rollouts
2. Rollouts sent to reward server
3. Reward server: parse expression → verify against truth table → score gate count → return reward
4. Training framework updates policy with GRPO

---

## Evaluation Protocol

### In-Domain Evaluation

**BoolMin-Eval**: The fixed 500-instance evaluation set. Metrics:

| Metric | Description |
|--------|-------------|
| Correctness Rate | % of outputs that are functionally correct circuits |
| Avg Quality Ratio | Mean(reference_gates / model_gates) for correct solutions |
| Optimal Rate | % of solutions matching or beating Espresso's gate count |
| Format Compliance | % of outputs that are parseable as Boolean expressions |

Report per difficulty tier and overall.

### Out-of-Distribution Generalization (within domain)

| Test | Description |
|------|-------------|
| Larger inputs | 9-10 input truth tables (never seen in training) |
| Multi-output | 2-3 output functions (if not trained on multi-output) |
| POS format | Ask for product-of-sums instead of sum-of-products |

### Cross-Domain Reasoning Transfer (the key experiment)

Evaluate the RLVR-trained model on standard reasoning benchmarks and compare against the base model (zero-shot, no fine-tuning on these benchmarks):

| Benchmark | Category | Why It Matters |
|-----------|----------|----------------|
| MATH-500 | Mathematical reasoning | Standard RLVR transfer benchmark |
| GSM8K | Grade school math | Baseline reasoning |
| AIME 2024 | Competition math | Hard reasoning |
| ARC-Challenge | Science reasoning | Non-math transfer |
| MMLU-Pro | Broad knowledge + reasoning | General capability |
| BBH (Big Bench Hard) | Diverse reasoning tasks | Compositional reasoning |
| LiveCodeBench | Code generation | Structured output transfer |
| NPHardEval (subset) | Combinatorial reasoning | Closest domain comparison |

### Ablation Studies

| Ablation | What It Tests |
|----------|--------------|
| Binary reward only (no quality signal) | Does the continuous gate-count signal matter? |
| No curriculum (all difficulties from start) | Does difficulty scheduling help? |
| Random expressions as training data | Is the *structure* of Boolean minimization important, or just having a verifiable reward? |
| Train on math (MATH/GSM8K) with same compute budget | Direct comparison: Boolean minimization vs math for reasoning transfer |
| Train on NP-Engine tasks with same compute budget | Direct comparison: Boolean minimization vs CO problems |
| Combined training (BoolMin + Math) | Does multi-domain RLVR compound? |

### Control Experiments

| Control | Purpose |
|---------|---------|
| Base model (no RLVR) | Baseline |
| SFT on BoolMin solutions (no RL) | Isolate RL contribution vs data exposure |
| RLVR with shuffled truth tables (broken verification) | Confirm reward signal is doing the work |

---

## Repo Structure

```
boolmin-rlvr/
├── README.md
├── configs/
│   ├── train_3b.yaml           # Training config for Qwen2.5-3B
│   ├── train_7b.yaml           # Training config for Qwen2.5-7B
│   └── eval.yaml               # Evaluation config
├── src/
│   ├── data/
│   │   ├── truth_table_gen.py  # Instance generator (random + structured)
│   │   ├── difficulty.py       # Difficulty tier definitions and curriculum
│   │   └── format.py           # Truth table → prompt formatting
│   ├── solver/
│   │   ├── espresso_ref.py     # Espresso reference solver (via PyEDA)
│   │   ├── abc_ref.py          # ABC reference solver (optional)
│   │   └── verify.py           # Expression parser + truth table verification
│   ├── reward/
│   │   ├── reward_fn.py        # GRPO reward function
│   │   └── reward_server.py    # Reward computation server for veRL/OpenRLHF
│   ├── training/
│   │   ├── grpo_train.py       # Main RLVR training loop
│   │   └── curriculum.py       # Difficulty curriculum scheduler
│   └── eval/
│       ├── boolmin_eval.py     # In-domain scoring against the eval pool
│       ├── benchmarks.py       # Cross-domain loaders/scorers
│       │                       # (MATH-500, GPQA Diamond, IFEval, GSM8K, ARC)
│       ├── tinker_inference.py # Tinker SamplingClient driver
│       └── run_eval.py         # Eval CLI (in-domain + cross-domain)
├── data/
│   ├── boolmin_eval_500.jsonl  # Fixed in-domain eval set
│   └── ood_eval_100.jsonl      # Out-of-distribution eval set
├── scripts/
│   ├── generate_eval_data.py   # Generate and freeze eval datasets
│   ├── run_training.sh         # Training launch script
│   ├── run_eval.sh             # Full evaluation pipeline
│   └── run_ablations.sh        # All ablation experiments
└── analysis/
    └── plot_run.py             # Per-run training trajectory plots
```

---

## Implementation Priority Order

### Phase 1: Core Infrastructure (Week 1-2)
1. `truth_table_gen.py` — random truth table generation with difficulty control
2. `espresso_ref.py` — Espresso wrapper for reference minimizations
3. `verify.py` — Boolean expression parser and truth table verification
4. `reward_fn.py` — complete reward function
5. `generate_eval_data.py` — generate and freeze eval datasets
6. Unit tests for all of the above

### Phase 2: Training Pipeline (Week 2-3)
7. `format.py` — prompt templates
8. Integration with veRL or OpenRLHF (GRPO with custom rewards)
9. `grpo_train.py` — training loop with curriculum
10. Pilot training run on Qwen2.5-3B (1-2 GPU days)

### Phase 3: Evaluation (Week 3-4)
11. `boolmin_eval.py` — in-domain evaluation
12. `benchmarks.py` + `run_eval.py` — cross-domain benchmarks
    (MATH-500, GPQA Diamond, IFEval, GSM8K, ARC-Challenge) served via Tinker
13. Run full evaluation suite on pilot model
14. Iterate on hyperparameters based on results

### Phase 4: Main Experiments (Week 4-6)
15. Full training run on Qwen2.5-7B
16. All ablation experiments
17. Control experiments
18. Analysis and writeup

---

## Key Dependencies

```
# Core
torch >= 2.1
transformers >= 4.40
pyeda >= 0.29.0          # Espresso bindings
verl >= 0.3.0            # or openrlhf for GRPO training

# Evaluation
lm-eval >= 0.4.0         # lm-evaluation-harness for benchmarks

# Utilities
numpy
pandas
matplotlib
jsonlines
pyyaml
```

---

## Expected Outcomes and Success Criteria

### Optimistic Scenario
- BoolMin RLVR training improves MATH-500 by 3-5+ points over base model
- Transfer observed across multiple benchmark categories
- Quality signal (gate count) provides additional benefit over binary correctness
- Results comparable to or better than math-only RLVR with same compute

### Realistic Scenario
- In-domain performance is strong (>80% correctness on Easy/Medium)
- Some transfer to math/reasoning benchmarks (1-3 points)
- Transfer concentrated on structured/logical reasoning tasks (BBH, ARC)
- Combined training (BoolMin + Math) outperforms either alone

### Minimum Viable Result
- Clean demonstration that Boolean minimization can serve as RLVR training signal
- In-domain generalization to unseen difficulty levels
- Any statistically significant cross-domain transfer
- Novel contribution regardless: first use of inverse engineering design for RLVR

### Negative Result (Still Publishable)
- If no cross-domain transfer: contributes to the debate on RLVR limitations
- If transfer only from combined training: shows domain complementarity
- Analysis of *why* it doesn't transfer would be valuable (e.g., reasoning types)

---

## Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| Model can't learn to output valid Boolean expressions | Add SFT warmup phase on easy examples before RLVR |
| Espresso too slow for large instances during training | Pre-compute reference solutions; cache; limit to ≤8 inputs |
| Reward hacking (e.g., outputting tautologies) | Verification catches this; correctness is binary |
| Training instability with GRPO | Start with well-tested configs from DeepSeek-R1 / Open-Reasoner-Zero |
| No cross-domain transfer | Still publishable; run combined training ablation |
| Compute constraints | Start with 3B model; 7B needs ~4-8 A100s for 2-3 days |

---

## Related Work (for paper positioning)

Position the paper at the intersection of three threads:

1. **RLVR for reasoning**: DeepSeek-R1, Open-Reasoner-Zero, NP-Engine — we extend to inverse engineering design
2. **LLMs for EDA/circuits**: Veritas, EngDesign, CIRCUIT benchmark — we use circuits as training signal, not application target
3. **The RLVR generalization debate**: "Does RLVR truly expand reasoning?" papers — we provide evidence from a novel, non-overlapping domain

Key differentiator: **First work to use inverse engineering design (specifically Boolean circuit minimization) as an RLVR training task for improving general LLM reasoning.**
