# RNAmin-RLVR: RNA Inverse Folding as RLVR Training for General Reasoning

## Research Question

Does training language models via Reinforcement Learning with Verifiable Rewards (RLVR) on RNA inverse folding — a biological inverse design task with trivial forward verification — improve general reasoning capabilities beyond the training domain?

## Motivation

Current RLVR training for reasoning models relies on math (GSM8K, MATH, AIME), code (LiveCodeBench), and classical combinatorial optimization (NP-Engine: TSP, knapsack, graph coloring). All of these live in the "discrete math / CS theory" neighborhood. We propose RNA inverse folding as a fundamentally different RLVR training domain because:

1. **Genuinely novel domain for RLVR** — no prior work uses biological design tasks as RLVR training signal for general reasoning transfer. This is the first bridge between computational biology and RLVR.
2. **Far from pretraining data** — dot-bracket → nucleotide-sequence is not a standard benchmark format. Unlike TSP or knapsack, it's unlikely to be memorized.
3. **Inverse design, not forward optimization** — the model must synthesize a solution (an RNA sequence) from a structural specification, rather than optimizing a tour or packing. This exercises compositional design reasoning.
4. **Millisecond verification** — ViennaRNA's `RNAfold` verifies a candidate sequence in <10ms. No LP solver, no simulator — just a fast C library call.
5. **Continuously scorable** — normalized Hamming distance on the predicted structure vs. target, ensemble defect, or MFE gap all provide smooth reward gradients.
6. **Unlimited instance generation** — random dot-bracket structures with controllable length, branching, and motif complexity.
7. **Requires reasoning about complementarity and long-range dependencies** — Watson-Crick pairing, loop stability, stacking energies, and how local choices propagate globally.

### Key Differentiator from NP-Engine

NP-Engine showed that RLVR on NP-hard combinatorial optimization transfers to general reasoning. But their 10 tasks (TSP, knapsack, graph coloring, max-cut, etc.) are all classical CS problems that likely overlap with pretraining data and exercise similar search/constraint-satisfaction skills. RNA inverse folding is:

- From **biology**, not discrete math — if transfer occurs, it demonstrates RLVR generalization across a much wider domain gap
- An **inverse design** problem (structure → sequence) rather than a forward optimization (minimize tour length)
- Grounded in **physical principles** (thermodynamics of RNA folding) rather than abstract graph theory

If RNA-RLVR transfers to math/logic benchmarks comparably to NP-Engine, that's a strong result showing the specific task domain doesn't matter — only the "hard inverse / easy forward" structure. If it transfers differently (e.g., to different benchmark subsets), that reveals something about which reasoning skills are fungible.

---

## Task Formulation

### Input Format

The model receives a target RNA secondary structure in dot-bracket notation:

```
Given the following RNA secondary structure in dot-bracket notation:

..(((..(((....)))..(((...)))..)))..

Design an RNA sequence (using A, U, G, C) that folds into this exact structure.
Rules:
- Paired positions (matching parentheses) must form valid Watson-Crick or wobble base pairs: A-U, G-C, or G-U
- The sequence must fold into the target structure as its minimum free energy (MFE) structure

Express your answer as: SEQUENCE = <your sequence>
Example: SEQUENCE = GGGAAACCC
```

### Output Format

The model outputs an RNA sequence:

```
SEQUENCE = AAGGGCCUUUAAAGGGUUUCCGGGAAACCCUUAA
```

### Verification (Reward Signal)

1. **Correctness check**: Fold the candidate sequence with ViennaRNA's `RNAfold`. Compare the predicted MFE structure (dot-bracket) against the target structure character-by-character.
2. **Reward computation**:
   - Let `match_fraction` = fraction of positions where predicted structure matches target
   - If `match_fraction == 1.0` (perfect fold): `reward = 1.0`
   - If `match_fraction >= 0.8`: `reward = match_fraction * 0.9` (partial credit for near-solutions)
   - If `match_fraction < 0.8`: `reward = 0.0` (too far off, no signal from noise)
   - **Bonus for thermodynamic stability**: for perfect solutions, add a small bonus `min(0.1, -MFE_energy / 50.0)` to reward more stable designs

```python
import RNA  # ViennaRNA Python bindings

def compute_reward(target_structure, model_output):
    """Returns reward in [0, 1.1]."""
    # Step 1: Parse sequence from model output
    seq = parse_sequence(model_output)
    if seq is None or len(seq) != len(target_structure):
        return 0.0  # Unparseable or wrong length

    # Step 2: Validate base composition (only A, U, G, C)
    if not all(c in 'AUGC' for c in seq):
        return 0.0

    # Step 3: Fold with ViennaRNA
    predicted_structure, mfe = RNA.fold(seq)

    # Step 4: Compare structures
    assert len(predicted_structure) == len(target_structure)
    matches = sum(1 for a, b in zip(predicted_structure, target_structure) if a == b)
    match_fraction = matches / len(target_structure)

    if match_fraction == 1.0:
        stability_bonus = min(0.1, -mfe / 50.0)
        return 1.0 + stability_bonus
    elif match_fraction >= 0.8:
        return match_fraction * 0.9
    else:
        return 0.0
```

### Why This Reward Design

- **Binary threshold at 0.8**: RNA structures either mostly fold correctly or are completely wrong due to cooperative folding — partial structures below 80% are essentially random. This avoids rewarding noise.
- **Continuous above 0.8**: Encourages the model to fix the last few mismatches in near-solutions.
- **Stability bonus**: Among correct solutions, thermodynamically more stable sequences are more robust designs. This provides a quality gradient analogous to BoolMin's gate count ratio.

---

## Instance Generation

### Structure Generation Strategy

Generate random valid dot-bracket strings using a grammar-based approach:

```python
import random

def generate_structure(target_length, min_stem=3, max_stem=8, min_loop=3, max_loop=8):
    """Generate a random valid dot-bracket structure."""
    # Recursive: either add unpaired region, or add a stem-loop, or nest
    # Ensures all structures are valid (balanced parentheses, min loop size 3)
    ...
```

Key constraints for valid RNA structures:
- Minimum hairpin loop size: 3 unpaired nucleotides
- Minimum stem length: 3 base pairs (shorter stems are thermodynamically unstable)
- Balanced parentheses (every `(` has a matching `)`)
- Controllable nesting depth for difficulty scaling

### Difficulty Tiers

| Tier | Length (nt) | Max Nesting Depth | Structural Complexity | Estimated Difficulty |
|------|-------------|-------------------|----------------------|---------------------|
| Easy | 20-35 | 1-2 | Single hairpin or simple stem-loop | Warmup |
| Medium | 35-60 | 2-3 | 2-3 stem-loops, possible internal loops | Requires systematic reasoning |
| Hard | 60-100 | 3-4 | Multi-branch loops, pseudoknot-free complex folds | Challenging |
| Expert | 100-150 | 4+ | Multiple domains, long-range interactions | Beyond simple heuristics |

### Density Control

Control the fraction of paired vs. unpaired positions:
- **Sparse structures** (30-40% paired): many unpaired regions, fewer constraints → easier
- **Dense structures** (50-70% paired): many stems, more coupled constraints → harder

### Dataset Sizes

| Split | Purpose | Size |
|-------|---------|------|
| RLVR Training Pool | On-the-fly generation during training | Unlimited |
| In-Domain Eval (RNA-Eval) | Fixed eval set | 400 instances (100 per tier) |
| Eterna100 | Standard benchmark from community | 100 instances |
| Held-Out Difficulty | 150-200nt structures not in training | 50 instances |

---

## Budget Analysis & Model Selection

### Budget: $100

#### Token Estimates per Training Step

- **Prompt**: ~250 tokens (dot-bracket structure + instructions)
- **Response**: ~400 tokens (with chain-of-thought reasoning + sequence output)
- **Config**: batch_size=32 prompts, num_generations=4 rollouts per prompt
- **Rollouts per step**: 32 × 4 = 128

Per step:
| Component | Tokens | Rate | Cost |
|-----------|--------|------|------|
| Prefill | 128 × 250 = 32K | model-dependent | — |
| Sample | 128 × 400 = 51.2K | model-dependent | — |
| Train | ~51.2K | model-dependent | — |

#### Model Comparison

| Model | Prefill/M | Sample/M | Train/M | Cost/Step | Steps for $80* | Role |
|-------|-----------|----------|---------|-----------|----------------|------|
| Qwen3-4B-Instruct-2507 | $0.07 | $0.22 | $0.22 | ~$0.016 | ~5,000 | **Primary** |
| Qwen3-8B | $0.13 | $0.40 | $0.40 | ~$0.029 | ~2,750 | Stretch |
| Llama-3.2-1B | $0.03 | $0.09 | $0.09 | ~$0.007 | ~11,400 | Pilot/debug |

*Reserving $20 for evaluation inference.

#### Budget Allocation

| Phase | Model | Steps | Est. Cost |
|-------|-------|-------|-----------|
| Pilot (debug reward fn, verify training works) | Llama-3.2-1B | 500 | ~$3.50 |
| Smoke test (verify Qwen3-4B learns) | Qwen3-4B-Instruct-2507 | 500 | ~$8.00 |
| Main training run | Qwen3-4B-Instruct-2507 | 3,500 | ~$56.00 |
| In-domain eval (RNA-Eval + Eterna100) | Qwen3-4B-Instruct-2507 | inference only | ~$2.00 |
| Cross-domain eval (MATH-500, GSM8K, BBH, etc.) | Qwen3-4B-Instruct-2507 | inference only | ~$8.00 |
| Ablation: binary reward only | Qwen3-4B-Instruct-2507 | 2,000 | ~$16.00* |
| **Total** | | | **~$93.50** |

*The ablation is optional — only run if main experiment shows positive transfer. If budget is tight, cut the ablation and save $16.

**Trade-off note**: Using Qwen3-4B-Instruct rather than a base model means the model has already been instruction-tuned and RL'd. This weakens the "RLVR improves reasoning" claim slightly. Mitigated by the extreme novelty of the RNA domain — any improvement is clearly attributable to RNA-RLVR, not prior instruction tuning.

---

## Training Pipeline

### Algorithm: GRPO (Group Relative Policy Optimization)

Following DeepSeek-R1 / NP-Engine.

### Training Configuration

```yaml
training:
  algorithm: GRPO
  learning_rate: 1e-6
  batch_size: 32
  num_generations: 4          # rollouts per prompt
  max_new_tokens: 512         # enough for CoT + sequence
  kl_coeff: 0.01
  entropy_bonus: 0.01
  gradient_steps: 3500        # main run (~$56)
  warmup_steps: 50

reward:
  match_threshold: 0.8        # below this, reward = 0
  stability_bonus_weight: 0.1
  format_reward: 0.05         # small bonus for parseable SEQUENCE = ... output

difficulty_curriculum:
  phase_1: [0, 800]           # Easy only (20-35nt)
  phase_2: [800, 2000]        # Easy + Medium (20-60nt)
  phase_3: [2000, 3500]       # All tiers (20-100nt, excluding Expert)
```

### Reward Server Implementation

The reward function runs as a separate process. ViennaRNA is the only dependency for verification.

```python
# reward_server.py
import RNA
import re

def parse_sequence(model_output: str) -> str | None:
    """Extract RNA sequence from model output."""
    match = re.search(r'SEQUENCE\s*=\s*([AUGCaugc]+)', model_output)
    if match:
        return match.group(1).upper()
    # Fallback: find any long stretch of AUGC characters
    matches = re.findall(r'[AUGCaugc]{10,}', model_output)
    return matches[-1].upper() if matches else None

def compute_reward(prompt: str, completion: str) -> float:
    """Main reward function called by Tinker."""
    target_structure = extract_structure_from_prompt(prompt)
    seq = parse_sequence(completion)

    if seq is None or len(seq) != len(target_structure):
        return 0.0
    if not all(c in 'AUGC' for c in seq):
        return 0.0

    predicted_structure, mfe = RNA.fold(seq)

    matches = sum(1 for a, b in zip(predicted_structure, target_structure) if a == b)
    match_fraction = matches / len(target_structure)

    if match_fraction == 1.0:
        return 1.0 + min(0.1, -mfe / 50.0)
    elif match_fraction >= 0.8:
        return match_fraction * 0.9
    else:
        return 0.0
```

### Infrastructure: Tinker

See https://tinker-docs.thinkingmachines.ai/tinker/ for documentation.

The reward function runs locally (ViennaRNA is a pip-installable C library: `pip install ViennaRNA`). The flow:

1. Tinker generates rollouts from the policy model
2. Rollouts are sent to the reward server
3. Reward server: parse sequence → fold with ViennaRNA → compare structures → return reward
4. Tinker updates policy with GRPO

---

## Evaluation Protocol

### In-Domain Evaluation

**RNA-Eval** (400 instances) + **Eterna100** (100 instances from the community benchmark).

| Metric | Description |
|--------|-------------|
| Solve Rate | % of outputs where predicted structure == target structure exactly |
| Match Fraction (avg) | Mean per-position accuracy across all attempts |
| Near-Solve Rate | % of outputs with ≥95% match fraction |
| Format Compliance | % of outputs with a parseable SEQUENCE = ... line |

Report per difficulty tier and overall.

### Out-of-Distribution (within domain)

| Test | Description |
|------|-------------|
| Longer sequences | 150-200nt structures (never seen in training) |
| High nesting depth | Depth 5+ structures |
| Multiloop-heavy | Structures with 4+ branches from a single junction |

### Cross-Domain Reasoning Transfer (the key experiment)

Evaluate the RLVR-trained model on standard reasoning benchmarks. Compare against the base Qwen3-4B-Instruct model (no RNA-RLVR):

| Benchmark | Category | Why It Matters |
|-----------|----------|----------------|
| MATH-500 | Mathematical reasoning | Standard RLVR transfer benchmark |
| GSM8K | Grade school math | Baseline reasoning |
| ARC-Challenge | Science reasoning | Biology-adjacent; most likely transfer target |
| MMLU-Pro (subset) | Broad knowledge + reasoning | General capability check |
| BBH (Big Bench Hard) | Diverse reasoning | Compositional reasoning transfer |
| LiveCodeBench (subset) | Code generation | Structured output transfer |

**Statistical rigor**: Run each benchmark 3× with different random seeds for sampling. Report mean ± std. Use paired bootstrap tests for significance (p < 0.05).

### Ablations (budget permitting)

| Ablation | What It Tests | Est. Cost |
|----------|--------------|-----------|
| Binary reward only (no partial credit, no stability bonus) | Does the continuous signal matter? | ~$16 |
| No curriculum (all difficulties from start) | Does difficulty scheduling help? | ~$16 |

These are optional given budget constraints. Prioritize: main run > eval > binary reward ablation > no-curriculum ablation.

### Control Experiments (zero additional training cost)

| Control | Purpose |
|---------|---------|
| Base Qwen3-4B-Instruct (no RLVR) | Baseline for all benchmarks |
| Base model on RNA-Eval | How well does instruction tuning alone handle RNA design? |

---

## Repo Structure

```
rnamin-rlvr/
├── README.md
├── experiment.md                  # This document
├── configs/
│   ├── train_pilot.yaml           # Llama-3.2-1B pilot config
│   ├── train_main.yaml            # Qwen3-4B main training config
│   └── eval.yaml                  # Evaluation config
├── src/
│   ├── data/
│   │   ├── structure_gen.py       # Random dot-bracket structure generator
│   │   ├── difficulty.py          # Difficulty tier definitions
│   │   ├── format.py              # Structure → prompt formatting
│   │   └── eterna100.py           # Load Eterna100 benchmark structures
│   ├── reward/
│   │   ├── reward_fn.py           # Core reward function (ViennaRNA)
│   │   └── reward_server.py       # Reward computation server for Tinker
│   ├── training/
│   │   ├── grpo_train.py          # Tinker GRPO training integration
│   │   └── curriculum.py          # Difficulty curriculum scheduler
│   └── eval/
│       └── rna_eval.py            # In-domain ViennaRNA evaluation.
│                                  # Cross-domain runs share circuits/'s
│                                  # benchmarks.py + run_eval.py against the
│                                  # RNA checkpoint.
├── data/
│   ├── rna_eval_400.jsonl         # Fixed in-domain eval set
│   ├── eterna100.jsonl            # Eterna100 benchmark
│   └── ood_eval_50.jsonl          # Out-of-distribution eval set
├── scripts/
│   ├── generate_eval_data.py      # Generate and freeze eval datasets
│   ├── run_pilot.sh               # Pilot training on Llama-3.2-1B
│   ├── run_training.sh            # Main training launch script
│   ├── run_eval.sh                # Full evaluation pipeline
│   └── install_deps.sh            # Install ViennaRNA + dependencies
└── analysis/
    └── plot_run.py                # Per-run training trajectory plots
```

---

## Implementation Priority Order

### Phase 1: Core Infrastructure (Days 1-3)
1. `structure_gen.py` — random valid dot-bracket generation with difficulty control
2. `reward_fn.py` — ViennaRNA-based reward function
3. `format.py` — prompt templates
4. `generate_eval_data.py` — generate and freeze RNA-Eval (400) + OOD (50) eval sets
5. `eterna100.py` — parse Eterna100 benchmark into standard format
6. Unit tests: verify structure generator produces valid structures, reward function gives correct scores for known sequence-structure pairs

### Phase 2: Pilot Training (Days 3-5)
7. Integrate with Tinker (reward server + GRPO config)
8. Pilot run on Llama-3.2-1B, 500 steps (~$3.50) — verify training loop works, reward signal is informative, loss decreases
9. Smoke test on Qwen3-4B-Instruct, 500 steps (~$8.00) — verify model starts learning

### Phase 3: Main Training (Days 5-8)
10. Main training run: Qwen3-4B-Instruct, 3500 steps with curriculum (~$56)
11. Monitor: reward curve, format compliance, solve rate on easy structures at checkpoints

### Phase 4: Evaluation (Days 8-10)
12. In-domain: RNA-Eval + Eterna100
13. Cross-domain: MATH-500, GSM8K, ARC-Challenge, BBH, MMLU-Pro subset
14. Compare all metrics against base Qwen3-4B-Instruct
15. If budget remains and main result is positive: run binary-reward ablation

---

## Key Dependencies

```
# Core
ViennaRNA >= 2.6.0       # pip install ViennaRNA (includes Python bindings)
torch >= 2.1
transformers >= 4.40

# Tinker
tinker-sdk               # pip install tinker-sdk (or per Tinker docs)

# Evaluation
lm-eval >= 0.4.0         # lm-evaluation-harness for cross-domain benchmarks

# Utilities
numpy
pandas
matplotlib
jsonlines
pyyaml
```

### ViennaRNA Installation

```bash
# To be installed into a VIRTUAL ENVIRONMENT AND MANAGED WITH UV
pip install ViennaRNA

# Verify installation
python -c "import RNA; seq='GGGAAACCC'; struct, mfe = RNA.fold(seq); print(struct, mfe)"
# Expected output: (((...))) -X.XX
```

---

## Expected Outcomes and Success Criteria

### Optimistic Scenario
- RNA-RLVR training improves MATH-500 by 2-4+ points over base model
- Transfer observed on ARC-Challenge and BBH (science/compositional reasoning)
- In-domain solve rate >70% on Easy, >40% on Medium
- Eterna100: solves 20+ puzzles (competitive with classical solvers)

### Realistic Scenario
- Strong in-domain performance on Easy/Medium tiers
- Small but significant transfer (1-2 points) concentrated on structured reasoning tasks
- Clear evidence that the model learned RNA design skills it didn't have before RLVR
- Novel contribution: first biological task used for RLVR reasoning transfer

### Minimum Viable Result
- Model learns to output valid RNA sequences that fold correctly (>50% solve rate on Easy)
- Any statistically significant cross-domain transfer on any benchmark
- Clean demonstration of biology as RLVR training domain

### Negative Result (Still Publishable)
- If no cross-domain transfer: contributes to debate on domain-specificity of RLVR gains
- If in-domain learning is weak: reveals limitations of single-shot generation for RNA design vs. iterative mutation approaches
- Comparison with NP-Engine's results narrows down what task properties drive transfer

---

## Extension: Causal DAG Inference (if budget allows or for follow-up)

If results from RNA-RLVR are promising and budget/time permits, a second task would strengthen the paper significantly:

**Task**: Given tables of observational + interventional data, infer the causal DAG.
**Verification**: Simulate the proposed DAG, check consistency with all data tables.
**Scoring**: Structural Hamming distance to ground truth graph.
**Why it pairs well**: Exercises *abductive/causal reasoning* (fundamentally different from RNA's compositional design reasoning). If both tasks transfer to different benchmark subsets, that's a strong scientific finding about reasoning skill fungibility.

Estimated additional cost: ~$60-70 for training + eval (would need increased budget).

---

## Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| Model outputs invalid sequences (wrong alphabet, wrong length) | Format reward bonus; parseable fallback regex; SFT warmup if needed |
| ViennaRNA too slow for long sequences during training | Cap training at ≤100nt (ViennaRNA folds 100nt in <5ms) |
| Model learns trivial heuristics (all G-C pairs) | Diverse structures with varied loop sizes prevent this; stability bonus is small |
| No cross-domain transfer | Still publishable as negative result; the RNA in-domain story alone is interesting |
| Qwen3-4B too small to learn RNA design | Pilot phase catches this early; fallback to Qwen3-8B with reduced steps |
| Budget overrun | Conservative estimates above; cut ablation first ($16 saved) |

---

## Paper Positioning

Position at the intersection of:

1. **RLVR for reasoning**: DeepSeek-R1, NP-Engine, Open-Reasoner-Zero — we extend RLVR to biology
2. **ML for RNA design**: DRAG, RWKV-IF, Eastman et al. — we use RNA design as training signal, not application target
3. **RLVR generalization debate**: Does domain matter? We test with a maximally out-of-distribution domain

**Key claim**: "First work to use a biological inverse design task as RLVR training signal for general LLM reasoning. We show that RNA inverse folding, despite having zero overlap with math/code pretraining distributions, produces [positive/comparable/zero] reasoning transfer, demonstrating that [the structure of the task / domain diversity / only domain-specific skills] matters for RLVR generalization."
