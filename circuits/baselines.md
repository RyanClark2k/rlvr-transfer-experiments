# BoolMin-RLVR Evaluation Results

## Base Model: Qwen/Qwen3-4B-Instruct-2507 (zero LoRA)

| Benchmark | Score | Details |
|---|---|---|
| MATH-500 | 91.0% (455/500) | truncated=4/500, avg=1634 tok |
| GPQA Diamond | 48.0% (95/198) | truncated=5/198, avg=4319 tok |
| IFEval (strict) | 84.5% (457/541) | truncated=10/541 |
| IFEval (loose) | 87.8% (475/541) | |

## 50-Step BoolMin-Trained

| Benchmark | Base | 50-step | Δ |
|---|---|---|---|
| MATH-500 | 91.0% | 91.0% | +0.0 |
| GPQA Diamond | 48.0% | 49.5% | +1.5 |
| IFEval (strict) | 84.5% | 85.4% | +0.9 |
| IFEval (loose) | 87.8% | 88.7% | +0.9 |

## 250-Step BoolMin-Trained (50 + 200 resumed)

| Benchmark | Base | 250-step | Δ |
|---|---|---|---|
| MATH-500 | 91.0% (455/500) | 90.4% (452/500) | -0.6 |
| GPQA Diamond | 48.0% (95/198) | 51.5% (102/198) | **+3.5** |
| IFEval (strict) | 84.5% (457/541) | 84.1% (455/541) | -0.4 |
| IFEval (loose) | 87.8% (475/541) | 87.2% (472/541) | -0.6 |

### 250-Step IFEval Detail

| Metric | Base | 250-step | Δ |
|---|---|---|---|
| Prompt accuracy (strict) | 84.5% (457/541) | 84.1% (455/541) | -0.4 |
| Prompt accuracy (loose) | 87.8% (475/541) | 87.2% (472/541) | -0.6 |
| Instruction accuracy (strict) | 89.3% (745/834) | 89.1% (743/834) | -0.2 |
| Instruction accuracy (loose) | 91.6% (764/834) | 91.1% (760/834) | -0.5 |

### Notes

- MATH-500 and IFEval showed slight regression at 250 steps vs base (and vs 50-step).
  Possible alignment tax from extended RL training on a narrow domain.
- GPQA Diamond is the standout: +3.5 points (95→102 correct). Largest delta,
  consistent with NP-Engine's finding (+4.1 on GPQA). Graduate-level science
  reasoning appears to benefit from Boolean minimization RLVR.
- The 50-step checkpoint showed small positive deltas on IFEval (+0.9) that
  disappeared by 250 steps. The IFEval signal may have been noise, or the
  extended training degraded instruction-following while improving reasoning.

### Raw eval run details

250-step eval:
- math500: 90.4% (452/500) [2622s, 837,451 tokens, avg=1675/max=25000, truncated=5/500]
- gpqa_diamond: 51.5% (102/198) [truncated=9/198]
- ifeval: [1798s, 433,638 tokens, avg=802/max=25000, truncated=9/541]

## RNA

Tinker 50-step echo-back format checkpoint:
tinker://ddd3cc05-89a4-520f-a068-57db10b3a159:train:0/weights/final

150 Step

math500: 91.2% (456/500) [2144s, 879,335 tokens, avg=1759/max=25000 tok/item, truncated=7/500]

