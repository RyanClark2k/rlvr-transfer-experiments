# RLVR Cross-Domain Transfer Evaluation Results

Base model: Qwen/Qwen3-4B-Instruct-2507 (zero LoRA)

## Summary Table

| Benchmark | Base | BoolMin 250-step | RNA 150-step |
|---|---|---|---|
| MATH-500 | 91.0% (455/500) | 90.4% (452/500) **-0.6** | 91.2% (456/500) **+0.2** |
| GPQA Diamond | 48.0% (95/198) | 51.5% (102/198) **+3.5** | 43.9% (87/198) **-4.1** |
| IFEval (strict) | 84.5% (457/541) | 84.1% (455/541) **-0.4** | 83.0% (449/541) **-1.5** |
| IFEval (loose) | 87.8% (475/541) | 87.2% (472/541) **-0.6** | 87.1% (471/541) **-0.7** |

## BoolMin In-Domain Training Trajectory

250 total steps (50-step initial trial + 200-step continuation).
Easy tier only. Cost: $3.39 + $11.76 = $15.15.

| Metric | Step 0 | Step 50 | Step 250 |
|---|---|---|---|
| Correct rate | 50% | 80% | 91% |
| Parseable rate | 61% | 89% | 99% |
| Quality ratio | 0.91 | 0.87 | 0.88 |
| Response length | 4,151 | 5,828 | 5,180 |

## RNA In-Domain Training Trajectory

150 total steps (50-step echo-back format + 100-step continuation).
Easy tier only. Cost: $3.81 + $6.92 = $10.73.

| Metric | Step 0 | Step 50 | Step 150 |
|---|---|---|---|
| Perfect fold rate | 17% | 37% | 35% |
| Match fraction | 0.73 | 0.82 | 0.90 |
| Parseable rate | 95% | 97% | 100% |
| Seq valid (exact length) | 44% | 58% | 48% |
| Response length | 4,323 | 4,650 | 5,404 |

## Cross-Domain Detail: BoolMin 50-step vs 250-step

| Benchmark | Base | 50-step | Δ | 250-step | Δ |
|---|---|---|---|---|---|
| MATH-500 | 91.0% | 91.0% | +0.0 | 90.4% | -0.6 |
| GPQA Diamond | 48.0% | 49.5% | +1.5 | 51.5% | **+3.5** |
| IFEval (strict) | 84.5% | 85.4% | +0.9 | 84.1% | -0.4 |
| IFEval (loose) | 87.8% | 88.7% | +0.9 | 87.2% | -0.6 |

GPQA improvement grew from +1.5 to +3.5 with more training — consistent with
real transfer rather than noise. IFEval gains at 50 steps did not hold at 250.

## Key Findings

1. **BoolMin → GPQA transfer is the standout result.** +3.5 points on
   graduate-level science reasoning after 250 steps of Boolean circuit
   minimization training. Comparable to NP-Engine's +4.1 on the same
   benchmark using 10 NP-hard tasks.

2. **RNA training does not transfer positively.** Despite strong in-domain
   learning (held-out eval: perfect fold 30%→52%, match 0.73→0.93), RNA-RLVR
   degraded GPQA by -4.1 and IFEval by -1.5. The task domain matters for
   cross-domain transfer.

3. **Alignment tax.** Both tasks show slight IFEval degradation at longer
   training (BoolMin -0.4, RNA -1.5). RNA's is worse, possibly because the
   echo-back format (space-separated single characters) is far from natural
   instruction-following.

4. **MATH-500 is unaffected.** Neither task moved math performance meaningfully.
   Math reasoning appears orthogonal to both BoolMin and RNA at this scale.

## BoolMin In-Domain Eval (500 items, all tiers)

| Tier | n | Base Correct | Trained Correct | Δ | Base Parseable | Trained Parseable |
|---|---|---|---|---|---|---|
| Easy | 125 | 67.2% | 94.4% | **+27.2** | 69.6% | 99.2% |
| Medium | 125 | 12.0% | 33.6% | **+21.6** | 34.4% | 78.4% |
| Hard | 125 | 0.0% | 1.6% | +1.6 | 8.0% | 32.0% |
| Expert | 125 | 8.8% | 22.4% | **+13.6** | 51.2% | 64.8% |
| **Overall** | **500** | **22.0%** | **38.0%** | **+16.0** | **40.8%** | **68.6%** |

Quality ratio (correct outputs only): base 0.90, trained 0.91.
Truncated: base 157/500, trained 161/500.
Cost: base ~$7.7 (6.2M tokens, 11131s), trained ~$7.7 (6.2M tokens, 12587s).

Training on easy-tier-only generalizes to harder tiers: medium +21.6, expert +13.6.
Hard tier remains near-zero — these problems likely exceed 4B model capacity.

Note: expert scores higher than hard despite the name. The tiers measure different
axes: hard scales input count (7–8 inputs, 128–256 truth table rows, mean 145 AST
node solutions), while expert keeps inputs moderate (5–6) but adds multiple outputs.
Each expert output is a medium-complexity function, so the per-output difficulty is
lower. The input dimensionality explosion in hard is the real difficulty wall.

## RNA In-Domain Eval (held-out 100 items, Easy tier)

| Metric | Base | 150-step trained | Δ |
|---|---|---|---|
| Perfect fold rate | 30% (30/100) | 52% (52/100) | **+22 pts** |
| Match fraction | 0.729 | 0.927 | **+0.198** |
| Parseable | 92% | 98% | +6 pts |
| Seq valid (exact length) | 56% | 57% | +1 pt |
| Avg reward | 0.608 | 0.845 | +0.237 |

The model learned RNA design: perfect fold rate nearly doubled on held-out data.
Match fraction 0.73→0.93 means the model gets ~93% of positions right even on
imperfect folds. However, exact-length output (seq_valid) barely improved —
the improvement came from better fold quality via the pad/trim scoring mechanism,
not from better length matching.

## Checkpoints

### BoolMin
- 250-step final: `tinker://30addcf9-9c79-5a93-8b4a-572575d2c352:train:0/weights/final`
- 250-step intermediates: step_050, step_100, step_150 (same session ID)

### RNA
- 150-step final: `tinker://b29945f9-e2fb-5bd7-9f64-0e48e6e4bc58:train:0/weights/final`
- 50-step echo-back: `tinker://ddd3cc05-89a4-520f-a068-57db10b3a159:train:0/weights/final`

## Cost Summary

| Run | Steps | Cost |
|---|---|---|
| BoolMin smoke (10 steps) | 10 | $0.33 |
| BoolMin 50-step trial | 50 | $3.39 |
| BoolMin 200-step continuation | 200 | $11.76 |
| BoolMin eval (base + 50-step + 250-step) | — | ~$8 |
| RNA smoke (old format) | 10 | $0.20 |
| RNA 50-step pad/trim format | 50 | $3.94 |
| RNA 50-step echo-back format | 50 | $3.81 |
| RNA 100-step continuation | 100 | $6.92 |
| RNA eval (150-step) | — | ~$3 |
| Medium probe | 5 | $0.35 |
| **Total** | | **~$41.70** |
