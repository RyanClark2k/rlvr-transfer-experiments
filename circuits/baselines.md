Using base model (zero LoRA): Qwen/Qwen3-4B-Instruct-2507

math500: 91.0% (455/500) [3458s, 817,235 tokens, avg=1634/max=30000 tok/item, truncated=4/500]
gpqa_diamond: 48.0% (95/198) [1323s, 855,245 tokens, avg=4319/max=25000 tok/item, truncated=5/198]

Running math500 (trained) Qwen/Qwen3-4B-Instruct-2507 with 50 iterations of BoolMin training

math500: 91.0% (455/500) [1268s, 755,904 tokens, avg=1512/max=25000 tok/item, truncated=2/500]
gpqa_diamond: 49.5% (98/198) [1919s, 936,055 tokens, avg=4728/max=25000 tok/item, truncated=10/198]

Qwen/Qwen3-4B-Instruct-2507 with 250 iterations of BoolMin training

math500: 90.4% (452/500) [2622s, 837,451 tokens, avg=1675/max=25000 tok/item, truncated=5/500]

⏺ IFEval — Base vs 50-step BoolMin-trained:

  ┌───────────────────────────────┬─────────────────┬─────────────────┬──────┐
  │            Metric             │      Base       │     Trained     │  Δ   │
  ├───────────────────────────────┼─────────────────┼─────────────────┼──────┤
  │ Prompt accuracy (strict)      │ 84.5% (457/541) │ 85.4% (462/541) │ +0.9 │
  ├───────────────────────────────┼─────────────────┼─────────────────┼──────┤
  │ Prompt accuracy (loose)       │ 87.8% (475/541) │ 88.7% (480/541) │ +0.9 │
  ├───────────────────────────────┼─────────────────┼─────────────────┼──────┤
  │ Instruction accuracy (strict) │ 89.3% (745/834) │ 89.9% (750/834) │ +0.6 │
  ├───────────────────────────────┼─────────────────┼─────────────────┼──────┤
  │ Instruction accuracy (loose)  │ 91.6% (764/834) │ 92.2% (769/834) │ +0.6 │
  └───────────────────────────────┴─────────────────┴─────────────────┴──────┘


## RNA

Tinker 50 iteration checkpoint:

tinker://815f496b-c77c-579d-989d-9607de868632:train:0/weights/final
