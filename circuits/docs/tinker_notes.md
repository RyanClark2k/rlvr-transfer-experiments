# Tinker SDK — GRPO / RLVR Integration Notes

Cross-checked against installed `tinker==0.16.1` and `tinker-cookbook==0.2.2`
on 2026-04-04. Items marked ✓ are verified.

## 1. SDK core objects

```python
import tinker
from tinker import ServiceClient, SamplingParams, AdamParams

svc = tinker.ServiceClient(base_url=...)
tc  = svc.create_lora_training_client(
    base_model="Qwen/Qwen2.5-3B",   # or Qwen3-8B etc.
    rank=32,
)
# async variant: create_lora_training_client_async
```

`ServiceClient` is the root; `TrainingClient` owns the LoRA adapter being
trained. Key methods:

- `tc.forward_backward(data: list[Datum], loss_fn=...)` and `_async(...)`
- `tc.optim_step(adam_params)` / `optim_step_async(adam_params)`
- `tc.save_weights_for_sampler(name=...)`
- `tc.save_weights_and_get_sampling_client_async()`
- `tc.create_sampling_client(model_path)` → `SamplingClient`
- `tc.save_state(...)` for resumable checkpoints
- `tc.get_info()` for model metadata

Loss functions: `"importance_sampling"` (GRPO default), `"ppo"`, `"cispo"`,
`"dro"`, `"cross_entropy"`.

## 2. Rollout generation

```python
sc = tc.save_weights_and_get_sampling_client()     # FRESH sampler each update
resp = await sc.sample_async(
    prompt=model_input,                   # tinker.ModelInput
    num_samples=group_size,
    sampling_params=SamplingParams(max_tokens=256, temperature=1.0),
)
# resp[i] has: tokens (ids), logprobs, text, stop_reason
```

SamplingClient is separate from TrainingClient and **goes stale after any
weight write** — always create a new one after `save_weights_*`. Use
`asyncio.gather` for concurrency.

## 3. Policy updates — Datum format

```python
Datum(
    model_input   = right-shifted input_tokens,   # tinker.ModelInput
    loss_fn_inputs = {
        "target_tokens": TensorData(int64, T),    # left-shifted labels
        "logprobs":      TensorData(float, T),    # behavior logprobs
        "advantages":    TensorData(float, T),    # broadcast traj-level adv
        "mask":          TensorData(float, T),    # 1.0 on assistant tokens
    },
)
```

Advantage: `adv_G = rewards_G - rewards_G.mean()` (no std division by default).

```python
fb_fut  = await tc.forward_backward_async(data, loss_fn="importance_sampling")
opt_fut = await tc.optim_step_async(AdamParams(learning_rate=4e-5, ...))
fb = fb_fut.result(); opt = opt_fut.result()
```

Use `tinker_cookbook.rl.data_processing.compute_advantages` and
`assemble_training_data` — take `list[TrajectoryGroup]`, return `list[Datum]`.

## 4. KL penalty / reference model

Not automatic. Pattern: hold a second SamplingClient pointing at the base
model, then call:

```python
cookbook.rl.metrics.incorporate_kl_penalty(
    data_D, kl_reference_client, kl_penalty_coef, kl_discount_factor,
)
```

Adds a per-token KL term into the `advantages` field. Set `kl_penalty_coef=0`
to disable.

## 5. Model loading / checkpoints

- Load base: `create_lora_training_client(base_model=..., rank=...)`
- Save during training: `tc.save_state(name=...)` (resumable) or
  `tc.save_weights_for_sampler(name=...)` (inference-only)
- Resume: `svc.create_lora_training_client_from_state_async(state_path=...)`
- Download: CLI `tinker checkpoint download <tinker_path> -o ./adapter`
  or `tinker checkpoint push-hf`

## 6. Canonical GRPO training loop

```python
svc = tinker.ServiceClient()
tc  = await svc.create_lora_training_client_async(base_model=MODEL, rank=32)
sc  = await tc.save_weights_and_get_sampling_client_async()
ref_sc = svc.create_sampling_client(model_path=BASE_MODEL_PATH)  # KL ref

for step in range(num_steps):
    # 1. Rollouts
    traj_groups = await asyncio.gather(*[
        do_group_rollout(sc, env, group_size) for env in envs_batch
    ])
    # 2. Rewards computed inside env.step()
    # 3. Advantages + datums
    advs = compute_advantages(traj_groups)
    data_D, _ = assemble_training_data(traj_groups, advs)
    if kl_coef > 0:
        await incorporate_kl_penalty(data_D, ref_sc, kl_coef, kl_discount)
    # 4. Update (submit async, overlap)
    fb_fut  = await tc.forward_backward_async(data_D, loss_fn="importance_sampling")
    opt_fut = await tc.optim_step_async(AdamParams(learning_rate=4e-5, ...))
    await fb_fut; await opt_fut
    # 5. Refresh sampler
    sc = await tc.save_weights_and_get_sampling_client_async()
```

## 7. Environment / reward integration

Rewards are computed **synchronously inside the environment**:

- `ProblemEnv`: override `check_answer(sample_str) -> bool` and
  `check_format(sample_str) -> bool`. Reward formula:
  `format_coef*(check_format - 1) + check_answer`
- `MessageEnv.step()` returns `MessageStepResult(reward, episode_done,
  next_messages, metrics)` — can be `async`
- Environments must be pickleable and single-use — build fresh per rollout
  via `EnvGroupBuilder`

For BoolMin-RLVR, our env's `check_answer` wraps `compute_reward(tt, output,
ref)` from `src/reward/reward_fn.py`.

## 8. Gotchas

- **Sampler desync** is footgun #1. Always refresh after `save_weights_*`.
- **Sequential `.result()` chains** waste GPU. Submit `forward_backward_async`
  + `optim_step_async` back-to-back before awaiting.
- **Constant-reward groups** contribute zero gradient — filter with
  `remove_constant_reward_groups`.
- **Typical config**: group_size 4-16, batch 128 prompts × 16 rollouts,
  LR 1e-5 to 4e-5 for RL.
- **LoRA rank 32** default. Qwen2.5-3B: set `max_tokens` 256-512 to bound cost.
- **`AsyncConfig(max_steps_off_policy=K)`** lets sampling lag training by K
  steps — useful if reward scoring is slow.
- Llama needs `HF_TOKEN`; Qwen does not.
- `advantages` tensor is broadcast token-wise over all assistant tokens
  (handled by `trajectory_to_data`).

## 9. Key cookbook files to mirror

- `tinker_cookbook/rl/train.py` — full loop (~2000 lines, reference)
- `tinker_cookbook/rl/data_processing.py` — Datum assembly
- `tinker_cookbook/rl/problem_env.py` — custom reward pattern
- `tinker_cookbook/rl/metrics.py` — KL penalty helper
- `tinker_cookbook/recipes/math_rl/train.py` — minimal runnable GRPO example
- `skills/tinker-core/SKILL.md`, `skills/tinker-rl/SKILL.md` — cheat-sheets

## 10. Verified API corrections (post-install, 2026-04-04)

- **Model availability**: Tinker does NOT support Qwen2.5-*. Only Qwen3-*.
  Pilot switched from `Qwen2.5-3B-Base` → `Qwen/Qwen3-4B-Base` (`role_colon`
  renderer). For cheap smoke tests: `Qwen3-0.6B`, `Qwen3-1.7B`.
- **Rollout API** ✓: `do_group_rollout(env_group_builder, policy, strategy=None)`
  where `policy` is a `TinkerTokenCompleter(sampling_client, max_tokens,
  temperature)` — NOT the sampling client directly.
- **Renderer construction** ✓:
  `renderers.get_renderer(name, tokenizer=tc.get_tokenizer())`. Get the name
  via `model_info.get_recommended_renderer_name(model_name)`.
- **`incorporate_kl_penalty` is synchronous** ✓ (no `await`). Signature:
  `(data_D, base_sampling_client, kl_penalty_coef, kl_discount_factor) -> dict`.
- **StepResult** ✓: located in `tinker_cookbook.rl.types`, not `problem_env`.
  Fields: `reward, episode_done, next_observation, next_stop_condition,
  metrics, logs`.
- **ProblemEnv.step()** returns a binary reward. To emit our continuous
  quality score, we override `step()`, delegate to `super().step()` (which
  does the logging + populates `self._last_breakdown` via our
  `check_format`/`check_answer`), then return a new `StepResult` with
  `reward=self._last_breakdown.total`.
- **TrajectoryGroup.get_total_rewards()** ✓ — use this for logging rollout
  rewards.
- **Checkpointing** ✓: `tc.save_state_async(name=...)` for resumable state;
  `tc.save_weights_and_get_sampling_client_async(name=...)` for fresh sampler.
