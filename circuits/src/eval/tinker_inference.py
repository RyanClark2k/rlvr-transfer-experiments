"""Generic Tinker inference runner.

Takes a list of prompts, runs them through a Tinker SamplingClient
(either base model or a checkpoint), returns completions.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceResult:
    prompt: str
    completion: str
    tokens_generated: int
    stop_reason: str  # "stop" (natural) or "length" (hit max_tokens)


async def run_inference_async(
    prompts: list[str],
    model_name: str,
    checkpoint_path: str | None = None,
    max_tokens: int = 30000,
    temperature: float = 0.0,
    batch_size: int = 16,
    lora_rank: int = 16,
) -> list[InferenceResult]:
    """Run inference on a list of prompts via Tinker.

    Args:
        prompts: list of prompt strings.
        model_name: e.g. "Qwen/Qwen3-4B-Instruct-2507".
        checkpoint_path: Tinker checkpoint path for a trained model, or
            None to use the base model.
        max_tokens: max generation length per prompt.
        temperature: 0.0 for greedy (eval), 1.0 for sampling.
        batch_size: concurrent requests to Tinker.
    """
    import tinker
    from tinker_cookbook import model_info, renderers

    svc = tinker.ServiceClient()

    # Tinker requires a training client to get a sampling client.
    # For base model: create training client, immediately get sampler (zero LoRA).
    # For checkpoint: create training client, load state, then get sampler.
    tc = await svc.create_lora_training_client_async(
        base_model=model_name, rank=lora_rank,
    )
    if checkpoint_path is not None:
        load_fut = await tc.load_state_async(path=checkpoint_path)
        load_fut.result()
        print(f"[eval] loaded checkpoint: {checkpoint_path}")
    else:
        print(f"[eval] using base model (zero LoRA): {model_name}")
    sc = await tc.save_weights_and_get_sampling_client_async(name="eval")

    tokenizer = sc.get_tokenizer()
    renderer_name = model_info.get_recommended_renderer_name(model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)

    sampling_params = tinker.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
    )

    results: list[InferenceResult | None] = [None] * len(prompts)
    completed = 0

    async def _infer(idx: int, prompt: str) -> None:
        nonlocal completed
        convo = [{"role": "user", "content": prompt}]
        model_input = renderer.build_generation_prompt(convo)
        stop = renderer.get_stop_sequences()
        resp = await sc.sample_async(
            prompt=model_input,
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            ),
        )
        seq = resp.sequences[0]
        text = tokenizer.decode(seq.tokens, skip_special_tokens=True)
        results[idx] = InferenceResult(
            prompt=prompt, completion=text, tokens_generated=len(seq.tokens),
            stop_reason=seq.stop_reason,
        )
        completed += 1
        if completed % 10 == 0 or completed == len(prompts):
            print(f"  [{completed}/{len(prompts)}] inferred")

    # Use a semaphore to limit concurrency, but process results as they
    # complete rather than waiting for full batches.
    sem = asyncio.Semaphore(batch_size)

    async def _throttled(idx: int, prompt: str) -> None:
        async with sem:
            await _infer(idx, prompt)

    await asyncio.gather(*[_throttled(i, p) for i, p in enumerate(prompts)])

    return [r for r in results if r is not None]


def run_inference(
    prompts: list[str],
    model_name: str,
    checkpoint_path: str | None = None,
    max_tokens: int = 30000,
    temperature: float = 0.0,
    batch_size: int = 16,
) -> list[InferenceResult]:
    """Sync wrapper around run_inference_async."""
    return asyncio.run(run_inference_async(
        prompts, model_name, checkpoint_path, max_tokens, temperature, batch_size,
    ))
