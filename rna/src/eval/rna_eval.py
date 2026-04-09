"""In-domain RNA evaluation via Tinker inference.

Runs the frozen eval set through a Tinker model, folds with ViennaRNA, scores.

Usage:
    python -m src.eval.rna_eval --model Qwen/Qwen3-4B-Instruct-2507
    python -m src.eval.rna_eval --model Qwen/Qwen3-4B-Instruct-2507 \
        --checkpoint tinker://...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from src.data.format import format_prompt
from src.data.structure_gen import RNAStructure
from src.reward.reward_fn import RewardConfig, compute_reward


async def run_eval(
    model_name: str,
    checkpoint_path: str | None,
    eval_path: str,
    output_dir: str,
    max_tokens: int = 25000,
    batch_size: int = 16,
    lora_rank: int = 16,
) -> dict:
    import tinker
    from tinker_cookbook import model_info, renderers

    os.makedirs(output_dir, exist_ok=True)
    label = "trained" if checkpoint_path else "base"

    # Load eval set.
    with open(eval_path) as f:
        instances = [json.loads(line) for line in f]
    print(f"[eval] loaded {len(instances)} instances from {eval_path}")

    # Build prompts.
    structures = [RNAStructure.from_dict(inst["structure"]) for inst in instances]
    prompts = [format_prompt(s) for s in structures]

    # Create Tinker client.
    svc = tinker.ServiceClient()
    if checkpoint_path:
        tc = await svc.create_training_client_from_state_with_optimizer_async(
            path=checkpoint_path,
        )
        print(f"[eval] loaded checkpoint: {checkpoint_path}")
    else:
        tc = await svc.create_lora_training_client_async(
            base_model=model_name, rank=lora_rank,
        )
        print(f"[eval] using base model: {model_name}")

    sc = await tc.save_weights_and_get_sampling_client_async(name="eval")
    tokenizer = sc.get_tokenizer()
    renderer_name = model_info.get_recommended_renderer_name(model_name)
    renderer = renderers.get_renderer(renderer_name, tokenizer=tokenizer)

    # Run inference with semaphore-based concurrency.
    completions: list[str | None] = [None] * len(prompts)
    tokens_generated: list[int] = [0] * len(prompts)
    stop_reasons: list[str] = [""] * len(prompts)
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
                temperature=0.0,
                stop=stop,
            ),
        )
        seq = resp.sequences[0]
        completions[idx] = tokenizer.decode(seq.tokens, skip_special_tokens=True)
        tokens_generated[idx] = len(seq.tokens)
        stop_reasons[idx] = seq.stop_reason
        completed += 1
        if completed % 10 == 0 or completed == len(prompts):
            print(f"  [{completed}/{len(prompts)}] inferred")

    sem = asyncio.Semaphore(batch_size)

    async def _throttled(idx: int, prompt: str) -> None:
        async with sem:
            await _infer(idx, prompt)

    t0 = time.time()
    await asyncio.gather(*[_throttled(i, p) for i, p in enumerate(prompts)])
    dt = time.time() - t0

    # Score each completion.
    config = RewardConfig()
    detail = []
    for inst, structure, comp, tok, stop in zip(
        instances, structures, completions, tokens_generated, stop_reasons
    ):
        if comp is None:
            continue
        breakdown = compute_reward(structure.dot_bracket, comp, config)
        detail.append({
            "id": inst["id"],
            "tier": inst["tier"],
            "length": structure.length,
            "parseable": breakdown.parseable,
            "seq_valid": breakdown.seq_valid,
            "match_fraction": breakdown.match_fraction,
            "perfect": breakdown.perfect,
            "reward": breakdown.total,
            "tokens_generated": tok,
            "stop_reason": stop,
        })

    # Aggregate.
    n = len(detail)
    n_parseable = sum(1 for d in detail if d["parseable"])
    n_valid = sum(1 for d in detail if d["seq_valid"])
    n_perfect = sum(1 for d in detail if d["perfect"])
    avg_match = sum(d["match_fraction"] for d in detail) / n if n else 0
    avg_reward = sum(d["reward"] for d in detail) / n if n else 0
    n_truncated = sum(1 for d in detail if d["stop_reason"] == "length")
    total_tokens = sum(d["tokens_generated"] for d in detail)

    summary = {
        "model": model_name,
        "checkpoint": checkpoint_path,
        "n": n,
        "parseable_rate": n_parseable / n,
        "seq_valid_rate": n_valid / n,
        "perfect_rate": n_perfect / n,
        "match_fraction_mean": avg_match,
        "reward_mean": avg_reward,
        "n_truncated": n_truncated,
        "total_tokens": total_tokens,
        "dt_sec": dt,
    }

    # Save.
    detail_path = os.path.join(output_dir, f"rna_eval_{label}_detail.jsonl")
    with open(detail_path, "w") as f:
        for d in detail:
            f.write(json.dumps(d) + "\n")

    summary_path = os.path.join(output_dir, f"rna_eval_{label}_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nRNA in-domain results ({dt:.0f}s, {total_tokens:,} tokens, "
          f"truncated={n_truncated}/{n}):")
    print(f"  parseable:      {n_parseable}/{n} ({n_parseable/n:.1%})")
    print(f"  seq_valid:      {n_valid}/{n} ({n_valid/n:.1%})")
    print(f"  perfect fold:   {n_perfect}/{n} ({n_perfect/n:.1%})")
    print(f"  match fraction: {avg_match:.3f}")
    print(f"  avg reward:     {avg_reward:.3f}")

    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--eval-path", default="data/rna_eval_100.jsonl")
    p.add_argument("--output-dir", default="results/eval_indomain")
    p.add_argument("--max-tokens", type=int, default=25000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lora-rank", type=int, default=16)
    args = p.parse_args()

    asyncio.run(run_eval(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        eval_path=args.eval_path,
        output_dir=args.output_dir,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        lora_rank=args.lora_rank,
    ))


if __name__ == "__main__":
    main()
