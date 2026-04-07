"""Evaluation runner: in-domain + cross-domain benchmarks via Tinker.

Usage:
    # Evaluate base model (no checkpoint):
    python -m src.eval.run_eval --model Qwen/Qwen3-4B-Instruct-2507

    # Evaluate a trained checkpoint:
    python -m src.eval.run_eval --model Qwen/Qwen3-4B-Instruct-2507 \\
        --checkpoint tinker://ad6cf904-.../weights/final

    # Run only specific benchmarks:
    python -m src.eval.run_eval --model Qwen/Qwen3-4B-Instruct-2507 \\
        --benchmarks boolmin,gsm8k

    # Compare two runs side by side:
    python -m src.eval.run_eval --compare results/base.json results/trained.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import asdict

from src.eval.benchmarks import BENCHMARKS, BenchmarkItem, evaluate_benchmark
from src.eval.boolmin_eval import load_eval_set, score_completion, aggregate_results


AVAILABLE = ["boolmin"] + list(BENCHMARKS.keys())
# Recommended for blog post: math500, gpqa_diamond (high headroom, matches NP-Engine)
# GSM8K and ARC are near-ceiling for Qwen3-4B; keep for completeness but not primary.


async def run_all(
    model_name: str,
    checkpoint_path: str | None,
    benchmark_names: list[str],
    output_dir: str,
    max_tokens: int = 30000,
    batch_size: int = 16,
    lora_rank: int = 16,
    boolmin_eval_path: str = "data/boolmin_eval_500.jsonl",
) -> dict:
    from src.eval.tinker_inference import run_inference_async

    os.makedirs(output_dir, exist_ok=True)
    label = "trained" if checkpoint_path else "base"
    all_results: dict = {"model": model_name, "checkpoint": checkpoint_path, "benchmarks": {}}

    for bench_name in benchmark_names:
        print(f"\n{'=' * 60}")
        print(f"Running {bench_name} ({label})")
        print(f"{'=' * 60}")
        t0 = time.time()

        if bench_name == "boolmin":
            # In-domain eval.
            eval_set = load_eval_set(boolmin_eval_path)
            prompts = []
            from src.data.format import format_prompt
            from src.data.truth_table_gen import TruthTable
            for inst in eval_set:
                tt = TruthTable.from_dict(inst["truth_table"])
                prompts.append(format_prompt(tt))

            results = await run_inference_async(
                prompts=prompts, model_name=model_name,
                checkpoint_path=checkpoint_path,
                max_tokens=max_tokens, temperature=0.0,
                batch_size=batch_size, lora_rank=lora_rank,
            )

            scored = [
                score_completion(inst, r.completion)
                for inst, r in zip(eval_set, results)
            ]
            summary = aggregate_results(scored)

            # Save detailed results.
            detail_path = os.path.join(output_dir, f"{bench_name}_{label}_detail.jsonl")
            with open(detail_path, "w") as f:
                for s, r in zip(scored, results):
                    f.write(json.dumps({
                        "id": s.instance_id, "tier": s.tier,
                        "parseable": s.parseable, "correct": s.correct,
                        "quality_ratio": s.quality_ratio,
                        "model_gates": s.model_gates, "ref_gates": s.ref_gates,
                        "reward": s.reward,
                        "tokens_generated": r.tokens_generated,
                        "stop_reason": r.stop_reason,
                    }) + "\n")

            all_results["benchmarks"]["boolmin"] = summary
            dt = time.time() - t0
            tokens = sum(r.tokens_generated for r in results)
            n_truncated = sum(1 for r in results if r.stop_reason == "length")
            print(f"\nBoolMin results ({dt:.0f}s, {tokens:,} tokens, "
                  f"truncated={n_truncated}/{len(results)}):")
            for tier, m in sorted(summary.items()):
                print(f"  {tier:10s}: n={m['n']:3d} correct={m['correct_rate']:.1%} "
                      f"parseable={m['parseable_rate']:.1%} quality={m['avg_quality_ratio']:.2f}")

        elif bench_name == "ifeval":
            # IFEval has its own constraint-based scoring via the ifeval library.
            import ifeval as ifeval_lib
            bench = BENCHMARKS[bench_name]
            items = bench.load()
            prompts = [item.prompt for item in items]

            results = await run_inference_async(
                prompts=prompts, model_name=model_name,
                checkpoint_path=checkpoint_path,
                max_tokens=max_tokens, temperature=0.0,
                batch_size=batch_size, lora_rank=lora_rank,
            )

            # Build the responses dict: prompt -> completion.
            responses = {item.prompt: r.completion for item, r in zip(items, results)}

            # Load InputExamples from the library and run evaluation.
            input_examples = ifeval_lib.get_default_dataset()
            evaluator = ifeval_lib.Evaluator(ifeval_lib.instruction_registry)
            report, output_examples = evaluator.evaluate(input_examples, responses)

            # Save detailed results.
            detail_path = os.path.join(output_dir, f"{bench_name}_{label}_detail.jsonl")
            with open(detail_path, "w") as f:
                for item, r in zip(items, results):
                    f.write(json.dumps({
                        "id": item.id,
                        "tokens_generated": r.tokens_generated,
                        "stop_reason": r.stop_reason,
                    }) + "\n")

            n_truncated = sum(1 for r in results if r.stop_reason == "length")
            all_results["benchmarks"]["ifeval"] = {
                "n": len(items),
                "n_truncated": n_truncated,
                **report,
            }

            dt = time.time() - t0
            tokens = sum(r.tokens_generated for r in results)
            tok_mean = tokens / len(results) if results else 0
            tok_max = max(r.tokens_generated for r in results) if results else 0

            # Print the key metrics from the report.
            print(f"\nIFEval results ({dt:.0f}s, {tokens:,} tokens, "
                  f"avg={tok_mean:.0f}/max={tok_max} tok/item, "
                  f"truncated={n_truncated}/{len(results)}):")
            for k, v in sorted(report.items()):
                if isinstance(v, float):
                    print(f"  {k}: {v:.1%}")
                else:
                    print(f"  {k}: {v}")

        else:
            # Standard cross-domain benchmark (extract answer + score).
            bench = BENCHMARKS[bench_name]
            items = bench.load()
            prompts = [item.prompt for item in items]

            results = await run_inference_async(
                prompts=prompts, model_name=model_name,
                checkpoint_path=checkpoint_path,
                max_tokens=max_tokens, temperature=0.0,
                batch_size=batch_size, lora_rank=lora_rank,
            )

            completions = [r.completion for r in results]
            scored = evaluate_benchmark(bench_name, completions, items)

            n_correct = sum(1 for s in scored if s.correct)
            accuracy = n_correct / len(scored) if scored else 0.0

            # Save detailed results.
            detail_path = os.path.join(output_dir, f"{bench_name}_{label}_detail.jsonl")
            with open(detail_path, "w") as f:
                for s, r in zip(scored, results):
                    f.write(json.dumps({
                        "id": s.id, "correct": s.correct,
                        "extracted": s.extracted_answer, "gold": s.gold_answer,
                        "tokens_generated": r.tokens_generated,
                        "stop_reason": r.stop_reason,
                        **s.metadata,
                    }) + "\n")

            n_truncated = sum(1 for r in results if r.stop_reason == "length")
            all_results["benchmarks"][bench_name] = {
                "n": len(scored),
                "accuracy": accuracy,
                "n_correct": n_correct,
                "n_truncated": n_truncated,
            }

            dt = time.time() - t0
            tokens = sum(r.tokens_generated for r in results)
            tok_mean = tokens / len(results) if results else 0
            tok_max = max(r.tokens_generated for r in results) if results else 0
            print(f"\n{bench_name}: {accuracy:.1%} ({n_correct}/{len(scored)}) "
                  f"[{dt:.0f}s, {tokens:,} tokens, "
                  f"avg={tok_mean:.0f}/max={tok_max} tok/item, "
                  f"truncated={n_truncated}/{len(results)}]")

    # Save summary.
    summary_path = os.path.join(output_dir, f"summary_{label}.json")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {summary_path}")

    return all_results


def compare(path_a: str, path_b: str) -> None:
    """Print side-by-side comparison of two eval runs."""
    with open(path_a) as f:
        a = json.load(f)
    with open(path_b) as f:
        b = json.load(f)

    label_a = "base" if a.get("checkpoint") is None else "trained"
    label_b = "base" if b.get("checkpoint") is None else "trained"

    print(f"\n{'Benchmark':<15s} {'Metric':<15s} {label_a:>10s} {label_b:>10s} {'Δ':>10s}")
    print("-" * 60)

    all_benchmarks = set(a.get("benchmarks", {}).keys()) | set(b.get("benchmarks", {}).keys())
    for bench in sorted(all_benchmarks):
        ra = a.get("benchmarks", {}).get(bench, {})
        rb = b.get("benchmarks", {}).get(bench, {})

        if bench == "boolmin":
            # Compare overall correct_rate.
            oa = ra.get("overall", {})
            ob = rb.get("overall", {})
            va = oa.get("correct_rate", 0)
            vb = ob.get("correct_rate", 0)
            delta = vb - va
            print(f"{bench:<15s} {'correct_rate':<15s} {va:>9.1%} {vb:>9.1%} {delta:>+9.1%}")
            va = oa.get("avg_quality_ratio", 0)
            vb = ob.get("avg_quality_ratio", 0)
            delta = vb - va
            print(f"{'':<15s} {'quality':<15s} {va:>10.2f} {vb:>10.2f} {delta:>+10.2f}")
        else:
            va = ra.get("accuracy", 0)
            vb = rb.get("accuracy", 0)
            delta = vb - va
            print(f"{bench:<15s} {'accuracy':<15s} {va:>9.1%} {vb:>9.1%} {delta:>+9.1%}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command")

    # Run evaluations.
    run_p = sub.add_parser("run")
    run_p.add_argument("--model", required=True)
    run_p.add_argument("--checkpoint", default=None,
                       help="Tinker checkpoint path, or omit for base model")
    run_p.add_argument("--benchmarks", default=",".join(AVAILABLE),
                       help=f"Comma-separated list from: {AVAILABLE}")
    run_p.add_argument("--output-dir", default="results/eval")
    run_p.add_argument("--max-tokens", type=int, default=30000)
    run_p.add_argument("--batch-size", type=int, default=16)
    run_p.add_argument("--lora-rank", type=int, default=16)
    run_p.add_argument("--boolmin-eval-path", default="data/boolmin_eval_500.jsonl")

    # Compare two runs.
    cmp_p = sub.add_parser("compare")
    cmp_p.add_argument("run_a", help="Path to summary JSON (e.g. results/eval/summary_base.json)")
    cmp_p.add_argument("run_b", help="Path to summary JSON (e.g. results/eval/summary_trained.json)")

    args = p.parse_args()

    if args.command == "compare":
        compare(args.run_a, args.run_b)
    elif args.command == "run":
        bench_names = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        asyncio.run(run_all(
            model_name=args.model,
            checkpoint_path=args.checkpoint,
            benchmark_names=bench_names,
            output_dir=args.output_dir,
            max_tokens=args.max_tokens,
            batch_size=args.batch_size,
            lora_rank=args.lora_rank,
            boolmin_eval_path=args.boolmin_eval_path,
        ))
    else:
        p.print_help()


if __name__ == "__main__":
    main()
