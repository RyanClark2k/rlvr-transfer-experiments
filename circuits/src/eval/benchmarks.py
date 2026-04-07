"""Cross-domain benchmark loading, formatting, and scoring.

Supports: MATH-500, GPQA Diamond, GSM8K, ARC-Challenge.
Each benchmark has: load() -> list[dict], format_prompt(item) -> str,
extract_answer(completion) -> str, score(extracted, gold) -> bool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


@dataclass
class BenchmarkItem:
    id: str
    prompt: str
    gold_answer: str
    metadata: dict


@dataclass
class ScoredItem:
    id: str
    prompt: str
    completion: str
    extracted_answer: str | None
    gold_answer: str
    correct: bool
    metadata: dict


# ---- GSM8K ------------------------------------------------------------------

def load_gsm8k() -> list[BenchmarkItem]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for i, row in enumerate(ds):
        # Gold answer is after ####
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append(BenchmarkItem(
            id=f"gsm8k_{i}",
            prompt=row["question"] + "\n\nSolve this step by step. Put your final answer after ####.",
            gold_answer=gold,
            metadata={"benchmark": "gsm8k"},
        ))
    return items


def extract_gsm8k(completion: str) -> str | None:
    # Look for #### first
    m = re.search(r"####\s*([\d,.\-]+)", completion)
    if m:
        return m.group(1).replace(",", "").strip()
    # Fallback: last number in the response
    nums = re.findall(r"-?\d[\d,]*\.?\d*", completion)
    return nums[-1].replace(",", "") if nums else None


def score_gsm8k(extracted: str | None, gold: str) -> bool:
    if extracted is None:
        return False
    try:
        return float(extracted) == float(gold)
    except ValueError:
        return extracted.strip() == gold.strip()


# ---- MATH-500 ---------------------------------------------------------------

def load_math500() -> list[BenchmarkItem]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = []
    for i, row in enumerate(ds):
        items.append(BenchmarkItem(
            id=f"math500_{i}",
            prompt=row["problem"] + "\n\nPut your final answer in \\boxed{}.",
            gold_answer=row["answer"],
            metadata={"benchmark": "math500", "subject": row.get("subject", "")},
        ))
    return items


def extract_math500(completion: str) -> str | None:
    # Find last \boxed{...} — handle nested braces.
    matches = list(re.finditer(r"\\boxed\{", completion))
    if matches:
        last = matches[-1]
        start = last.end()
        depth = 1
        i = start
        while i < len(completion) and depth > 0:
            if completion[i] == "{":
                depth += 1
            elif completion[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return completion[start:i - 1].strip()

    # Fallback 1: "the answer is ..." or "= ..." near end of response.
    m = re.search(r"(?:the\s+(?:final\s+)?answer\s+is|=)\s*[:\s]*(.+?)(?:\.(?:\s|$)|$)",
                  completion[-500:], re.IGNORECASE)
    if m:
        ans = m.group(1).strip().rstrip(".")
        if ans:
            return ans

    # Fallback 2: last standalone number or short math expression.
    # Search from end for a line that is JUST a number/expression (not a sentence).
    for line in reversed(completion.strip().split("\n")):
        line = line.strip().strip("*").strip("$").strip()
        if not line:
            continue
        # A line that's purely a math answer: numbers, LaTeX, operators, no prose.
        if re.match(r"^[-\d\\{}\[\](),./^_+= sqrtfracpi]+$", line) and len(line) < 80:
            return line
    # Fallback 3: last number in the text.
    nums = re.findall(r"-?\d[\d,]*\.?\d*", completion)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return None


def _normalize_math(s: str) -> str:
    """Aggressive LaTeX normalization for string comparison."""
    s = s.strip()
    # Remove \left \right
    s = re.sub(r"\\(left|right)\s*", "", s)
    # Remove \text{...} and \textbf{...} etc
    s = re.sub(r"\\text(?:bf|rm|it)?\{([^}]*)\}", r"\1", s)
    # Normalize dfrac -> frac
    s = s.replace("\\dfrac", "\\frac")
    # \frac43 -> \frac{4}{3}  (single-char shorthand)
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    # \sqrt2 -> \sqrt{2}  (single-char shorthand)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # _5 -> _{5}  (single-char subscript shorthand)
    s = re.sub(r"_([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"_{\1}", s)
    # -1/3 -> -\frac{1}{3} for comparison (inside pmatrix etc)
    s = re.sub(r"(?<![0-9a-zA-Z])(-?\d+)/(\d+)", lambda m: f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}", s)
    # Remove degree symbols, percent signs (gold answers don't include them)
    s = re.sub(r"\^\\circ", "", s)
    s = re.sub(r"\\circ", "", s)
    s = s.replace("°", "")
    s = s.replace("\\%", "")
    s = s.replace("%", "")
    # Remove leading "x=" or "y=" for single-variable answers
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    # Remove \, spacing
    s = s.replace("\\,", "")
    # Remove whitespace
    s = re.sub(r"\s+", "", s)
    return s


def score_math500(extracted: str | None, gold: str) -> bool:
    if extracted is None:
        return False
    # Normalized string match first (fastest, catches most cases).
    if _normalize_math(extracted) == _normalize_math(gold):
        return True
    # Try symbolic comparison.
    try:
        from sympy.parsing.latex import parse_latex
        from sympy import simplify, S
        e = parse_latex(extracted)
        g = parse_latex(gold)
        if simplify(e - g) == S.Zero:
            return True
    except Exception:
        pass
    # Numeric comparison as last resort (handles "225" vs "225.0" etc).
    try:
        ev = float(extracted.replace(",", ""))
        gv = float(gold.replace(",", ""))
        if abs(ev - gv) < 1e-6:
            return True
    except (ValueError, TypeError):
        pass
    return False


# ---- BBH -------------------------------------------------------------------

def load_bbh(max_tasks: int | None = None) -> list[BenchmarkItem]:
    """Load BIG-Bench Hard. Uses zero-shot (no CoT exemplars) for simplicity."""
    from datasets import load_dataset
    items = []
    # BBH has 23 subtasks; load all via the combined dataset.
    try:
        # Try the combined version first.
        ds = load_dataset("lukaemon/bbh", split="test")
        for i, row in enumerate(ds):
            items.append(BenchmarkItem(
                id=f"bbh_{i}",
                prompt=row["input"] + "\n\nThink step by step. End with: the answer is <your answer>.",
                gold_answer=row["target"],
                metadata={"benchmark": "bbh"},
            ))
    except Exception:
        # Fallback: load per-task configs.
        task_names = [
            "boolean_expressions", "causal_judgement", "date_understanding",
            "disambiguation_qa", "formal_fallacies", "geometric_shapes",
            "hyperbaton", "logical_deduction_five_objects",
            "logical_deduction_seven_objects", "logical_deduction_three_objects",
            "movie_recommendation", "navigate", "object_counting",
            "penguins_in_a_table", "reasoning_about_colored_objects",
            "ruin_names", "salient_translation_error_detection",
            "snarks", "sports_understanding", "temporal_sequences",
            "tracking_shuffled_objects_five_objects",
            "tracking_shuffled_objects_seven_objects",
            "tracking_shuffled_objects_three_objects",
            "web_of_lies", "word_sorting",
        ]
        if max_tasks:
            task_names = task_names[:max_tasks]
        for task in task_names:
            try:
                ds = load_dataset("lukaemon/bbh", task, split="test")
                for j, row in enumerate(ds):
                    items.append(BenchmarkItem(
                        id=f"bbh_{task}_{j}",
                        prompt=row["input"] + "\n\nThink step by step. End with: the answer is <your answer>.",
                        gold_answer=row["target"],
                        metadata={"benchmark": "bbh", "task": task},
                    ))
            except Exception:
                continue
    return items


def extract_bbh(completion: str) -> str | None:
    # "the answer is X" pattern
    m = re.search(r"the answer is\s*[:\s]*(.+?)(?:\.|$)", completion, re.IGNORECASE)
    if m:
        return m.group(1).strip().strip("()").strip()
    # Fallback: last line
    lines = completion.strip().split("\n")
    return lines[-1].strip() if lines else None


def score_bbh(extracted: str | None, gold: str) -> bool:
    if extracted is None:
        return False
    return extracted.strip().lower() == gold.strip().lower()


# ---- ARC-Challenge ----------------------------------------------------------

def load_arc() -> list[BenchmarkItem]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for i, row in enumerate(ds):
        choices = row["choices"]
        labels = choices["label"]
        texts = choices["text"]
        formatted = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        gold = row["answerKey"]
        # Some entries use 1,2,3,4 instead of A,B,C,D.
        if gold.isdigit():
            gold = chr(ord("A") + int(gold) - 1)
        items.append(BenchmarkItem(
            id=f"arc_{i}",
            prompt=f"{row['question']}\n\n{formatted}\n\nAnswer with just the letter (A, B, C, or D).",
            gold_answer=gold,
            metadata={"benchmark": "arc_challenge"},
        ))
    return items


def extract_arc(completion: str) -> str | None:
    # Look for a single letter A-D.
    m = re.search(r"\b([A-D])\b", completion)
    return m.group(1) if m else None


def score_arc(extracted: str | None, gold: str) -> bool:
    if extracted is None:
        return False
    return extracted.strip().upper() == gold.strip().upper()


# ---- GPQA Diamond -----------------------------------------------------------

def load_gpqa() -> list[BenchmarkItem]:
    """Load GPQA Diamond (198 graduate-level science questions, multiple choice)."""
    from datasets import load_dataset
    import random
    ds = load_dataset("Wanfq/gpqa", "gpqa_diamond", split="train")
    items = []
    for i, row in enumerate(ds):
        # Shuffle choices so correct answer isn't always in the same position.
        # Use a deterministic shuffle keyed on question content.
        correct = row["Correct Answer"]
        choices = [
            row["Correct Answer"],
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
        ]
        rng = random.Random(hash(row["Question"]))
        rng.shuffle(choices)
        correct_idx = choices.index(correct)
        correct_letter = chr(ord("A") + correct_idx)

        formatted = "\n".join(f"{chr(ord('A') + j)}. {c}" for j, c in enumerate(choices))
        items.append(BenchmarkItem(
            id=f"gpqa_{i}",
            prompt=(
                f"{row['Question']}\n\n{formatted}\n\n"
                f"Think step by step, then answer with just the letter (A, B, C, or D)."
            ),
            gold_answer=correct_letter,
            metadata={"benchmark": "gpqa_diamond", "domain": row.get("High-level domain", "")},
        ))
    return items


def extract_gpqa(completion: str) -> str | None:
    # Look for "the answer is (X)" pattern first.
    m = re.search(r"the answer is\s*[:\s]*\(?([A-D])\)?", completion, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Look for a standalone letter A-D near the end.
    # Search last 200 chars to avoid picking up letters from reasoning.
    tail = completion[-200:] if len(completion) > 200 else completion
    m = re.search(r"\b([A-D])\b", tail)
    return m.group(1) if m else None


def score_gpqa(extracted: str | None, gold: str) -> bool:
    if extracted is None:
        return False
    return extracted.strip().upper() == gold.strip().upper()


# ---- IFEval -----------------------------------------------------------------

def load_ifeval() -> list[BenchmarkItem]:
    """Load IFEval (541 instruction-following prompts)."""
    import ifeval as ifeval_lib
    examples = ifeval_lib.get_default_dataset()
    items = []
    for i, ex in enumerate(examples):
        items.append(BenchmarkItem(
            id=f"ifeval_{i}",
            prompt=ex.prompt,
            gold_answer="",  # no single gold answer; scored by constraint checker
            metadata={
                "benchmark": "ifeval",
                "instruction_ids": ex.instruction_id_list,
                "kwargs": ex.kwargs,
            },
        ))
    return items


# IFEval uses its own scoring via the ifeval library, not extract+score.
# We handle this specially in run_eval.py.
def extract_ifeval(completion: str) -> str | None:
    return completion  # pass-through; scoring is done externally


def score_ifeval(extracted: str | None, gold: str) -> bool:
    raise NotImplementedError("IFEval uses external scoring; see run_eval.py")


# ---- Registry ---------------------------------------------------------------

@dataclass
class Benchmark:
    name: str
    load: Callable[[], list[BenchmarkItem]]
    extract: Callable[[str], str | None]
    score: Callable[[str | None, str], bool]


BENCHMARKS: dict[str, Benchmark] = {
    "math500": Benchmark("math500", load_math500, extract_math500, score_math500),
    "gpqa_diamond": Benchmark("gpqa_diamond", load_gpqa, extract_gpqa, score_gpqa),
    "ifeval": Benchmark("ifeval", load_ifeval, extract_ifeval, score_ifeval),
    "gsm8k": Benchmark("gsm8k", load_gsm8k, extract_gsm8k, score_gsm8k),
    "arc_challenge": Benchmark("arc_challenge", load_arc, extract_arc, score_arc),
}


def evaluate_benchmark(
    benchmark_name: str,
    completions: list[str],
    items: list[BenchmarkItem],
) -> list[ScoredItem]:
    """Score completions against benchmark items."""
    bench = BENCHMARKS[benchmark_name]
    scored = []
    for item, comp in zip(items, completions):
        extracted = bench.extract(comp)
        correct = bench.score(extracted, item.gold_answer)
        scored.append(ScoredItem(
            id=item.id, prompt=item.prompt, completion=comp,
            extracted_answer=extracted, gold_answer=item.gold_answer,
            correct=correct, metadata=item.metadata,
        ))
    return scored
