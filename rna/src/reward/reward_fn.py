"""RNA reward function — ViennaRNA-based verification.

Reward in [0, 1.1]:
  - Unparseable or wrong length      -> 0.0
  - match_fraction < 0.8             -> 0.0 (below cooperative-folding threshold)
  - match_fraction >= 0.8 and < 1.0  -> match_fraction * 0.9
  - match_fraction == 1.0 (perfect)  -> 1.0 + stability_bonus

See experiment.md §"Verification (Reward Signal)".
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    match_threshold: float = 0.8
    stability_bonus_weight: float = 0.1
    format_reward: float = 0.05
    # Stepping-stone reward for correct-length + valid-alphabet sequences that
    # fold incorrectly. Without this, 75%+ of rollouts produce zero fold-based
    # gradient because they fail the length gate. This gives the model a
    # learnable path: first match length, then match structure.
    length_match_reward: float = 0.15


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    parseable: bool
    seq_valid: bool        # correct alphabet + correct length
    match_fraction: float
    perfect: bool
    mfe: float | None      # minimum free energy (only if folded)
    predicted_structure: str | None
    model_sequence: str | None


# ---- Sequence parsing (permissive) -----------------------------------------

# Echo-back format: "Sequence:  A G G C A U ..."
_ECHO_PATTERN = re.compile(
    r"Sequence:\s+((?:[AUGCaugc]\s*)+)", re.IGNORECASE
)
# Old format: "SEQUENCE = AGGCAU..."
_SEQ_PATTERN = re.compile(r"SEQUENCE\s*=\s*([AUGCaugc]+)", re.IGNORECASE)
# Fallback: any long stretch of AUGC
_FALLBACK_PATTERN = re.compile(r"[AUGCaugc]{10,}")


def parse_sequence(model_output: str) -> str | None:
    """Extract RNA sequence from model output.

    Tries (in order):
      1. Echo-back format: "Sequence:  A G G C A U ..." (space-separated)
      2. Contiguous format: "SEQUENCE = AGGCAU..."
      3. Fallback: last long stretch of AUGC characters
    Takes the LAST match (model may revise its answer).
    """
    # 1. Echo-back: find all "Sequence: ..." lines, take last.
    echo_matches = list(_ECHO_PATTERN.finditer(model_output))
    if echo_matches:
        raw = echo_matches[-1].group(1)
        # Strip spaces to get contiguous sequence.
        seq = re.sub(r"\s+", "", raw).upper()
        if seq and all(c in "AUGC" for c in seq):
            return seq

    # 2. SEQUENCE = ... (contiguous).
    seq_matches = list(_SEQ_PATTERN.finditer(model_output))
    if seq_matches:
        return seq_matches[-1].group(1).upper()

    # 3. Fallback: last long AUGC stretch.
    matches = _FALLBACK_PATTERN.findall(model_output)
    return matches[-1].upper() if matches else None


# ---- Reward computation ----------------------------------------------------

def compute_reward(
    target_structure: str,
    model_output: str,
    config: RewardConfig = RewardConfig(),
) -> RewardBreakdown:
    seq = parse_sequence(model_output)

    if seq is None:
        return RewardBreakdown(
            total=0.0, parseable=False, seq_valid=False,
            match_fraction=0.0, perfect=False, mfe=None,
            predicted_structure=None, model_sequence=None,
        )

    # Alphabet check (before length adjustment so we reject bad chars early).
    if not all(c in "AUGC" for c in seq):
        return RewardBreakdown(
            total=config.format_reward,
            parseable=True, seq_valid=False,
            match_fraction=0.0, perfect=False, mfe=None,
            predicted_structure=None, model_sequence=seq,
        )

    # Length adjustment: pad with A (neutral, unpaired) or trim to match target.
    # Wrong-length sequences get folded and scored rather than discarded,
    # giving GRPO gradient signal where there was none. Correct-length
    # sequences still score higher (no fold distortion from padding).
    target_len = len(target_structure)
    length_exact = len(seq) == target_len
    if len(seq) < target_len:
        seq = seq + "A" * (target_len - len(seq))
    elif len(seq) > target_len:
        seq = seq[:target_len]

    # Fold with ViennaRNA.
    import RNA  # lazy import; ViennaRNA is a C extension
    predicted_structure, mfe = RNA.fold(seq)

    # Compare structures.
    matches = sum(1 for a, b in zip(predicted_structure, target_structure) if a == b)
    match_fraction = matches / len(target_structure)

    if match_fraction == 1.0 and length_exact:
        stability_bonus = min(config.stability_bonus_weight, -mfe / 50.0)
        total = 1.0 + max(0.0, stability_bonus)
        return RewardBreakdown(
            total=total, parseable=True, seq_valid=True,
            match_fraction=1.0, perfect=True, mfe=mfe,
            predicted_structure=predicted_structure, model_sequence=seq,
        )
    elif match_fraction >= config.match_threshold:
        total = match_fraction * 0.9
        # Exact length gets full score; padded/trimmed gets a penalty.
        if not length_exact:
            total *= 0.8
        return RewardBreakdown(
            total=total, parseable=True, seq_valid=length_exact,
            match_fraction=match_fraction, perfect=False, mfe=mfe,
            predicted_structure=predicted_structure, model_sequence=seq,
        )
    else:
        # Below threshold. Give stepping-stone reward scaled by match_fraction
        # so there's gradient toward better folds, not just a flat 0.15.
        # Exact-length sequences score higher than padded/trimmed ones.
        base = config.length_match_reward if length_exact else config.format_reward * 2
        total = base + match_fraction * 0.3  # smooth gradient: 0-threshold maps to 0-0.24
        return RewardBreakdown(
            total=total, parseable=True, seq_valid=length_exact,
            match_fraction=match_fraction, perfect=False, mfe=mfe,
            predicted_structure=predicted_structure, model_sequence=seq,
        )


def batch_compute_rewards(
    targets: list[str],
    outputs: list[str],
    config: RewardConfig = RewardConfig(),
) -> list[RewardBreakdown]:
    return [compute_reward(t, o, config) for t, o in zip(targets, outputs)]
