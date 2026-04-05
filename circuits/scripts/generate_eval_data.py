"""Generate and freeze the fixed eval datasets.

Outputs:
    data/boolmin_eval_500.jsonl  -- 125 per tier (easy, medium, hard, expert)
    data/ood_eval_100.jsonl      -- 9-10 input truth tables

Each line is a JSON object with: {id, tier, truth_table, reference_solution}.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
