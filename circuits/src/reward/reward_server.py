"""Reward-computation HTTP server.

Long-running process that the training loop calls to score rollouts.
Holds an in-memory cache of (truth_table_hash -> ReferenceSolution) so
Espresso is only run once per unique instance.

Endpoints:
    POST /score
        body: {"instances": [{"truth_table": ..., "output": "..."}]}
        resp: {"rewards": [float, ...], "breakdowns": [...]}
    GET /health
"""

from __future__ import annotations


def main() -> None:
    """Parse args, start server (FastAPI/uvicorn)."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
