"""Results aggregation and plotting.

Consumes the per-benchmark JSON outputs of boolmin_eval and transfer_eval
and produces the tables + figures for the paper.
"""

from __future__ import annotations


def aggregate_results(results_dir: str) -> dict:
    """Walk results dir, load all JSON, return structured summary dict."""
    raise NotImplementedError


def plot_in_domain(summary: dict, out_path: str) -> None:
    """Per-tier correctness rate + quality ratio bar chart."""
    raise NotImplementedError


def plot_transfer_deltas(summary: dict, out_path: str) -> None:
    """Cross-domain benchmark delta (trained - base) chart."""
    raise NotImplementedError


def write_tables(summary: dict, out_dir: str) -> None:
    """Write markdown / LaTeX tables."""
    raise NotImplementedError
