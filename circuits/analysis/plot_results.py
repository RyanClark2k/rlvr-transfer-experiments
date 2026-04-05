"""Paper figures entrypoint."""

from __future__ import annotations

from src.eval.analysis import (
    aggregate_results,
    plot_in_domain,
    plot_transfer_deltas,
    write_tables,
)


def main() -> None:
    summary = aggregate_results("results/")
    plot_in_domain(summary, "results/figures/in_domain.png")
    plot_transfer_deltas(summary, "results/figures/transfer.png")
    write_tables(summary, "results/tables/")


if __name__ == "__main__":
    main()
