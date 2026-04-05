"""ABC reference solver (optional, multi-level minimization).

Only used for comparison / extended quality scoring. Requires the `abc` binary
on PATH (https://github.com/berkeley-abc/abc).
"""

from __future__ import annotations

from src.data.truth_table_gen import TruthTable
from src.solver.espresso_ref import ReferenceSolution


def minimize(tt: TruthTable) -> ReferenceSolution:
    """Shell out to ABC via PLA input and parse the resulting network."""
    raise NotImplementedError
