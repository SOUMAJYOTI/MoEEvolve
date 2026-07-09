"""Hyperparameter-optimization tooling: the lr x batch-size x weight-decay grid.

Three composable, torch-free pieces (the proven flop_grid/hpo_*_grid pattern,
distilled into first-class, testable code with no fragile long-lived poller):

  grid      HPOGrid / HPOCell — enumerate the sweep as data; optional equal-FLOP
            TPP/step sizing from moegpt.moe.param_count.
  launcher  render one Kraken job YAML per cell + a MANIFEST.tsv; identity-gated
            teardown command helper. No cluster dependency (pure rendering).
  harvest   read per-cell JSONL metrics, apply the 0.98 completion filter, reduce
            to a best-val table / heatmap grid.

Typical flow: build a grid -> write_grid(cells, cfg) -> `kraken jobs create`
each YAML (normal fan-out, not a poller) -> later harvest_manifest(...) from FSX.
"""

from __future__ import annotations

from .grid import HPOCell, HPOGrid
from .harvest import (
    CellResult,
    best_cell,
    format_table,
    harvest_cell,
    harvest_manifest,
    heatmap_grid,
)
from .launcher import LauncherConfig, render_cell_yaml, teardown_commands, write_grid

__all__ = [
    "HPOGrid",
    "HPOCell",
    "LauncherConfig",
    "render_cell_yaml",
    "write_grid",
    "teardown_commands",
    "CellResult",
    "harvest_cell",
    "harvest_manifest",
    "best_cell",
    "format_table",
    "heatmap_grid",
]
