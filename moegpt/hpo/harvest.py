"""Reduce per-cell JSONL metrics to a best-val table / heatmap grid.

The trainer writes one JSON object per eval step to
``PERFGPT_METRICS_DIR/<tag>.jsonl`` (a "config" record first, then "eval"
records with step / val_loss / ...). This module reads those files, joins them
to the grid manifest, and reduces each cell to its best (min) val loss.

Two guardrails carried over from the equal-FLOP grid experience:
  * Use MIN val over the run, not the last value — long runs overfit, so the
    best val is usually mid-run.
  * For equal-FLOP grids, only accept a cell whose final logged step reached
    >= completion_frac (default 0.98) of its target — a cell cut short at 80%
    trained on fewer FLOPs and is NOT comparable. 0.98, not 0.8: the 0.8
    threshold once let wave-0 cells finish at ~80% while wave-1 ran 100%,
    confounding the comparison. Cells below the bar are reported as incomplete.

Pure stdlib (json/csv). matplotlib is imported lazily only if a heatmap PNG is
requested, so importing this module is dependency-light.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class CellResult:
    tag: str
    lr: float
    batch_size: int
    weight_decay: float
    best_val: Optional[float]      # min val_loss over the run (None if no eval rows)
    final_step: Optional[int]
    target_steps: Optional[int]
    complete: bool                 # final_step >= completion_frac * target_steps
    n_eval_rows: int


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        return []
    return rows


def _eval_rows(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("event") == "eval"]


def harvest_cell(tag: str, lr: float, batch_size: int, weight_decay: float,
                 metrics_dir: str, *, target_steps: Optional[int] = None,
                 completion_frac: float = 0.98, eval_interval: int = 5) -> CellResult:
    """Reduce one cell's JSONL to a CellResult (best val + completion status).

    ``eval_interval`` (the trainer's steps-between-evals) is subtracted from the
    completion bar: the run breaks at ``global_step >= max_steps`` *before* the
    eval block, so the last logged eval is the largest eval-multiple below
    max_steps — up to ``eval_interval`` short of it. Without this slack a fully
    trained short grid (max_steps < eval_interval/(1-frac)) would be flagged
    incomplete. For real equal-FLOP grids (thousands of steps) it is a no-op.
    """
    records = _read_jsonl(os.path.join(metrics_dir, f"{tag}.jsonl"))
    evals = _eval_rows(records)
    vals = [r["val_loss"] for r in evals
            if isinstance(r.get("val_loss"), (int, float)) and math.isfinite(r["val_loss"])]
    best_val = min(vals) if vals else None
    final_step = evals[-1].get("step") if evals else None
    if target_steps is not None and final_step is not None:
        complete = final_step >= completion_frac * target_steps - eval_interval
    else:
        complete = bool(evals)  # no target => "complete" iff it produced any eval
    return CellResult(tag=tag, lr=lr, batch_size=batch_size, weight_decay=weight_decay,
                      best_val=best_val, final_step=final_step, target_steps=target_steps,
                      complete=complete, n_eval_rows=len(evals))


def harvest_manifest(manifest_path: str, metrics_dir: str, *,
                     completion_frac: float = 0.98) -> list[CellResult]:
    """Harvest every cell named in a MANIFEST.tsv (written by launcher.write_grid)."""
    out = []
    with open(manifest_path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            ts = int(row["max_steps"]) if row.get("max_steps") else None
            out.append(harvest_cell(
                row["tag"], float(row["lr"]), int(row["batch_size"]), float(row["weight_decay"]),
                metrics_dir, target_steps=ts, completion_frac=completion_frac,
            ))
    return out


def best_cell(results: list[CellResult], *, require_complete: bool = True) -> Optional[CellResult]:
    """The cell with the lowest best_val (among complete cells if required)."""
    pool = [r for r in results if r.best_val is not None and (r.complete or not require_complete)]
    return min(pool, key=lambda r: r.best_val) if pool else None


def format_table(results: list[CellResult]) -> str:
    """A compact text table sorted by best_val (incomplete cells flagged)."""
    rows = sorted(results, key=lambda r: (r.best_val is None, r.best_val or 0.0))
    lines = [f"{'tag':<40}{'lr':<9}{'bs':<6}{'wd':<7}{'best_val':<10}{'step':<12}{'status'}"]
    for r in rows:
        bv = f"{r.best_val:.4f}" if r.best_val is not None else "-"
        step = f"{r.final_step}/{r.target_steps}" if r.target_steps else str(r.final_step)
        status = "ok" if r.complete else ("incomplete" if r.n_eval_rows else "no-data")
        lines.append(f"{r.tag:<40}{r.lr:<9g}{r.batch_size:<6}{r.weight_decay:<7g}"
                     f"{bv:<10}{step:<12}{status}")
    return "\n".join(lines)


def heatmap_grid(results: list[CellResult], axis_x: str = "batch_size", axis_y: str = "lr"):
    """Reduce to a (y_values, x_values, grid) tuple of best_val over two axes.

    For axes with a third swept dimension, each (x,y) cell takes the MIN best_val
    over that dimension. Returns plain lists (no numpy) so it stays dependency
    -light; pass to plot_heatmap for a PNG.
    """
    valid = {"lr", "batch_size", "weight_decay"}
    if axis_x not in valid or axis_y not in valid:
        raise ValueError(f"axes must be in {valid}")
    xs = sorted({getattr(r, axis_x) for r in results})
    ys = sorted({getattr(r, axis_y) for r in results}, reverse=True)  # LR high->low, top row
    grid = [[None] * len(xs) for _ in ys]
    for r in results:
        if r.best_val is None:
            continue
        i = ys.index(getattr(r, axis_y))
        j = xs.index(getattr(r, axis_x))
        cur = grid[i][j]
        grid[i][j] = r.best_val if cur is None else min(cur, r.best_val)
    return ys, xs, grid


def plot_heatmap(results: list[CellResult], out_path: str,
                 axis_x: str = "batch_size", axis_y: str = "lr", title: str = "HPO grid — min val loss"):
    """Write a viridis heatmap PNG of best val loss over two axes (needs matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ys, xs, grid = heatmap_grid(results, axis_x=axis_x, axis_y=axis_y)
    arr = [[float("nan") if v is None else v for v in row] for row in grid]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(arr, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([f"{y:g}" for y in ys])
    ax.set_xlabel(axis_x)
    ax.set_ylabel(axis_y)
    ax.set_title(title)
    fig.colorbar(im, label="min val loss")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
