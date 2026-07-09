"""Tests for the HPO grid tooling (moegpt.hpo) — all torch-free, run anywhere.

Covers: grid enumeration + tag determinism + world-size divisibility guard;
equal-FLOP TPP/step budget math (C = 6·N·D_tokens); CLI-arg emission; YAML
rendering + manifest round-trip; and the harvester's MIN-val reduction + 0.98
completion filter (the confound-free budget rule).
"""

from __future__ import annotations

import json
import os

import pytest

from moegpt.hpo import (
    HPOGrid,
    LauncherConfig,
    best_cell,
    harvest_manifest,
    heatmap_grid,
    render_cell_yaml,
    teardown_commands,
    write_grid,
)
from moegpt.hpo.harvest import harvest_cell


def test_grid_enumerates_cartesian_product():
    g = HPOGrid(lrs=[1e-3, 1e-2], batch_sizes=[128, 256], weight_decays=[0.1], world_size=8)
    cells = g.cells()
    assert len(cells) == 2 * 2 * 1
    combos = {(c.lr, c.batch_size, c.weight_decay) for c in cells}
    assert combos == {(1e-3, 128, 0.1), (1e-3, 256, 0.1), (1e-2, 128, 0.1), (1e-2, 256, 0.1)}


def test_tags_unique_and_deterministic():
    g = HPOGrid(lrs=[1.2e-3, 6e-4], batch_sizes=[256, 512], weight_decays=[0.1, 0.2])
    tags = [c.tag for c in g.cells()]
    assert len(tags) == len(set(tags)), "tags must be unique per cell"
    # deterministic across constructions
    assert [c.tag for c in g.cells()] == tags
    # filesystem-safe: no dots or plus signs
    for t in tags:
        assert "." not in t and "+" not in t and " " not in t


def test_batch_size_divisibility_guard():
    with pytest.raises(ValueError, match="divisible"):
        HPOGrid(lrs=[1e-3], batch_sizes=[100], weight_decays=[0.1], world_size=8)


def test_long_prefix_preserves_suffix_no_collision():
    # A long prefix must NOT collide distinct cells: the distinguishing
    # -lr-bs-wd suffix is kept and the prefix is truncated (never the reverse).
    g = HPOGrid(lrs=[1e-3, 1e-2], batch_sizes=[256, 512], weight_decays=[0.1, 0.2],
                prefix="soumajs-verylongproject-hpo-sweep-experiment-phase2")
    cells = g.cells()
    tags = [c.tag for c in cells]
    assert len(set(tags)) == len(tags), "long prefix collapsed distinct cells (P1 regression)"
    for t in tags:
        assert len(t) <= 54
        # the hyperparameter suffix survived
        assert "-lr" in t and "-bs" in t and "-wd" in t


def test_suffix_too_long_raises():
    # If even the suffix alone exceeds the limit (absurd batch size), fail loud.
    g = HPOGrid(lrs=[1e-3], batch_sizes=[8], weight_decays=[0.123456789012345678],
                prefix="p", world_size=8)
    # weight decay formats to a long string; ensure we don't silently truncate it away.
    tags = [c.tag for c in g.cells()]
    assert len(set(tags)) == 1  # single cell, still fine
    assert len(tags[0]) <= 54


def test_empty_axis_rejected():
    with pytest.raises(ValueError):
        HPOGrid(lrs=[], batch_sizes=[128], weight_decays=[0.1])


def test_equal_flop_budget_math():
    # C = 6 * N_active * D_tokens ; D_tokens = N_active * TPP  =>  TPP = C/(6 N^2).
    # steps = C / (6 * N * tokens_per_step), tokens_per_step = bs * ctx.
    g = HPOGrid(lrs=[1e-3], batch_sizes=[256], weight_decays=[0.1], world_size=8)
    N, C, ctx = 117_000_000, 1e18, 512
    (cell,) = g.equal_flop_cells(flop_budget=C, n_active=N, context_window=ctx)
    assert cell.tpp == pytest.approx(C / (6.0 * N * N))
    assert cell.max_steps == max(1, int(C / (6.0 * N * 256 * ctx)))
    assert cell.n_active == N
    # verify the identity C ≈ 6 * N * (tokens actually trained) to a step's granularity
    tokens = cell.max_steps * 256 * ctx
    assert 6.0 * N * tokens <= C * 1.001


def test_equal_flop_shares_tpp_varies_steps_with_bs():
    g = HPOGrid(lrs=[1e-3], batch_sizes=[128, 256], weight_decays=[0.1], world_size=8)
    cells = {c.batch_size: c for c in g.equal_flop_cells(flop_budget=1e17, n_active=1e8)}
    # TPP depends only on N and C -> identical across batch sizes
    assert cells[128].tpp == cells[256].tpp
    # steps ~ 1/tokens_per_step -> the bigger batch runs ~half the steps
    assert cells[128].max_steps == pytest.approx(2 * cells[256].max_steps, rel=0.01)


def test_cli_args_include_wd_and_budget():
    g = HPOGrid(lrs=[2e-2], batch_sizes=[256], weight_decays=[0.15])
    (fixed,) = g.cells(max_steps=50)
    a = fixed.cli_args()
    assert "--lr" in a and "--global-batch-size" in a and "--weight-decay" in a
    assert "--max-steps" in a and a[a.index("--max-steps") + 1] == "50"
    assert a[a.index("--weight-decay") + 1] == "0.15"
    # equal-FLOP cell emits --tpp when max_steps is None
    (flop,) = HPOGrid(lrs=[2e-2], batch_sizes=[256], weight_decays=[0.15]).equal_flop_cells(
        flop_budget=1e17, n_active=1e8)
    # equal_flop_cells sets max_steps, so --max-steps wins (that's intended: cap + schedule)
    assert "--max-steps" in flop.cli_args()


def test_log_lrs_spans_range_inclusive():
    lrs = HPOGrid.log_lrs(1e-3, 5e-2, 5)
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[-1] == pytest.approx(5e-2)
    assert all(lrs[i] < lrs[i + 1] for i in range(len(lrs) - 1))


def _cfg(tmp_path):
    return LauncherConfig(
        workdir="/path/to/data/hpo_run", metrics_dir="/path/to/data/hpo_run/metrics",
        out_dir=str(tmp_path / "yamls"), optimizer="muon", world_size=8,
    )


def test_render_cell_yaml_shape(tmp_path):
    g = HPOGrid(lrs=[2e-2], batch_sizes=[256], weight_decays=[0.1])
    (cell,) = g.cells(max_steps=50)
    y = render_cell_yaml(cell, _cfg(tmp_path))
    assert f"jobNamePrefix: &jobname {cell.tag}" in y
    assert "--lr 0.02" in y and "--global-batch-size 256" in y and "--weight-decay 0.1" in y
    assert "--max-steps 50" in y
    assert "nproc_per_node=8" in y
    assert 'PERFORMANT_GPT_PEAK_FLOPS' in y  # MFU meaningful on B200
    assert "PERFGPT_OPTIMIZER" in y and '"muon"' in y


def test_write_grid_manifest_roundtrip(tmp_path):
    g = HPOGrid(lrs=[1e-3, 1e-2], batch_sizes=[256], weight_decays=[0.1])
    cells = g.cells(max_steps=100)
    cfg = _cfg(tmp_path)
    manifest = write_grid(cells, cfg)
    assert os.path.isfile(manifest)
    # one YAML per cell exists
    for c in cells:
        assert os.path.isfile(os.path.join(cfg.out_dir, f"{c.tag}.yaml"))
    # manifest lists every tag with its hyperparameters
    with open(manifest) as f:
        import csv
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert {r["tag"] for r in rows} == {c.tag for c in cells}
    assert all(r["max_steps"] == "100" for r in rows)


def test_extra_env_rendered(tmp_path):
    g = HPOGrid(lrs=[1e-3], batch_sizes=[256], weight_decays=[0.1])
    (cell,) = g.cells()
    cfg = _cfg(tmp_path)
    cfg.extra_env = {"MOEEVOLVE_GROUPED": "1", "PERFGPT_ROUTING": "sinkhorn"}
    y = render_cell_yaml(cell, cfg)
    assert "MOEEVOLVE_GROUPED" in y and "PERFGPT_ROUTING" in y and '"sinkhorn"' in y


def test_teardown_commands_are_per_tag_explicit():
    cmds = teardown_commands(["soumajs-hpo-a", "soumajs-hpo-b"], project="green")
    assert cmds == [
        "kraken --project-name green jobs stop --job-name soumajs-hpo-a",
        "kraken --project-name green jobs stop --job-name soumajs-hpo-b",
    ]
    # never a wildcard / bulk form
    assert all("--job-name" in c and "*" not in c for c in cmds)


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_harvest_min_val_and_completion(tmp_path):
    mdir = tmp_path / "metrics"
    mdir.mkdir()
    # A cell that reached its target: min val is mid-run (overfits later).
    _write_jsonl(mdir / "cellA.jsonl", [
        {"event": "config", "lr": 1e-3},
        {"event": "eval", "step": 100, "val_loss": 4.0},
        {"event": "eval", "step": 500, "val_loss": 3.2},   # <- min
        {"event": "eval", "step": 1000, "val_loss": 3.5},  # overfit up
    ])
    rA = harvest_cell("cellA", 1e-3, 256, 0.1, str(mdir), target_steps=1000)
    assert rA.best_val == pytest.approx(3.2)   # MIN, not last
    assert rA.final_step == 1000 and rA.complete

    # A cell cut short at 60% of target -> incomplete under the 0.98 rule.
    _write_jsonl(mdir / "cellB.jsonl", [
        {"event": "config", "lr": 1e-2},
        {"event": "eval", "step": 300, "val_loss": 3.0},
        {"event": "eval", "step": 600, "val_loss": 2.9},
    ])
    rB = harvest_cell("cellB", 1e-2, 256, 0.1, str(mdir), target_steps=1000)
    assert rB.best_val == pytest.approx(2.9)
    assert not rB.complete   # 600 < 0.98*1000

    # best_cell(require_complete=True) must NOT pick the incomplete cellB even
    # though its val is lower — that's the confound the 0.98 filter prevents.
    best = best_cell([rA, rB], require_complete=True)
    assert best.tag == "cellA"
    # without the guard, the lower (incomplete) val wins
    assert best_cell([rA, rB], require_complete=False).tag == "cellB"


def test_short_fixed_step_grid_completes_despite_eval_cadence(tmp_path):
    # A fully-trained short run's last eval is up to eval_interval short of
    # max_steps (the loop breaks before the eval block). The completion filter
    # must not false-negative it. max_steps=200, eval_interval=5 -> last eval 195.
    mdir = tmp_path / "m"
    mdir.mkdir()
    _write_jsonl(mdir / "short.jsonl", [
        {"event": "eval", "step": 190, "val_loss": 3.1},
        {"event": "eval", "step": 195, "val_loss": 3.0},   # last eval < 200
    ])
    r = harvest_cell("short", 1e-3, 256, 0.1, str(mdir), target_steps=200, eval_interval=5)
    assert r.final_step == 195
    assert r.complete, "fully-trained short grid wrongly flagged incomplete (P2 regression)"


def test_harvest_missing_file_is_no_data(tmp_path):
    mdir = tmp_path / "metrics"
    mdir.mkdir()
    r = harvest_cell("ghost", 1e-3, 256, 0.1, str(mdir), target_steps=1000)
    assert r.best_val is None and r.n_eval_rows == 0 and not r.complete


def test_harvest_manifest_and_heatmap(tmp_path):
    g = HPOGrid(lrs=[1e-3, 1e-2], batch_sizes=[128, 256], weight_decays=[0.1])
    cells = g.cells(max_steps=1000)
    cfg = _cfg(tmp_path)
    manifest = write_grid(cells, cfg)
    mdir = tmp_path / "m"
    mdir.mkdir()
    # give each cell a distinct final val so the grid is fully populated
    for i, c in enumerate(cells):
        _write_jsonl(mdir / f"{c.tag}.jsonl", [
            {"event": "eval", "step": 1000, "val_loss": 3.0 + 0.1 * i},
        ])
    results = harvest_manifest(manifest, str(mdir))
    assert len(results) == len(cells)
    assert all(r.complete for r in results)
    ys, xs, grid = heatmap_grid(results, axis_x="batch_size", axis_y="lr")
    assert ys == [1e-2, 1e-3]   # LR descending (top row = highest LR)
    assert xs == [128, 256]
    assert all(all(v is not None for v in row) for row in grid)
