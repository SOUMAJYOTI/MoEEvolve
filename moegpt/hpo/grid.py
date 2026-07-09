"""HPO grid: the cartesian lr x batch-size x weight-decay sweep, as data.

This is the first-class, testable core of the HPO tooling that used to live as
one-off scripts (evolve/flop_grid.py, evolve/hpo_*_grid.py) coupled to a fragile
long-lived poller. Here the grid is PURE data: it enumerates cells and computes
each cell's tag + (optionally) an equal-FLOP TPP/step budget, with no cluster or
torch dependency. The launcher (launcher.py) renders one Kraken job per cell and
the harvester (harvest.py) reduces the per-cell JSONL metrics — both consume the
cells this module produces.

Two budget modes per cell:
  * fixed max_steps (smoke / quick grids): every cell trains the same #steps.
  * equal-FLOP (fair comparison): every cell trains to the SAME compute budget
    C = 6 * N_active * D_tokens. With D_tokens = N_active * TPP that gives
    TPP = C / (6 * N_active^2) and steps = C / (6 * N_active * tokens_per_step).
    N_active comes from moegpt.moe.param_count (torch-free), so the sizing is
    exact and reproducible. This is the confound-free budget: heavier configs do
    NOT get free extra compute (the lesson from the first evolutionary search).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Optional


def fmt(v: float) -> str:
    """Compact, filesystem-safe number for job tags: 1.2e-3 -> 1p2e-3."""
    s = f"{v:g}"
    return s.replace(".", "p").replace("+", "")


# Back-compat alias (was private); other modules may import either name.
_fmt = fmt


@dataclass(frozen=True)
class HPOCell:
    """One grid point: the (lr, batch_size, weight_decay) triple + its budget.

    ``tag`` is the deterministic job name (stable across runs so a manifest can
    map results back). ``tpp``/``max_steps`` are set only for equal-FLOP grids.
    """
    lr: float
    batch_size: int
    weight_decay: float
    tag: str
    tpp: Optional[float] = None
    max_steps: Optional[int] = None
    n_active: Optional[int] = None
    extra: dict = field(default_factory=dict)

    def cli_args(self) -> list[str]:
        """train.py CLI flags for this cell (the sweep surface)."""
        a = ["--lr", f"{self.lr:g}",
             "--global-batch-size", str(self.batch_size),
             "--weight-decay", f"{self.weight_decay:g}"]
        if self.max_steps is not None:
            a += ["--max-steps", str(self.max_steps)]
        elif self.tpp is not None:
            a += ["--tpp", f"{self.tpp:.4f}"]
        return a


@dataclass
class HPOGrid:
    """A lr x batch_size x weight_decay grid.

    Parameters
    ----------
    lrs, batch_sizes, weight_decays : the three swept axes.
    prefix : job-name prefix (a cluster requirement; also the teardown filter).
    world_size : GPUs per node — batch sizes MUST be divisible by it (DDP splits
        the global batch across ranks; an indivisible size splits unevenly).
    """
    lrs: list[float]
    batch_sizes: list[int]
    weight_decays: list[float]
    prefix: str = "soumajs-hpo"
    world_size: int = 8

    def __post_init__(self):
        if not (self.lrs and self.batch_sizes and self.weight_decays):
            raise ValueError("each of lrs / batch_sizes / weight_decays must be non-empty")
        bad = [b for b in self.batch_sizes if b % self.world_size != 0]
        if bad:
            raise ValueError(
                f"batch sizes {bad} not divisible by world_size {self.world_size} "
                f"(DDP would split unevenly)"
            )

    _MAX_TAG = 54  # cluster job-name length limit

    def _tag(self, lr: float, bs: int, wd: float) -> str:
        # Build the DISTINGUISHING suffix first, then truncate the PREFIX (never
        # the suffix) so distinct cells never collide. Truncating the whole string
        # after appending the suffix (the old bug) could strip the suffix for a
        # long prefix and produce duplicate tags -> same YAML / same JSONL / mis-
        # attributed results (exactly the confound this tooling exists to avoid).
        suffix = f"-lr{_fmt(lr)}-bs{bs}-wd{_fmt(wd)}"
        room = self._MAX_TAG - len(suffix)
        if room < 1:
            raise ValueError(f"hyperparameter suffix {suffix!r} exceeds the {self._MAX_TAG}-char job-name limit")
        return f"{self.prefix[:room]}{suffix}"

    def _tagged(self, cells: list[HPOCell]) -> list[HPOCell]:
        """Assert tag uniqueness before returning cells — a post-truncation
        collision would silently corrupt results, so fail loud instead."""
        tags = [c.tag for c in cells]
        if len(set(tags)) != len(tags):
            dupes = sorted({t for t in tags if tags.count(t) > 1})
            raise ValueError(f"duplicate cell tags after truncation: {dupes} "
                             f"(shorten the prefix — the {self._MAX_TAG}-char limit collided)")
        return cells

    def cells(self, *, max_steps: Optional[int] = None) -> list[HPOCell]:
        """Fixed-budget grid: every cell trains ``max_steps`` steps (or the
        trainer's own TPP/epoch budget when max_steps is None)."""
        out = []
        for lr, bs, wd in itertools.product(self.lrs, self.batch_sizes, self.weight_decays):
            out.append(HPOCell(lr=lr, batch_size=bs, weight_decay=wd,
                               tag=self._tag(lr, bs, wd), max_steps=max_steps))
        return self._tagged(out)

    def equal_flop_cells(self, *, flop_budget: float, n_active: int,
                         context_window: int = 512) -> list[HPOCell]:
        """Equal-FLOP grid: every cell trains to the SAME compute C=flop_budget.

        n_active is the model's active parameter count (from
        moegpt.moe.param_count.count_params(...)["active"]). TPP is shared across
        cells (it depends only on N_active and C); max_steps varies with batch
        size since tokens_per_step = batch_size * context_window.
        """
        if n_active <= 0:
            raise ValueError("n_active must be positive")
        tpp = flop_budget / (6.0 * n_active * n_active)
        out = []
        for lr, bs, wd in itertools.product(self.lrs, self.batch_sizes, self.weight_decays):
            tokens_per_step = bs * context_window
            steps = max(1, int(flop_budget / (6.0 * n_active * tokens_per_step)))
            out.append(HPOCell(lr=lr, batch_size=bs, weight_decay=wd,
                               tag=self._tag(lr, bs, wd), tpp=tpp, max_steps=steps,
                               n_active=n_active,
                               extra={"flop_budget": flop_budget, "context_window": context_window}))
        return self._tagged(out)

    @staticmethod
    def log_lrs(lo: float, hi: float, n: int) -> list[float]:
        """n log-spaced LRs in [lo, hi] inclusive (the standard LR-axis helper).

        Per the repo's LR-grid rule, default LR grids should span ~1e-3..5e-2 —
        edge optima are never final, so keep the range wide.
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        if n == 1:
            return [lo]
        llo, lhi = math.log10(lo), math.log10(hi)
        return [10 ** (llo + (lhi - llo) * i / (n - 1)) for i in range(n)]
