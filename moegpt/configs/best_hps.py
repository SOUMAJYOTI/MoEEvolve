"""Master config: the latest best-known hyperparameters per (routing algorithm x
model scale).

This is the "where do I start a run" table — the champion HPs each routing
strategy converged to at each model scale, with provenance (the experiment /
commit / week that produced them) so a value is traceable, not folklore. Lookups
feed the HPO grid (as the grid center) and the evolution loop (as the seed
genome's default genes), and a run can start straight from a champion.

Torch-free plain data. Each entry maps CLI/env sweep knobs (lr, batch_size,
weight_decay + the MoE + routing knobs the trainer reads) to the best point
found so far. UNKNOWN cells are omitted (absence = not yet searched), never
guessed — an empty lookup is an honest "no champion yet".

Provenance keys reference the logbook week + the mainline commit/job family that
produced the value. See logbook/ for the full story.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class BestHP:
    """Champion hyperparameters for one (routing, scale) cell."""
    routing: str
    scale: str
    lr: float
    batch_size: int
    weight_decay: float
    tpp: Optional[float] = None          # token budget (tokens = active_params * tpp)
    extra: dict = field(default_factory=dict)  # routing/MoE knobs (env names -> values)
    val_loss: Optional[float] = None     # best val at the recorded budget (for context, not a promise)
    provenance: str = ""                 # logbook week + commit/job family that produced this

    def sweep_env(self) -> dict:
        """The env/knob overrides a run sets to reproduce this champion (routing +
        extra). lr/batch_size/weight_decay go on the CLI; these are the env vars."""
        env = {"PERFGPT_ROUTING": self.routing}
        env.update(self.extra)
        return env


# (routing, scale) -> BestHP. Only cells with a real recorded champion are here.
# NOTE: values are the best points found in the search program logged in logbook/.
# Where a scale hasn't been searched for a routing, the cell is intentionally absent.
_BEST: dict[tuple, BestHP] = {}


def _add(hp: BestHP):
    _BEST[(hp.routing, hp.scale)] = hp


# --- moe_1b champions ------------------------------------------------------- #
# The champion HPO grid (LR x bs x TPP) on the settled geometry. Muon optimizer.
# Best cell overall: lr5e-3 / bs640 / tpp70 -> val 2.579 (logbook wk 06-22).
_add(BestHP(
    routing="baseline", scale="moe_1b",
    lr=5e-3, batch_size=640, weight_decay=0.1, tpp=70.0,
    extra={"PERFGPT_OPTIMIZER": "muon", "PERFGPT_GRAD_ACCUM": "4"},
    val_loss=2.579,
    provenance="logbook/week-2026-06-22 (champion HPO grid, commit fbfbc1e); bs640 needs grad-accum 4",
))
# Width-robust aux-free point: z-loss=0 + router-input-norm holds at d768 (0
# starved, best d768 val 2.989). The balancing fix, not a full LR/TPP champion.
_add(BestHP(
    routing="sigmoid_auxfree", scale="moe_1b",
    lr=5e-3, batch_size=256, weight_decay=0.1, tpp=None,
    extra={"PERFGPT_OPTIMIZER": "muon", "MOEEVOLVE_BIAS_UPDATE_RATE": "1e-3",
           "MOEEVOLVE_INPUT_NORM": "1", "MOEEVOLVE_Z_LOSS_COEFF": "0.0"},
    val_loss=2.989,
    provenance="logbook/week-2026-06-29 (z0+input-norm 'z0in' fix; job soumajs-inorm-d768-z0in); "
               "z-loss=0 is required for aux-free (nonzero starves the sigmoid gate)",
))

# --- proxy_d512 champions --------------------------------------------------- #
# Equal-FLOP per-router LR grid on the proxy: sinkhorn wins at every LR / scale
# (1e17/1e18/3e18); baseline lands in the equifinality cluster (logbook wk 06-15/22).
_add(BestHP(
    routing="sinkhorn_bal", scale="proxy_d512",
    lr=1.2e-3, batch_size=256, weight_decay=0.1, tpp=None,
    extra={"PERFGPT_OPTIMIZER": "adamw", "MOEEVOLVE_SINKHORN_ITERS": "4",
           "MOEEVOLVE_SINKHORN_EPS": "0.5", "MOEEVOLVE_TOPK": "16",
           "MOEEVOLVE_N_SHARED": "2", "MOEEVOLVE_EXPERT_HIDDEN": "512"},
    val_loss=None,
    provenance="logbook/week-2026-06-15..22 (equal-FLOP grid, commits 541fc19/40758d5); "
               "sinkhorn wins all 3 FLOP scales; AdamW at proxy (Muon diverges there)",
))


def best_hp(routing: str, scale: str) -> Optional[BestHP]:
    """Champion HP for (routing, scale), or None if that cell hasn't been searched."""
    return _BEST.get((routing, scale))


def list_champions() -> list[BestHP]:
    """All recorded champions (sorted by scale, then routing)."""
    return sorted(_BEST.values(), key=lambda h: (h.scale, h.routing))


def scales_for(routing: str) -> list[str]:
    """Which model scales have a recorded champion for this routing."""
    return sorted(s for (r, s) in _BEST if r == routing)
