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


# --- proxy_d512_tpp20 champions (routing-HPO program, 2026-07-08) ----------- #
# Per-routing LR grid on the d512/L8/32e/topk4/Muon proxy at TPP20, bs768 (grad-accum
# 4). 5 algos x 6 LRs = 30 cells, all completed clean (>=0.987 of budget), ALL zero
# starvation. Optimal LR = min-val cell per algo (interior minimum; lr5 turns back up
# so not a boundary edge). LR is WEAKLY identified: val varies only ~0.05 across the
# whole 8e-3..5.5e-2 range; lr3-lr4 (2.6e-2..3.8e-2) is the flat basin for all five.
# The shared substrate env (below) matches the grid BASE; only lr differs per algo.
_PROXY_TPP20_BASE = {
    "PERFGPT_OPTIMIZER": "muon", "MOEEVOLVE_AMP_DTYPE": "bf16",
    "MOEEVOLVE_D_MODEL": "512", "MOEEVOLVE_N_LAYERS": "8", "MOEEVOLVE_N_HEADS": "8",
    "MOEEVOLVE_N_EXPERTS": "32", "MOEEVOLVE_TOPK": "4", "MOEEVOLVE_N_SHARED": "1",
    "MOEEVOLVE_EXPERT_HIDDEN": "256", "MOEEVOLVE_SHARED_HIDDEN": "512",
    "MOEEVOLVE_CAP_FACTOR": "2.0", "PERFGPT_GRAD_ACCUM": "4",
}
_PROV_TPP20 = ("logbook/week-2026-07-06 (routing-HPO grid, evolve/hpo_routing_tpp20.py; "
               "jobs soumajs-rthpo-*); Muon+bf16 proxy, TPP20/bs768, all cells 0 starved")
_add(BestHP(
    routing="baseline", scale="proxy_d512_tpp20",
    lr=3.8e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "baseline", "MOEEVOLVE_AUX_COEFF": "0.01"},
    val_loss=3.2459, provenance=_PROV_TPP20,
))
# CONFIRMED (2026-07-09) via the corrected -bf re-run (tag soumajs-rthpo-auxfree-bf-*,
# PERFGPT_BIAS_RATE=1e-3 actually live). The bias-on grid is near-identical to the earlier
# bias-off grid at EVERY LR (Δval < 0.003; both 0 starved) — at the d512/32-expert proxy the
# §6.6 bias adaptation is a NO-OP because balance is already trivial. Champion LR unchanged at
# 2.6e-2 (interior min; lr5 turns back up). See logbook 2026-07-09 + evolve/plots/auxfree_bf_lr_grid.png.
_add(BestHP(
    routing="sigmoid_auxfree", scale="proxy_d512_tpp20",
    lr=2.6e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "sigmoid_auxfree",
           "PERFGPT_BIAS_RATE": "1e-3", "MOEEVOLVE_BIAS_UPDATE_RATE": "1e-3",
           "MOEEVOLVE_INPUT_NORM": "1", "MOEEVOLVE_Z_LOSS_COEFF": "0.0"},
    val_loss=3.2471,
    provenance=_PROV_TPP20 + "; bias-on -bf re-run 2026-07-09 confirms lr2.6e-2 (bias adaptation "
               "a no-op at proxy width; bias-on≈bias-off at every LR, all 0 starved)",
))
_add(BestHP(
    routing="quantile_balance", scale="proxy_d512_tpp20",
    lr=3.8e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "custom",
           "MOEEVOLVE_MUTATION_FILE": "paper_quantile_kexue11619.py",
           "MOEEVOLVE_TOPK_SCALING": "1.4"},
    val_loss=3.2421, provenance=_PROV_TPP20,   # best-balanced (lmr 1.02); lowest val among the ~3.25 cluster
))
_add(BestHP(
    routing="dynamic_top_p", scale="proxy_d512_tpp20",
    lr=2.6e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "custom",
           "MOEEVOLVE_MUTATION_FILE": "paper_2512_13996.py"},
    val_loss=3.2592, provenance=_PROV_TPP20,
))
# CAVEAT: sinkbal's val (2.964) is ~0.28 BELOW the other four (~3.25) while its
# load_max_ratio is far WORSE (1.76->2.61 vs ~1.0-1.15). Same steps/TPP/config, so
# nominally equal-FLOP-comparable, but a big win with worse balance matches the known
# sinkhorn eval-comparability artifact (see memory sinkhorn-eval-bypass-artifact).
# The LR (3.8e-2) is trustworthy; the cross-algorithm ranking is NOT — do not read
# "sinkhorn wins" from this val until the eval path is confirmed apples-to-apples.
_add(BestHP(
    routing="sinkhorn_bal", scale="proxy_d512_tpp20",
    lr=3.8e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "sinkhorn_bal",
           "MOEEVOLVE_SINKHORN_ITERS": "8", "MOEEVOLVE_SINKHORN_EPS": "0.1",
           "MOEEVOLVE_SINKHORN_EVAL": "1", "MOEEVOLVE_AUX_COEFF": "0.01"},
    val_loss=2.9639,
    provenance=_PROV_TPP20 + "; VAL SUSPECT vs other algos (worse lmr 2.23) — see code caveat",
))


# --- proxy_d512_tpp20_ar champions (Phase-3 per-algo autoresearch, 2026-07-13) ------------- #
# Full-HP autoresearch on the same proxy with LR PINNED at each algo's Phase-2b optimum; searched
# wd/warmup/schedule/embed-LR/moe-mult/clip/norm-placement/muP + per-algo routing knobs (~22 cells
# /algo, driver evolve/ar_phase3.py, jobs soumajs-rtar-*). 90/113 cells complete, all 0 starved.
# The winning DELTA off each algo's Phase-2b base is recorded in `extra` (merge onto the base cell).
# NOTE sinkbal is a KNOWN GAP (only 4 of 23 cells ran — its base stays champion pending re-run).
_PROV_AR = ("logbook/week-2026-07-06 (Phase-3 AR, evolve/ar_phase3.py; jobs soumajs-rtar-*); "
            "LR pinned per Phase-2b, full-HP search, proxy d512/TPP20, all 0 starved")
# baseline: aux_coeff 0.01 -> 0.003 is the single biggest lever (monotone: 3e-3->3.047, 1e-2->3.245,
# 3e-2->3.812). Aux load-loss acts as a strong val regularizer for Switch routing at this proxy.
_add(BestHP(
    routing="baseline", scale="proxy_d512_tpp20_ar",
    lr=3.8e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "baseline", "MOEEVOLVE_AUX_COEFF": "0.003"},
    val_loss=3.0472, provenance=_PROV_AR + "; champ variant aux3e3 (aux_coeff 0.003), Δ-0.198 vs base",
))
# auxfree / qbal / dtopp: higher embedding (AdamW) LR = 8e-3 wins each (~-0.03 vs base 2e-3).
_add(BestHP(
    routing="sigmoid_auxfree", scale="proxy_d512_tpp20_ar",
    lr=2.6e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "sigmoid_auxfree",
           "PERFGPT_BIAS_RATE": "1e-3", "MOEEVOLVE_INPUT_NORM": "1", "MOEEVOLVE_Z_LOSS_COEFF": "0.0",
           "NANO_EMBED_LR": "8e-3"},
    val_loss=3.2177, provenance=_PROV_AR + "; champ variant emblr8e3, Δ-0.030 vs base",
))
_add(BestHP(
    routing="quantile_balance", scale="proxy_d512_tpp20_ar",
    lr=3.8e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "custom",
           "MOEEVOLVE_MUTATION_FILE": "paper_quantile_kexue11619.py",
           "MOEEVOLVE_TOPK_SCALING": "1.4", "NANO_EMBED_LR": "8e-3"},
    val_loss=3.2194, provenance=_PROV_AR + "; champ variant emblr8e3, Δ-0.025 vs base",
))
_add(BestHP(
    routing="dynamic_top_p", scale="proxy_d512_tpp20_ar",
    lr=2.6e-2, batch_size=768, weight_decay=0.1, tpp=20.0,
    extra={**_PROXY_TPP20_BASE, "PERFGPT_ROUTING": "custom",
           "MOEEVOLVE_MUTATION_FILE": "paper_2512_13996.py", "NANO_EMBED_LR": "8e-3"},
    val_loss=3.2313, provenance=_PROV_AR + "; champ variant emblr8e3, Δ-0.029 vs base",
))
# sinkbal: KNOWN GAP — only base+mup+wd0p0/05 ran (4/23), fan-out dropped its LOW tier. base stays
# champion (val 2.9645) until the sweep is re-run; do not treat its AR as complete.


def best_hp(routing: str, scale: str) -> Optional[BestHP]:
    """Champion HP for (routing, scale), or None if that cell hasn't been searched."""
    return _BEST.get((routing, scale))


def list_champions() -> list[BestHP]:
    """All recorded champions (sorted by scale, then routing)."""
    return sorted(_BEST.values(), key=lambda h: (h.scale, h.routing))


def scales_for(routing: str) -> list[str]:
    """Which model scales have a recorded champion for this routing."""
    return sorted(s for (r, s) in _BEST if r == routing)
