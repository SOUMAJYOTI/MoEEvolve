"""Master config: best-known hyperparameters per (routing algorithm x model scale).

The "where do I start" registry — champion HPs each routing strategy reached at
each named model scale, with provenance back to the logbook. Torch-free.

  scales     ModelScale registry (the geometries: proxy_d512, moe_1b).
  best_hps   BestHP table keyed by (routing, scale) + lookups (best_hp,
             list_champions, scales_for).

Absent cells are honest "not yet searched", never guessed. Feed best_hp() into
the HPO grid (as center) or the evolution seed genome; a run can also start
directly from a champion via BestHP.sweep_env() + its (lr, batch_size, wd).
"""

from __future__ import annotations

from .best_hps import BestHP, best_hp, list_champions, scales_for
from .scales import SCALES, ModelScale, get_scale

__all__ = [
    "ModelScale",
    "SCALES",
    "get_scale",
    "BestHP",
    "best_hp",
    "list_champions",
    "scales_for",
]
