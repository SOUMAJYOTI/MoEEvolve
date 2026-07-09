"""Model-scale registry: the named geometries the HP tables are keyed against.

A "scale" is a compact geometry descriptor (the fields that move the param
count). Two are settled today: the d512/L8 PROXY used for cheap routing/HPO
search, and the d768/L12 1B point the repo is built around. Torch-free — this is
just the geometry data; moegpt.moe.param_count turns it into totals.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelScale:
    name: str
    d_model: int
    n_layers: int
    n_experts: int
    topk: int
    n_shared_experts: int
    moe_expert_hidden: int
    shared_expert_hidden: int
    moe_dense_layers: int
    tie_embeddings: bool
    note: str = ""


SCALES = {
    # The cheap search proxy (routing / evolutionary / equal-FLOP grids ran here).
    "proxy_d512": ModelScale(
        name="proxy_d512", d_model=512, n_layers=8, n_experts=32, topk=4,
        n_shared_experts=1, moe_expert_hidden=256, shared_expert_hidden=512,
        moe_dense_layers=1, tie_embeddings=False,
        note="d512/L8/32e — routing + HPO search proxy; Muon diverges at proxy so AdamW used for some sweeps",
    ),
    # The settled 1B point (1,336,756,032 total / 117M active / 91.2% sparse).
    "moe_1b": ModelScale(
        name="moe_1b", d_model=768, n_layers=12, n_experts=192, topk=4,
        n_shared_experts=1, moe_expert_hidden=256, shared_expert_hidden=512,
        moe_dense_layers=1, tie_embeddings=True,
        note="d768/L12/192e top-4 + coarse shared512 + tied — 1.34B total / 117M active",
    ),
}


def get_scale(name: str) -> ModelScale:
    if name not in SCALES:
        raise ValueError(f"unknown scale {name!r}; known: {sorted(SCALES)}")
    return SCALES[name]
