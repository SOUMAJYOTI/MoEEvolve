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
    # Same proxy GEOMETRY as proxy_d512, but the routing-HPO→AR program (2026-07-08+)
    # pinned it to a TPP20 token budget under Muon+bf16 (bs768/grad-accum4). Registered
    # as its own scale key so the per-routing TPP20 LR-grid champions are traceable.
    "proxy_d512_tpp20": ModelScale(
        name="proxy_d512_tpp20", d_model=512, n_layers=8, n_experts=32, topk=4,
        n_shared_experts=1, moe_expert_hidden=256, shared_expert_hidden=512,
        moe_dense_layers=1, tie_embeddings=False,
        note="proxy_d512 geometry at TPP20 (routing-HPO grid, Muon+bf16, cap2.0)",
    ),
    # The Phase-3 per-algo autoresearch cells: identical geometry+budget to
    # proxy_d512_tpp20, LR pinned per Phase-2b optimum, full-HP search on top.
    "proxy_d512_tpp20_ar": ModelScale(
        name="proxy_d512_tpp20_ar", d_model=512, n_layers=8, n_experts=32, topk=4,
        n_shared_experts=1, moe_expert_hidden=256, shared_expert_hidden=512,
        moe_dense_layers=1, tie_embeddings=False,
        note="proxy_d512_tpp20 + Phase-3 full-HP autoresearch (LR pinned per Phase-2b)",
    ),
    # The settled 1B point. shared_expert_hidden = routed width (256), set 2026-07-21:
    # the shared expert is no longer deliberately wider than routed. Totals recompute to
    # 1,330,268,096 total / 110,511,936 active / 91.7% sparse (down from the old shared512
    # 1.337B/117M/91.2%). The prior shared512 1B runs remain valid at THEIR geometry; this
    # descriptor is the go-forward arch.
    "moe_1b": ModelScale(
        name="moe_1b", d_model=768, n_layers=12, n_experts=192, topk=4,
        n_shared_experts=1, moe_expert_hidden=256, shared_expert_hidden=256,
        moe_dense_layers=1, tie_embeddings=True,
        note="d768/L12/192e top-4 + shared256 (= routed width) + tied — 1.33B total / 110.5M active",
    ),
}


def get_scale(name: str) -> ModelScale:
    if name not in SCALES:
        raise ValueError(f"unknown scale {name!r}; known: {sorted(SCALES)}")
    return SCALES[name]
