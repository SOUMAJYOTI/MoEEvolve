"""Routing algorithms for the MoE block (config is the dispatch table).

``config.routing_type`` selects a strategy; each is a small nn.Module registered
by name via @register_routing and built with build_routing(name, E, topk, cfg).
Every strategy returns exactly ``topk`` static indices per token (the Muon
stacked-shape + torch.compile invariant).

Strategies are added one per commit; importing this package registers whichever
are present. The baseline (Switch top-k + softmax) is always available.
"""

from __future__ import annotations

from . import (
    baseline,  # noqa: F401  (registers "baseline")
    dynamic_top_p,  # noqa: F401  (registers "dynamic_top_p")
    quantile_balance,  # noqa: F401  (registers "quantile_balance")
    sigmoid_auxfree,  # noqa: F401  (registers "sigmoid_auxfree")
    sinkhorn,  # noqa: F401  (registers "sinkhorn_bal")
)
from .base import RouterStrategy, build_routing, list_routing, register_routing

__all__ = ["RouterStrategy", "register_routing", "build_routing", "list_routing"]
