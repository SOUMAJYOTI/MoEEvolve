"""Routing-strategy seam + registry.

A routing strategy maps router logits -> (gating_output, indices) with a FIXED
``topk`` static index count per token (the Muon stacked-shape + torch.compile
invariant — never a data-dependent or variable-k selection). Strategies are
registered by name and selected via ``config.routing_type``; the MoE router
(moegpt/moe/router.py) owns the gate ``nn.Linear`` and delegates the selection
math here. This is the "config is the dispatch table" pattern applied to routing.

Each strategy is a small nn.Module (so it can hold buffers — e.g. the loss-free
per-expert bias) constructed with (n_experts, topk, config). Its ``select``
returns:
    gating_output : [B, T, topk]  combine weights over the selected experts
    indices       : [B, T, topk]  int64 selected expert ids (exactly topk)
Optionally it exposes ``aux_loss(...)`` contributions and a per-optimizer-step
``update(...)`` hook (loss-free controllers); the base no-ops both.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

_ROUTING_REGISTRY: dict[str, Callable] = {}


def register_routing(name: str):
    """Decorator registering a RouterStrategy subclass under ``name``."""
    def deco(cls):
        if name in _ROUTING_REGISTRY:
            raise ValueError(f"routing strategy {name!r} already registered")
        _ROUTING_REGISTRY[name] = cls
        return cls
    return deco


def list_routing() -> list[str]:
    return sorted(_ROUTING_REGISTRY)


def build_routing(name: str, n_experts: int, topk: int, config=None) -> "RouterStrategy":
    """Instantiate a registered routing strategy by name."""
    if name not in _ROUTING_REGISTRY:
        raise ValueError(f"unknown routing_type {name!r}; registered: {list_routing()}")
    return _ROUTING_REGISTRY[name](n_experts, topk, config)


class RouterStrategy(nn.Module):
    """Base routing strategy: selection + gate over the router logits.

    Subclasses implement ``select(logits, training)`` and may override
    ``uses_batch_aux`` (whether the MoE block adds the Switch batch aux loss) and
    the ``update`` hook (per-optimizer-step, for loss-free bias controllers).
    """

    #: whether MoEBlock should add the standard Switch batch-wise load-balance
    #: aux loss for this strategy (structurally-balanced strategies set False).
    uses_batch_aux: bool = True
    #: whether MoEBlock should add the light SEQUENCE-level aux loss (§6.6). The
    #: aux-free controller keeps this as a belt-and-suspenders balance floor
    #: alongside the bias update; most strategies leave it False.
    uses_seq_aux: bool = False

    def __init__(self, n_experts: int, topk: int, config=None):
        super().__init__()
        self.n_experts = n_experts
        self.topk = topk

    def select(self, logits: torch.Tensor, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (gating_output [B,T,topk], indices [B,T,topk] int64)."""
        raise NotImplementedError

    @torch.no_grad()
    def update(self, tok_per_expert: torch.Tensor) -> None:
        """Per-optimizer-step controller hook (loss-free bias). Base: no-op."""
        return None
