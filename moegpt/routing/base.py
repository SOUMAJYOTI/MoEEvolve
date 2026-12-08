from __future__ import annotations
from typing import Callable
import torch
import torch.nn as nn
_ROUTING_REGISTRY: dict[str, Callable] = {}

def register_routing(name: str):

    def deco(cls):
        if name in _ROUTING_REGISTRY:
            raise ValueError(f'routing strategy {name!r} already registered')
        _ROUTING_REGISTRY[name] = cls
        return cls
    return deco

def list_routing() -> list[str]:
    return sorted(_ROUTING_REGISTRY)

def routing_class(name: str):
    if name not in _ROUTING_REGISTRY:
        raise ValueError(f'unknown routing_type {name!r}; registered: {list_routing()}')
    return _ROUTING_REGISTRY[name]

def build_routing(name: str, n_experts: int, topk: int, config=None) -> 'RouterStrategy':
    return routing_class(name)(n_experts, topk, config)

def residual_path_class(config):
    name = getattr(config, 'routing_type', None)
    if not name or getattr(config, 'n_experts', 1) <= 1:
        return None
    return getattr(routing_class(name), 'Residual', None)


def resolve_hybrid_full_attn_flags(config) -> tuple[bool, ...]:
    from ..models.config import resolve_mamba2_hybrid_flags
    n_layers = int(getattr(config, 'n_layers', 1))
    every = getattr(config, 'mamba2_full_attn_every', 4)
    cfg_pattern = getattr(config, 'mamba2_hybrid_pattern', None)
    if cfg_pattern is not None:
        return resolve_mamba2_hybrid_flags(n_layers, every=every, pattern=cfg_pattern)
    name = getattr(config, 'routing_type', None)
    if name and getattr(config, 'n_experts', 1) > 1:
        cls = routing_class(name)
        fn = getattr(cls, 'hybrid_layer_kind', None)
        if callable(fn):
            kinds = [fn(i, n_layers) for i in range(n_layers)]
            if any((k is not None for k in kinds)):
                out = []
                for (i, k) in enumerate(kinds):
                    if not isinstance(k, str) or k.strip().upper() not in ('M', 'A'):
                        raise ValueError(f"{name}.hybrid_layer_kind({i}, {n_layers}) must return 'M' or 'A', got {k!r}")
                    out.append(k.strip().upper() == 'A')
                return tuple(out)
        cand_pattern = getattr(cls, 'hybrid_pattern', None)
        if cand_pattern is not None:
            return resolve_mamba2_hybrid_flags(n_layers, every=every, pattern=cand_pattern)
    return resolve_mamba2_hybrid_flags(n_layers, every=every, pattern=None)

class RouterStrategy(nn.Module):
    uses_batch_aux: bool = True
    uses_seq_aux: bool = False
    wants_inputs: bool = False
    capacity_factor = None
    last_step_stats: dict = {}
    Residual = None
    hybrid_pattern: str | None = None

    @classmethod
    def hybrid_layer_kind(cls, layer_id: int, n_layers: int) -> str | None:
        return None

    def __init__(self, n_experts: int, topk: int, config=None):
        super().__init__()
        self.n_experts = n_experts
        self.topk = topk

    def select(self, logits: torch.Tensor, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def update(self, tok_per_expert: torch.Tensor) -> None:
        return None

    @torch.no_grad()
    def update_null(self, null_slots, total_slots) -> None:
        return None

    def extra_loss(self):
        return None
