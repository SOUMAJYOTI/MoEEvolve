"""Shared model helpers: weight init, optimizer param grouping, aux-loss sum."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..moe.block import MoEBlock


def init_weights(module: nn.Module, config) -> None:
    """GPT-2 weight init. Residual projections (attention out_proj, SwiGLU w3)
    are scaled by 1/sqrt(2*n_layers) to prevent signal growth through depth.
    """
    from ..moe.ep import GroupedExperts

    if isinstance(module, nn.Linear):
        std = config.init_std
        if getattr(module, "_is_residual", False):
            std /= math.sqrt(2 * config.n_layers)
        # Optional router-gate init override (zero-router-init trick). When
        # config.router_init_std is set, the tagged gate uses it INSTEAD of
        # init_std (e.g. 0.0 -> uniform routing at step 0). Default None = the
        # gate is init'd like any other Linear (unchanged behavior).
        router_std = getattr(config, "router_init_std", None)
        if router_std is not None and getattr(module, "_is_router", False):
            std = router_std
        torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=config.init_embed_std)
    elif isinstance(module, GroupedExperts):
        # GroupedExperts holds raw nn.Parameters (not nn.Linear), so the branches
        # above skip them and the default kaiming_uniform_ from reset_parameters
        # would survive — a DIFFERENT init than the ModuleList[Expert] loop path
        # (which is normal_(0, init_std) with w3 residual-scaled). Re-init here so
        # a from-scratch grouped run matches the loop path exactly: w1/w2 at
        # init_std, w3 (residual, feeds the stream) scaled by 1/sqrt(2*n_layers).
        std = config.init_std
        torch.nn.init.normal_(module.w1_EHD, mean=0.0, std=std)
        torch.nn.init.normal_(module.w2_EHD, mean=0.0, std=std)
        torch.nn.init.normal_(module.w3_EDH, mean=0.0, std=std / math.sqrt(2 * config.n_layers))


def configure_optimizer_param_groups(model: nn.Module, weight_decay: float):
    """Split params into decay / no-decay groups (nanoGPT-style).

    Decay: 2-D weight tensors (Linear / Embedding weights).
    No-decay: biases, LayerNorm/RMSNorm gammas, and `pos_emb` (1, T, d) — which
    would land in decay under the dim() >= 2 rule, so force it into no-decay.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith("pos_emb") or p.dim() < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def collect_aux_losses(model: nn.Module) -> torch.Tensor:
    """Sum auxiliary losses from all MoEBlock modules in the model."""
    total = torch.tensor(0.0)
    for m in model.modules():
        if isinstance(m, MoEBlock):
            total = total + m.aux_loss
    return total
