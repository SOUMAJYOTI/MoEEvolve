"""Transformer building blocks + per-layer FF/attention builders.

Dense-vs-MoE and the attention variant are both decided per layer from config,
matching the original ``_build_ff`` / ``_build_attn`` dispatch.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..layers.attention import build_attention
from ..layers.hyper_connections import HyperNetwork
from ..layers.norm import get_norm_layer
from ..layers.swiglu import SwiGLU
from ..moe.block import MoEBlock
from .config import GPTConfig


class FeedForward(nn.Module):
    """Position-wise dense feed-forward network (SwiGLU) used in dense layers."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.swiglu = SwiGLU(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.swiglu(x)
        x = self.dropout(x)
        return x


def build_ff(config: GPTConfig, layer_id: Optional[int] = None) -> nn.Module:
    """Build the per-layer feed-forward sublayer (dense SwiGLU or MoEBlock).

    Layers with index < moe_dense_layers use a plain dense SwiGLU FFN, the rest
    use MoEBlock (DeepSeek convention: keep the first layer(s) dense because the
    router is unstable on the rawest representations). When layer_id is None the
    decision falls back purely to n_experts.
    """
    dense_layers = getattr(config, "moe_dense_layers", 0)
    is_dense = config.n_experts <= 1 or (layer_id is not None and layer_id < dense_layers)
    return FeedForward(config) if is_dense else MoEBlock(config)


# Kept as a thin alias for callers using the original private name.
_build_ff = build_ff
_build_attn = build_attention


class TransformerBlock(nn.Module):
    """A single Transformer block: pre-norm self-attention + feed-forward."""

    def __init__(self, config: GPTConfig, layer_id: Optional[int] = None) -> None:
        super().__init__()
        self.ln1 = get_norm_layer(config.norm_layer_type, config.d_model)
        self.attn = build_attention(config)
        self.ln2 = get_norm_layer(config.norm_layer_type, config.d_model)
        self.ff = build_ff(config, layer_id=layer_id)

    def forward(self, x: torch.Tensor, kv: Optional[torch.Tensor] = None) -> torch.Tensor:
        # pre-norm + residual
        x = x + self.attn(self.ln1(x), kv)
        x = x + self.ff(self.ln2(x))
        return x


class HyperTransformerBlock(nn.Module):
    """Transformer block with hyper-connections replacing residuals.

    Each sublayer (attention, FFN) gets its own HyperNetwork that mixes r
    branches. Forward expects h of shape (B, T, r, d) and returns the same.
    """

    def __init__(self, config: GPTConfig, layer_id: int) -> None:
        super().__init__()
        r = config.hc_branches
        d = config.d_model

        self.hyper_attn = HyperNetwork(r, d, layer_id, dynamic=config.dynamic_hyper)
        self.ln1 = get_norm_layer(config.norm_layer_type, d)
        self.attn = build_attention(config)

        self.hyper_ff = HyperNetwork(r, d, layer_id, dynamic=config.dynamic_hyper)
        self.ln2 = get_norm_layer(config.norm_layer_type, d)
        self.ff = build_ff(config, layer_id=layer_id)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, T, r, d]
        # --- attention ---
        mix_h, beta = self.hyper_attn.width_connection(h)
        h_o = self.attn(self.ln1(mix_h[..., 0, :]))        # [B, T, d]
        h = self.hyper_attn.depth_connection(mix_h, h_o, beta)  # [B, T, r, d]

        # --- feed-forward ---
        mix_h, beta = self.hyper_ff.width_connection(h)
        h_o = self.ff(self.ln2(mix_h[..., 0, :]))          # [B, T, d]
        h = self.hyper_ff.depth_connection(mix_h, h_o, beta)    # [B, T, r, d]
        return h
