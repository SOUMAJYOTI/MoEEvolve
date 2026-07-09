"""Gated multi-head causal self-attention (sigmoid output gate, no RoPE)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from ...models.config import GPTConfig


class GatedAttention(nn.Module):
    """Multi-head causal self-attention with a sigmoid output gate.

    The context is elementwise-gated by sigmoid(W_gate x) before the output
    projection. Supports KV reuse via the optional ``kv`` argument.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads

        self.W_q = nn.Linear(config.d_model, config.d_model)
        self.kv_proj = nn.Linear(config.d_model, 2 * config.d_model)

        self.W_gate = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj._is_residual = True

        self.attn_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.context_window, config.context_window)).unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, kv: torch.Tensor = None) -> torch.Tensor:
        B, T, C = x.size()
        query = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if kv is None:
            kv = self.kv_proj(x).view(B, T, self.num_heads, 2 * self.head_dim)
        else:
            kv = kv.view(B, T, self.num_heads, 2 * self.head_dim)

        key, value = kv.chunk(2, dim=-1)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        attn_scores = (query @ key.transpose(-2, -1)) * (self.head_dim ** -0.5)
        mask = self.mask[:, :, :T, :T]
        attn_scores.masked_fill_(mask == 0, torch.finfo(attn_scores.dtype).min)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        gate = self.W_gate(x)
        context = attn_probs @ value
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        context = context * torch.sigmoid(gate)

        return self.out_proj(context)
