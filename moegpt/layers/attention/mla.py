"""Gated Multi-Latent Attention (MLA): low-rank KV projection + up-projection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from ...models.config import GPTConfig


class MultiLatentAttention(nn.Module):
    """Gated multi-head attention with a low-rank latent KV space (DeepSeek MLA).

    KV is projected to a compact ``d_mla`` latent, then up-projected back to
    per-head query dim before attention. Output is sigmoid-gated. Supports KV
    reuse via the optional latent ``kv`` argument.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, "d_model must be divisible by n_heads"
        assert config.d_mla % config.n_heads == 0, "d_mla must be divisible by n_heads"

        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.q_head_dim = config.d_model // config.n_heads
        self.kv_head_dim = config.d_mla // config.n_heads

        self.d_mla = config.d_mla

        self.W_q = nn.Linear(config.d_model, config.d_model)
        self.kv_proj = nn.Linear(config.d_model, 2 * config.d_mla)
        self.kv_upproj = nn.Linear(2 * self.kv_head_dim, 2 * self.q_head_dim)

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
        B, T, _ = x.size()
        query = self.W_q(x).view(B, T, self.num_heads, self.q_head_dim).transpose(1, 2)

        if kv is None:
            kv = self.kv_proj(x)
        kv = kv.view(B, T, self.num_heads, 2 * self.kv_head_dim)
        kv = self.kv_upproj(kv)

        key, value = kv.chunk(2, dim=-1)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        attn_scores = (query @ key.transpose(-2, -1)) * (self.q_head_dim ** -0.5)
        mask = self.mask[:, :, :T, :T]
        attn_scores.masked_fill_(mask == 0, float("-inf"))
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        gate = self.W_gate(x)
        context = attn_probs @ value
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        context = context * torch.sigmoid(gate)

        return self.out_proj(context)
