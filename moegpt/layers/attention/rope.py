"""Gated multi-head causal self-attention with rotary position embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from ...models.config import GPTConfig


def build_rope_cache(seq_len, dim, base=100000):
    """Precompute RoPE cos/sin tables, each shape (seq_len, dim // 2)."""
    positions = torch.arange(seq_len).unsqueeze(1)               # (seq_len, 1)
    freqs = torch.pow(base, torch.arange(0, dim, 2) / dim)       # (dim/2,)
    angles = positions / freqs                                   # (seq_len, dim/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin, position_ids):
    """Rotate adjacent (even, odd) pairs of a per-head tensor by each token's angle.

    x: (B, num_heads, T, head_dim). cos/sin: (context_window, head_dim // 2).
    position_ids: (B, T).
    """
    cos_pos = cos[position_ids].unsqueeze(1)
    sin_pos = sin[position_ids].unsqueeze(1)

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    x_rot_even = x_even * cos_pos - x_odd * sin_pos
    x_rot_odd = x_even * sin_pos + x_odd * cos_pos

    out = torch.empty_like(x)
    out[..., 0::2] = x_rot_even
    out[..., 1::2] = x_rot_odd
    return out


class GatedRopeAttention(nn.Module):
    """Gated multi-head causal self-attention with RoPE on Q and K.

    RoPE is applied to queries and keys only (values untouched), so attention
    scores depend on relative position (m - n) without drifting value content.
    Output is elementwise-gated by sigmoid(W_gate x). Supports KV reuse.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"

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

        cos_cache, sin_cache = build_rope_cache(config.context_window, self.head_dim)
        self.register_buffer("rope_cos", cos_cache, persistent=False)
        self.register_buffer("rope_sin", sin_cache, persistent=False)

    def forward(self, x: torch.Tensor, kv: torch.Tensor = None, position_ids: torch.Tensor = None) -> torch.Tensor:
        B, T, C = x.size()
        query = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if kv is None:
            kv = self.kv_proj(x).view(B, T, self.num_heads, 2 * self.head_dim)
        else:
            kv = kv.view(B, T, self.num_heads, 2 * self.head_dim)

        key, value = kv.chunk(2, dim=-1)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        if position_ids is None:
            position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        query = apply_rope(query, self.rope_cos, self.rope_sin, position_ids)
        key = apply_rope(key, self.rope_cos, self.rope_sin, position_ids)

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
