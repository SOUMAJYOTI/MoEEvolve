from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import nn
from torch.nn import functional as F
from ..norm import rms_norm_no_scale
if TYPE_CHECKING:
    from ...models.config import GPTConfig
from .gated import _use_sdpa, collect_attn_sink_stats, sdpa_with_sink

def build_rope_cache(seq_len, dim, base=100000):
    positions = torch.arange(seq_len).unsqueeze(1)
    freqs = torch.pow(base, torch.arange(0, dim, 2) / dim)
    angles = positions / freqs
    return (torch.cos(angles), torch.sin(angles))

def apply_rope(x, cos, sin, position_ids):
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

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, 'd_model must be divisible by n_heads'
        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qk_norm = config.qk_norm
        assert self.head_dim % 2 == 0, 'head_dim must be even for RoPE'
        use_bias = getattr(config, 'attn_bias', True)
        self.W_q = nn.Linear(config.d_model, config.d_model, bias=use_bias)
        self.kv_proj = nn.Linear(config.d_model, 2 * config.d_model, bias=use_bias)
        self.W_gate = nn.Linear(config.d_model, config.d_model, bias=use_bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=use_bias)
        self.out_proj._is_residual = True
        self.out_proj._is_attn_out = True
        self.out_proj.weight._is_attn_out_weight = True
        if getattr(config, 'attn_sink', False):
            self.sinks = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.sinks._no_weight_decay = True
        else:
            self.register_parameter('sinks', None)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.register_buffer('mask', torch.tril(torch.ones(config.context_window, config.context_window)).unsqueeze(0).unsqueeze(0), persistent=False)
        (cos_cache, sin_cache) = build_rope_cache(config.context_window, self.head_dim)
        self.register_buffer('rope_cos', cos_cache, persistent=False)
        self.register_buffer('rope_sin', sin_cache, persistent=False)

    def forward(self, x: torch.Tensor, kv: torch.Tensor=None, position_ids: torch.Tensor=None) -> torch.Tensor:
        (B, T, C) = x.size()
        query = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if kv is None:
            kv = self.kv_proj(x).view(B, T, self.num_heads, 2 * self.head_dim)
        else:
            kv = kv.view(B, T, self.num_heads, 2 * self.head_dim)
        (key, value) = kv.chunk(2, dim=-1)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if self.qk_norm:
            query = rms_norm_no_scale(query)
            key = rms_norm_no_scale(key)
        if position_ids is None:
            position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        query = apply_rope(query, self.rope_cos, self.rope_sin, position_ids)
        key = apply_rope(key, self.rope_cos, self.rope_sin, position_ids)
        gate = self.W_gate(x)
        if getattr(self, 'collect_attn_stats', False):
            self.last_attn_stats = collect_attn_sink_stats(query, key, self.sinks, gate)
        context = sdpa_with_sink(query, key, value, self.sinks, dropout_p=self.attn_dropout.p if self.training else 0.0, attn_dropout=self.attn_dropout, mask=self.mask, use_sdpa=_use_sdpa())
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        context = context * torch.sigmoid(gate)
        return self.out_proj(context)
