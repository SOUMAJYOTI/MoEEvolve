from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import nn
from torch.nn import functional as F
from ..norm import rms_norm_no_scale
from .gated import collect_attn_sink_stats, sdpa_with_sink
if TYPE_CHECKING:
    from ...models.config import GPTConfig

class MultiLatentAttention(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, 'd_model must be divisible by n_heads'
        assert config.d_mla % config.n_heads == 0, 'd_mla must be divisible by n_heads'
        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.q_head_dim = config.d_model // config.n_heads
        self.kv_head_dim = config.d_mla // config.n_heads
        self.qk_norm = config.qk_norm
        use_bias = getattr(config, 'attn_bias', True)
        self.d_mla = config.d_mla
        self.W_q = nn.Linear(config.d_model, config.d_model, bias=use_bias)
        self.kv_proj = nn.Linear(config.d_model, 2 * config.d_mla, bias=use_bias)
        self.kv_upproj = nn.Linear(2 * self.kv_head_dim, 2 * self.q_head_dim, bias=use_bias)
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

    def forward(self, x: torch.Tensor, kv: torch.Tensor=None) -> torch.Tensor:
        (B, T, _) = x.size()
        query = self.W_q(x).view(B, T, self.num_heads, self.q_head_dim).transpose(1, 2)
        if kv is None:
            kv = self.kv_proj(x)
        kv = kv.view(B, T, self.num_heads, 2 * self.kv_head_dim)
        kv = self.kv_upproj(kv)
        (key, value) = kv.chunk(2, dim=-1)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if self.qk_norm:
            query = rms_norm_no_scale(query)
            key = rms_norm_no_scale(key)
        gate = self.W_gate(x)
        if getattr(self, 'collect_attn_stats', False):
            self.last_attn_stats = collect_attn_sink_stats(query, key, self.sinks, gate)
        if self.sinks is not None:
            context = sdpa_with_sink(query, key, value, self.sinks, dropout_p=self.attn_dropout.p if self.training else 0.0, attn_dropout=self.attn_dropout, mask=self.mask, use_sdpa=False)
        else:
            attn_scores = query @ key.transpose(-2, -1) * self.q_head_dim ** (-0.5)
            mask = self.mask[:, :, :T, :T]
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
            attn_probs = F.softmax(attn_scores, dim=-1)
            attn_probs = self.attn_dropout(attn_probs)
            context = attn_probs @ value
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        context = context * torch.sigmoid(gate)
        return self.out_proj(context)
