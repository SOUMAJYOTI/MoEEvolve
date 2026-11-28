from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import nn
from torch.nn import functional as F
from ..norm import rms_norm_no_scale
from .gated import collect_attn_sink_stats, sdpa_with_sink
if TYPE_CHECKING:
    from ...models.config import GPTConfig

class SoftmaxAttention(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, 'd_model must be divisible by n_heads'
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qk_norm = config.qk_norm
        self.scale = self.head_dim ** (-0.5)
        use_bias = getattr(config, 'attn_bias', True)
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=use_bias)
        self.kv_proj = nn.Linear(config.d_model, 2 * config.d_model, bias=use_bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=use_bias)
        self.out_proj._is_residual = True
        self.out_proj._is_attn_out = True
        self.out_proj.weight._is_attn_out_weight = True
        if getattr(config, 'attn_sink', False):
            self.sinks = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
            self.sinks._no_weight_decay = True
        else:
            self.register_parameter('sinks', None)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.proj_dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.context_window, config.context_window)).view(1, 1, config.context_window, config.context_window)
        self.register_buffer('mask', mask)

    def forward(self, x: torch.Tensor, kv: torch.Tensor=None) -> torch.Tensor:
        (bsz, seq_len, _) = x.size()
        if kv is None:
            kv = self.kv_proj(x)
        q = self.q_proj(x)
        kv = kv.view(bsz, seq_len, 2, self.n_heads, self.head_dim)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim)
        (k, v) = kv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.qk_norm:
            q = rms_norm_no_scale(q)
            k = rms_norm_no_scale(k)
        if getattr(self, 'collect_attn_stats', False):
            self.last_attn_stats = collect_attn_sink_stats(q, k, self.sinks, gate=None)
        if self.sinks is not None:
            attn_output = sdpa_with_sink(q, k, v, self.sinks, dropout_p=self.attn_dropout.p if self.training else 0.0, attn_dropout=self.attn_dropout, mask=self.mask, use_sdpa=False)
        else:
            attn_scores = q @ k.transpose(-2, -1) * self.scale
            attn_scores = attn_scores.masked_fill(self.mask[:, :, :seq_len, :seq_len] == 0, float('-inf'))
            attn_probs = F.softmax(attn_scores, dim=-1)
            attn_probs = self.attn_dropout(attn_probs)
            attn_output = attn_probs @ v
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        out = self.out_proj(attn_output)
        out = self.proj_dropout(out)
        return out
CausalSelfAttention = SoftmaxAttention
