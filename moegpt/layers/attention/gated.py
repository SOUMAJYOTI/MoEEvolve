from __future__ import annotations
import math
import os
from typing import Optional, TYPE_CHECKING
import torch
from torch import nn
from torch.nn import functional as F
from ..norm import rms_norm_no_scale
if TYPE_CHECKING:
    from ...models.config import GPTConfig

def _use_sdpa() -> bool:
    return os.environ.get('MOEGPT_SDPA', '1') == '1'

@torch.no_grad()
def collect_attn_sink_stats(query: torch.Tensor, key: torch.Tensor, sinks: Optional[torch.Tensor]=None, gate: Optional[torch.Tensor]=None, q_block: int=256) -> dict:
    (bsz, num_heads, seq_len, head_dim) = query.shape
    scale = head_dim ** (-0.5)
    kf = key.detach().float()
    qf = query.detach().float()
    sf = sinks.detach().float().view(1, num_heads, 1) if sinks is not None else None
    tok0_head_sum = torch.zeros(num_heads, device=query.device, dtype=torch.float32)
    tok0_count = 0
    early4_sum = torch.zeros((), device=query.device, dtype=torch.float32)
    early4_count = 0
    vsink_sum = torch.zeros((), device=query.device, dtype=torch.float32)
    vsink_count = 0
    col_idx = torch.arange(seq_len, device=query.device).view(1, seq_len)
    for qs in range(0, seq_len, q_block):
        qe = min(seq_len, qs + q_block)
        row_idx = torch.arange(qs, qe, device=query.device).view(qe - qs, 1)
        scores = qf[:, :, qs:qe, :] @ kf.transpose(-2, -1) * scale
        scores = scores.masked_fill(col_idx > row_idx, float('-inf'))
        lse_keys = torch.logsumexp(scores, dim=-1)
        if sf is not None:
            lse_tot = torch.logaddexp(lse_keys, sf)
            vsink_sum = vsink_sum + torch.exp(sf - lse_tot).sum()
            vsink_count += bsz * num_heads * (qe - qs)
        else:
            lse_tot = lse_keys
        p0 = torch.exp(scores[:, :, :, 0] - lse_tot)
        s_i1 = 1 if qs == 0 else 0
        if qe - qs > s_i1:
            tok0_head_sum = tok0_head_sum + p0[:, :, s_i1:].sum(dim=(0, 2))
            tok0_count += bsz * (qe - qs - s_i1)
        if seq_len >= 4 and qe > 4:
            s_i4 = max(0, 4 - qs)
            p_early4 = torch.exp(scores[:, :, s_i4:, :4] - lse_tot[:, :, s_i4:, None]).sum(dim=-1)
            early4_sum = early4_sum + p_early4.sum()
            early4_count += bsz * num_heads * (qe - qs - s_i4)
    out = {'sink_tok0_mean': float((tok0_head_sum.sum() / max(tok0_count * num_heads, 1)).item()), 'sink_tok0_max_head': float((tok0_head_sum / max(tok0_count, 1)).amax().item()), 'sink_early4_mean': float((early4_sum / max(early4_count, 1)).item()) if early4_count > 0 else 0.0, 'virtual_sink_mean': float((vsink_sum / max(vsink_count, 1)).item()) if sf is not None else 0.0}
    if gate is not None:
        gs = torch.sigmoid(gate.detach().float())
        out['gate_mean'] = float(gs.mean().item())
        out['gate_lt01_frac'] = float((gs < 0.1).float().mean().item())
    return out

def sdpa_with_sink(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, sinks: Optional[torch.Tensor], *, dropout_p: float=0.0, attn_dropout: Optional[nn.Dropout]=None, mask: Optional[torch.Tensor]=None, use_sdpa: bool=True) -> torch.Tensor:
    (bsz, num_heads, seq_len, head_dim) = query.shape
    if sinks is None:
        if use_sdpa:
            return F.scaled_dot_product_attention(query, key, value, dropout_p=dropout_p, is_causal=True)
        attn_scores = query @ key.transpose(-2, -1) * head_dim ** (-0.5)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask[:, :, :seq_len, :seq_len] == 0, torch.finfo(attn_scores.dtype).min)
        else:
            causal = torch.tril(torch.ones(seq_len, seq_len, device=query.device, dtype=torch.bool))
            attn_scores = attn_scores.masked_fill(~causal, torch.finfo(attn_scores.dtype).min)
        attn_probs = F.softmax(attn_scores, dim=-1)
        if attn_dropout is not None:
            attn_probs = attn_dropout(attn_probs)
        return attn_probs @ value
    if use_sdpa:
        pad_d = 8
        ext_d = head_dim + pad_d
        scale_corr = math.sqrt(ext_d / head_dim)
        q_sink = query.new_zeros(bsz, num_heads, seq_len, pad_d)
        q_sink[..., 0] = sinks.to(dtype=query.dtype).view(1, num_heads, 1)
        q_ext = F.pad(torch.cat([query * scale_corr, q_sink], dim=-1), (0, 0, 1, 0))
        k_pad = F.pad(key, (0, pad_d))
        k_sink_row = key.new_zeros(bsz, num_heads, 1, ext_d)
        k_sink_row[..., head_dim] = math.sqrt(ext_d)
        k_ext = torch.cat([k_sink_row, k_pad], dim=2)
        v_ext = F.pad(value, (0, pad_d, 1, 0))
        out_ext = F.scaled_dot_product_attention(q_ext, k_ext, v_ext, dropout_p=dropout_p, is_causal=True)
        return out_ext[:, :, 1:, :head_dim]
    attn_scores = query.float() @ key.float().transpose(-2, -1) * head_dim ** (-0.5)
    causal = mask[:, :, :seq_len, :seq_len].bool() if mask is not None else torch.tril(torch.ones(seq_len, seq_len, device=query.device, dtype=torch.bool))
    attn_scores = attn_scores.masked_fill(~causal, float('-inf'))
    sink_col = sinks.float().view(1, num_heads, 1, 1).expand(bsz, num_heads, seq_len, 1)
    probs_all = F.softmax(torch.cat([sink_col, attn_scores], dim=-1), dim=-1).to(value.dtype)
    attn_probs = probs_all[..., 1:]
    if attn_dropout is not None:
        attn_probs = attn_dropout(attn_probs)
    return attn_probs @ value

class GatedAttention(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, 'd_model must be divisible by n_heads'
        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qk_norm = config.qk_norm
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

    def forward(self, x: torch.Tensor, kv: torch.Tensor=None) -> torch.Tensor:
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
        gate = self.W_gate(x)
        if getattr(self, 'collect_attn_stats', False):
            self.last_attn_stats = collect_attn_sink_stats(query, key, self.sinks, gate)
        context = sdpa_with_sink(query, key, value, self.sinks, dropout_p=self.attn_dropout.p if self.training else 0.0, attn_dropout=self.attn_dropout, mask=self.mask, use_sdpa=_use_sdpa())
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        context = context * torch.sigmoid(gate)
        return self.out_proj(context)
