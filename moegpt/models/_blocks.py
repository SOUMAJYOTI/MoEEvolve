from __future__ import annotations
import os as _os
from typing import Optional
import torch
from torch import nn
from ..layers.attention import build_attention
from ..layers.hyper_connections import ManifoldHyperConnection
from ..layers.moe.block import MoEBlock
from ..layers.norm import get_norm_layer
from ..layers.swiglu import SwiGLU
from .config import GPTConfig
_NVTX = _os.environ.get('MOEGPT_NVTX', '0') == '1' and torch.cuda.is_available()

class FeedForward(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.swiglu = SwiGLU(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.swiglu(x)
        x = self.dropout(x)
        return x

def build_ff(config: GPTConfig, layer_id: Optional[int]=None) -> nn.Module:
    dense_layers = getattr(config, 'moe_dense_layers', 0)
    is_dense = config.n_experts <= 1 or (layer_id is not None and layer_id < dense_layers)
    return FeedForward(config) if is_dense else MoEBlock(config)
_build_ff = build_ff
_build_attn = build_attention

class TransformerBlock(nn.Module):

    def __init__(self, config: GPTConfig, layer_id: Optional[int]=None) -> None:
        super().__init__()
        self.ln1 = get_norm_layer(config.norm_layer_type, config.d_model)
        self.attn = build_attention(config, layer_id=layer_id)
        self.ln2 = get_norm_layer(config.norm_layer_type, config.d_model)
        self.ff = build_ff(config, layer_id=layer_id)
        from ..routing.base import residual_path_class
        rp_cls = residual_path_class(config)
        if rp_cls is not None:
            with torch.random.fork_rng(devices=[]):
                self.rp = rp_cls(config, 0 if layer_id is None else layer_id)
        else:
            self.rp = None

    def forward(self, x: torch.Tensor, kv: Optional[torch.Tensor]=None) -> torch.Tensor:
        if self.rp is not None:
            rp = self.rp
            x = rp.combine(x, self.attn(rp.pre(self.ln1(x), 'attn'), kv), 'attn')
            x = rp.combine(x, self.ff(rp.pre(self.ln2(x), 'ff')), 'ff')
            return x
        if _NVTX:
            with torch.cuda.nvtx.range('attn'):
                x = x + self.attn(self.ln1(x), kv)
            with torch.cuda.nvtx.range('ff/moe'):
                x = x + self.ff(self.ln2(x))
            return x
        x = x + self.attn(self.ln1(x), kv)
        x = x + self.ff(self.ln2(x))
        return x

class HyperTransformerBlock(nn.Module):

    def __init__(self, config: GPTConfig, layer_id: int) -> None:
        super().__init__()
        (n, d) = (config.hc_branches, config.d_model)
        kw = dict(dynamic=config.hc_dynamic, sinkhorn_iters=config.hc_sinkhorn_iters)
        self.ln1 = get_norm_layer(config.norm_layer_type, d)
        self.attn = build_attention(config, layer_id=layer_id)
        self.ln2 = get_norm_layer(config.norm_layer_type, d)
        self.ff = build_ff(config, layer_id=layer_id)
        with torch.random.fork_rng(devices=[]):
            self.hc_attn = ManifoldHyperConnection(n, d, index=2 * layer_id, **kw)
            self.hc_ff = ManifoldHyperConnection(n, d, index=2 * layer_id + 1, **kw)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        (H_pre, H_post, H_res) = self.hc_attn.operators(h)
        y = self.attn(self.ln1(ManifoldHyperConnection.read(h, H_pre)))
        h = ManifoldHyperConnection.write(h, y, H_post, H_res)
        (H_pre, H_post, H_res) = self.hc_ff.operators(h)
        y = self.ff(self.ln2(ManifoldHyperConnection.read(h, H_pre)))
        h = ManifoldHyperConnection.write(h, y, H_post, H_res)
        return h
