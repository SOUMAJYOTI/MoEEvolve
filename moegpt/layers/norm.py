"""Normalization layers: CustomLayerNorm and RMSNorm.

Both expose a learnable scale; RMSNorm additionally routes through the optional
quack fused kernel on fp16/bf16 when enabled (see ``_quack``).
"""

from __future__ import annotations

import torch
from torch import nn

from ._quack import quack_rmsnorm


class CustomLayerNorm(nn.Module):
    """LayerNorm normalizing each sample to mean=0, variance=1 over features."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # gamma: scale (init 1), beta: shift (init 0).
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * normalized + self.beta


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Normalizes by the RMS of the features (no mean subtraction); cheaper and
    more stable than LayerNorm. Uses quack's fused kernel on fp16/bf16 when
    enabled — same math (y = gamma * x / sqrt(mean(x^2) + eps)), bitwise-equal
    up to low-precision rounding.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if quack_rmsnorm is not None and x.dtype in (torch.float16, torch.bfloat16):
            return quack_rmsnorm(x, self.gamma, eps=self.eps)
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        normalized = x / rms
        return self.gamma * normalized


def get_norm_layer(norm_type: str, d_model: int, eps: float = 1e-6):
    """Factory: map a norm_layer_type string to a norm module."""
    if norm_type == "layernorm":
        return CustomLayerNorm(d_model, eps)
    elif norm_type == "rmsnorm":
        return RMSNorm(d_model, eps)
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}")
