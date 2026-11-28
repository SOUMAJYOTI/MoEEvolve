from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from ._quack import quack_rmsnorm

class CustomLayerNorm(nn.Module):

    def __init__(self, d_model: int, eps: float=1e-06):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * normalized + self.beta

class RMSNorm(nn.Module):

    def __init__(self, d_model: int, eps: float=1e-06):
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

def get_norm_layer(norm_type: str, d_model: int, eps: float=1e-06):
    if norm_type == 'layernorm':
        return CustomLayerNorm(d_model, eps)
    elif norm_type == 'rmsnorm':
        return RMSNorm(d_model, eps)
    else:
        raise ValueError(f'Unknown norm_type: {norm_type}')

def rms_norm_no_scale(x: torch.Tensor, eps: float=1e-06) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=eps)
