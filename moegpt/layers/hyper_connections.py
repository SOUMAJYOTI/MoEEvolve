from __future__ import annotations
from typing import Tuple
import torch
from torch import nn
from torch.nn import functional as F
ALPHA_INIT = 0.01
MHC_EPS = 1e-06

def sinkhorn_knopp(logits: torch.Tensor, n_iters: int, eps: float=MHC_EPS) -> torch.Tensor:
    matrix = torch.softmax(logits, dim=-1) + eps
    matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    for _ in range(n_iters - 1):
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    return matrix

class ManifoldHyperConnection(nn.Module):

    def __init__(self, n_branches: int, d_model: int, dynamic: bool=True, sinkhorn_iters: int=20, index: int=0) -> None:
        super().__init__()
        if n_branches < 1:
            raise ValueError(f'hc_branches must be >= 1, got {n_branches}')
        (self.n, self.d) = (n_branches, d_model)
        self.dynamic = dynamic
        self.sinkhorn_iters = sinkhorn_iters
        n = n_branches
        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        self.b_res = nn.Parameter(torch.zeros(n * n))
        if dynamic:
            self.phi = nn.Linear(n * d_model, 2 * n + n * n, bias=False)
            self.phi._mhc_init_seed = 141000 + index
            self.alpha = nn.Parameter(torch.full((3,), ALPHA_INIT))

    def operators(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.n
        (B, T) = x.shape[:2]
        pre = self.b_pre.expand(B, T, n)
        post = self.b_post.expand(B, T, n)
        if not self.dynamic:
            H_res = sinkhorn_knopp(self.b_res.view(n, n), self.sinkhorn_iters).expand(B, T, n, n)
            return (torch.sigmoid(pre) + MHC_EPS, 2.0 * torch.sigmoid(post), H_res)
        res = self.b_res.view(n, n).expand(B, T, n, n)
        if self.dynamic:
            with torch.autocast(device_type=x.device.type, enabled=False):
                v = x.reshape(B, T, n * self.d).float()
                inv_rms = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + MHC_EPS)
                proj = F.linear(v, self.phi.weight.float()) * inv_rms
            a = self.alpha.float()
            pre = pre + a[0] * proj[..., :n]
            post = post + a[1] * proj[..., n:2 * n]
            res = res + a[2] * proj[..., 2 * n:].view(B, T, n, n)
        H_pre = torch.sigmoid(pre) + MHC_EPS
        H_post = 2.0 * torch.sigmoid(post)
        H_res = sinkhorn_knopp(res, self.sinkhorn_iters)
        return (H_pre, H_post, H_res)

    @staticmethod
    def read(x: torch.Tensor, H_pre: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return (H_pre.to(x.dtype).unsqueeze(-1) * x).sum(dim=-2)

    @staticmethod
    def write(x: torch.Tensor, y: torch.Tensor, H_post: torch.Tensor, H_res: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            carried = (H_res.to(x.dtype).unsqueeze(-1) * x.unsqueeze(-2)).sum(dim=-3)
            return carried + H_post.to(x.dtype).unsqueeze(-1) * y.to(x.dtype).unsqueeze(-2)

class ManifoldHyperHead(nn.Module):

    def __init__(self, n_branches: int, d_model: int) -> None:
        super().__init__()
        (self.n, self.d) = (n_branches, d_model)
        self.fn = nn.Linear(n_branches * d_model, n_branches, bias=False)
        self.fn._mhc_init_seed = 141999
        self.base = nn.Parameter(torch.zeros(n_branches))
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (B, T) = x.shape[:2]
        with torch.autocast(device_type=x.device.type, enabled=False):
            flat = x.reshape(B, T, self.n * self.d).float()
            inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + MHC_EPS)
            mixes = F.linear(flat, self.fn.weight.float()) * inv_rms
            pre = torch.sigmoid(mixes * self.scale.float() + self.base.float()) + MHC_EPS
            return (pre.to(x.dtype).unsqueeze(-1) * x).sum(dim=-2)
