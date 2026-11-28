import torch
from torch import nn
from .residual_path import ResidualPath

class ScalarPeriLN(ResidualPath):
    EPS = 1e-06
    normalizes_branch = True

    def __init__(self, config, layer_id):
        super().__init__(config, layer_id)
        g0 = 0.02
        self.attn_gain = nn.Parameter(torch.tensor(g0, dtype=torch.float32))
        self.ff_gain = nn.Parameter(torch.tensor(g0, dtype=torch.float32))

    def pre(self, h, kind):
        return h

    def _out_norm(self, y, g):
        yf = y.float()
        yn = yf * torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + self.EPS)
        return (yn * g.float()).to(y.dtype)

    def combine(self, x, y, kind):
        g = self.attn_gain if kind == 'attn' else self.ff_gain
        return x + self._out_norm(y, g)
