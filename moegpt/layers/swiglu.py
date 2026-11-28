from __future__ import annotations
import torch
from torch import nn

class SwiGLU(nn.Module):

    def __init__(self, d_model, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or int(4 * d_model / 3)
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.w3._is_residual = True

    def forward(self, x):
        gate = self.w2(x)
        silu = gate * torch.sigmoid(gate)
        return self.w3(self.w1(x) * silu)
