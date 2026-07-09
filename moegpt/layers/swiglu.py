"""SwiGLU feed-forward block (LLaMA style)."""

from __future__ import annotations

import torch
from torch import nn


class SwiGLU(nn.Module):
    """SwiGLU MLP: w3(silu(w2 x) * w1 x). Three matrices, no bias.

    ``hidden_dim`` lets callers build "granular" experts narrower than a dense
    FFN; None falls back to the 4d/3 default.
    """

    def __init__(self, d_model, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or int(4 * d_model / 3)

        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.w3._is_residual = True

    def forward(self, x):
        gate = self.w2(x)
        # SiLU(x) = x * sigmoid(x), expanded from F.silu.
        silu = gate * torch.sigmoid(gate)
        return self.w3(self.w1(x) * silu)
