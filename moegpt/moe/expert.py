"""A single MoE expert: a (possibly granular/narrow) SwiGLU FFN."""

import torch
import torch.nn as nn

from ..layers.swiglu import SwiGLU


class Expert(nn.Module):
    def __init__(self, config, hidden_dim=None) -> None:
        super().__init__()
        # hidden_dim lets us build "granular" experts narrower than a dense FFN.
        # When None, SwiGLU falls back to its 4d/3 default.
        self.swiglu = SwiGLU(config.d_model, hidden_dim=hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.swiglu(x)
        x = self.dropout(x)
        return x
