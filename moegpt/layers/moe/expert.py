import torch
import torch.nn as nn
from ..swiglu import SwiGLU

class Expert(nn.Module):

    def __init__(self, config, hidden_dim=None, in_dim=None) -> None:
        super().__init__()
        self.swiglu = SwiGLU(in_dim or config.d_model, hidden_dim=hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.swiglu(x)
        x = self.dropout(x)
        return x
