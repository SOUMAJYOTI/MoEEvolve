from __future__ import annotations
import torch
from torch import nn

class ResidualPath(nn.Module):

    def __init__(self, config, layer_id: int) -> None:
        super().__init__()
        self.d_model = int(config.d_model)
        self.n_layers = int(config.n_layers)
        self.layer_id = int(layer_id)

    def pre(self, h: torch.Tensor, kind: str) -> torch.Tensor:
        return h

    def combine(self, x: torch.Tensor, y: torch.Tensor, kind: str) -> torch.Tensor:
        return x + y

    def extra_loss(self):
        return None
