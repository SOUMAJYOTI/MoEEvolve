"""Optimizers: the fused MuonAdamW and its param-grouping factory.

Importing anything here pulls in torch (the fused kernels are torch.compiled at
import time). Use ``build_muon_optimizer(model, ...)`` to construct the grouped
optimizer for a model.
"""

from __future__ import annotations

from .factory import build_muon_optimizer
from .muon import MuonAdamW

__all__ = ["MuonAdamW", "build_muon_optimizer"]
