"""Reusable neural-network building blocks (timm-style ``layers`` namespace).

Norms, SwiGLU, cross-entropy, hyper-connections, and the attention family.
Import submodules directly (they require torch) to keep the package top-level
import torch-free where possible.
"""

from __future__ import annotations

from .attention import build_attention
from .cross_entropy import custom_cross_entropy
from .hyper_connections import HyperNetwork
from .norm import CustomLayerNorm, RMSNorm, get_norm_layer
from .swiglu import SwiGLU

__all__ = [
    "CustomLayerNorm",
    "RMSNorm",
    "get_norm_layer",
    "SwiGLU",
    "custom_cross_entropy",
    "HyperNetwork",
    "build_attention",
]
