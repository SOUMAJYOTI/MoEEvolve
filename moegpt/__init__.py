"""moegpt — a from-scratch granular Mixture-of-Experts GPT, organized timm-style.

Namespaces
----------
``moegpt.models``   GPTConfig, GPTModel / HyperGPTModel, blocks, and a model
                    registry (``create_model`` / ``build_model``).
``moegpt.layers``   Reusable blocks: norms, SwiGLU, cross-entropy, attention
                    (softmax / gated / gated+RoPE / MLA), hyper-connections.
``moegpt.moe``      MoE router / expert / block + the torch-free ``param_count``
                    analytic parameter calculator.
``moegpt.optim``    The fused MuonAdamW optimizer + ``build_muon_optimizer``.
``moegpt.data``     GPT-2 tokenizer, memmap token dataset, distributed loader.
``moegpt.utils``    Distributed helpers + the MoE-aware ``PerfTracker``.

Configuration is the dispatch table: almost every architectural choice is a
field on ``GPTConfig`` and the builders branch on it (no factory files). The
settled geometry (d768 / L12 / 192 routed top-4 / 1 coarse shared / tied) is
1,336,756,032 total / 117M active / 91.2% sparse.

Top-level import is torch-free (``GPTConfig`` and ``param_count`` can be used
for geometry planning without torch); torch-dependent names load lazily.
"""

from __future__ import annotations

from .models.config import GPTConfig
from .moe import param_count

__all__ = [
    "GPTConfig",
    "param_count",
    "GPTModel",
    "HyperGPTModel",
    "create_model",
    "build_model",
    "build_muon_optimizer",
    "GPT2Tokenizer",
    "PerfTracker",
]


def __getattr__(name):
    if name in ("GPTModel", "HyperGPTModel", "create_model", "build_model"):
        from . import models
        return getattr(models, name)
    if name == "build_muon_optimizer":
        from .optim import build_muon_optimizer
        return build_muon_optimizer
    if name == "GPT2Tokenizer":
        from .data.tokenizer import GPT2Tokenizer
        return GPT2Tokenizer
    if name == "PerfTracker":
        from .utils.perf import PerfTracker
        return PerfTracker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
