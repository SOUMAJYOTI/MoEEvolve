"""Models namespace: config, GPT variants, blocks, and the model registry.

Torch-dependent classes are lazily exported so importing the package for its
config alone stays cheap. Use ``create_model`` / ``build_model`` (registry) or
import ``GPTModel`` / ``HyperGPTModel`` directly.
"""

from __future__ import annotations

from .config import GPTConfig
from .registry import build_model, create_model, list_models, register_model

__all__ = [
    "GPTConfig",
    "GPTModel",
    "HyperGPTModel",
    "TransformerBlock",
    "HyperTransformerBlock",
    "FeedForward",
    "build_ff",
    "build_model",
    "create_model",
    "list_models",
    "register_model",
    "configure_optimizer_param_groups",
]


def __getattr__(name):
    if name == "GPTModel":
        from .gpt import GPTModel
        return GPTModel
    if name == "HyperGPTModel":
        from .hyper_gpt import HyperGPTModel
        return HyperGPTModel
    if name in ("TransformerBlock", "HyperTransformerBlock", "FeedForward", "build_ff"):
        from . import _blocks
        return getattr(_blocks, name)
    if name == "configure_optimizer_param_groups":
        from ._utils import configure_optimizer_param_groups
        return configure_optimizer_param_groups
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
