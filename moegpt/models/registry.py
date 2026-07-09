"""Model registry + ``create_model`` (timm-style).

Register model builders with ``@register_model`` and instantiate by name via
``create_model(name, config)``. The default ``"gpt"`` builder mirrors the
original dispatch: HyperGPTModel when ``hc_branches`` is set, else GPTModel.
"""

from __future__ import annotations

from typing import Callable, Dict

from .config import GPTConfig

_MODEL_REGISTRY: Dict[str, Callable] = {}


def register_model(name: str):
    """Decorator registering a builder ``fn(config) -> nn.Module`` under ``name``."""
    def deco(fn: Callable) -> Callable:
        if name in _MODEL_REGISTRY:
            raise ValueError(f"model {name!r} already registered")
        _MODEL_REGISTRY[name] = fn
        return fn
    return deco


def list_models():
    return sorted(_MODEL_REGISTRY)


def create_model(name: str, config: GPTConfig):
    """Instantiate a registered model by name."""
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"unknown model {name!r}; registered: {list_models()}")
    return _MODEL_REGISTRY[name](config)


def build_model(config: GPTConfig):
    """Build the model implied by config (the original dispatch rule).

    HyperGPTModel when config.hc_branches is set, otherwise GPTModel. This is
    the entry point train.py uses; it doesn't require choosing a registry name.
    """
    from .gpt import GPTModel
    from .hyper_gpt import HyperGPTModel

    return HyperGPTModel(config) if config.hc_branches is not None else GPTModel(config)


@register_model("gpt")
def _gpt(config: GPTConfig):
    return build_model(config)
