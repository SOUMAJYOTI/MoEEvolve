from __future__ import annotations
from typing import Callable, Dict
from .config import GPTConfig
_MODEL_REGISTRY: Dict[str, Callable] = {}

def register_model(name: str):

    def deco(fn: Callable) -> Callable:
        if name in _MODEL_REGISTRY:
            raise ValueError(f'model {name!r} already registered')
        _MODEL_REGISTRY[name] = fn
        return fn
    return deco

def list_models():
    return sorted(_MODEL_REGISTRY)

def create_model(name: str, config: GPTConfig):
    if name not in _MODEL_REGISTRY:
        raise ValueError(f'unknown model {name!r}; registered: {list_models()}')
    return _MODEL_REGISTRY[name](config)

def build_model(config: GPTConfig):
    from .gpt import GPTModel
    from .hyper_gpt import HyperGPTModel
    return HyperGPTModel(config) if config.hc_branches is not None else GPTModel(config)

@register_model('gpt')
def _gpt(config: GPTConfig):
    return build_model(config)
