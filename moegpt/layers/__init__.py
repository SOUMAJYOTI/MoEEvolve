from __future__ import annotations
__all__ = ['CustomLayerNorm', 'RMSNorm', 'get_norm_layer', 'SwiGLU', 'custom_cross_entropy', 'ManifoldHyperConnection', 'build_attention']

def __getattr__(name):
    if name in ('CustomLayerNorm', 'RMSNorm', 'get_norm_layer'):
        from . import norm
        return getattr(norm, name)
    if name == 'SwiGLU':
        from .swiglu import SwiGLU
        return SwiGLU
    if name == 'custom_cross_entropy':
        from .cross_entropy import custom_cross_entropy
        return custom_cross_entropy
    if name == 'ManifoldHyperConnection':
        from .hyper_connections import ManifoldHyperConnection
        return ManifoldHyperConnection
    if name == 'build_attention':
        from .attention import build_attention
        return build_attention
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
