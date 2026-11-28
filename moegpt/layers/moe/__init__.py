from __future__ import annotations
from . import param_count
__all__ = ['param_count', 'MoEBlock', 'Router', 'Expert', 'GroupedExperts', 'convert_modulelist_state_dict']

def __getattr__(name):
    if name == 'MoEBlock':
        from .block import MoEBlock
        return MoEBlock
    if name == 'Router':
        from .router import Router
        return Router
    if name == 'Expert':
        from .expert import Expert
        return Expert
    if name in ('GroupedExperts', 'convert_modulelist_state_dict'):
        from . import ep
        return getattr(ep, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
