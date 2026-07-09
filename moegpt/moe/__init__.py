"""Mixture-of-Experts components: router, expert, block, and the param counter.

``param_count`` is torch-free (safe to import for geometry planning). The block/
router/expert modules require torch — import them directly.
"""

from __future__ import annotations

from . import param_count

__all__ = [
    "param_count", "MoEBlock", "Router", "Expert",
    "GroupedExperts", "build_dispatcher", "grouped_enabled", "ep_enabled",
]


def __getattr__(name):
    # Lazy torch-dependent exports so `import moegpt.moe` (for param_count) does
    # not require torch.
    if name == "MoEBlock":
        from .block import MoEBlock
        return MoEBlock
    if name == "Router":
        from .router import Router
        return Router
    if name == "Expert":
        from .expert import Expert
        return Expert
    if name in ("GroupedExperts", "build_dispatcher", "grouped_enabled", "ep_enabled"):
        from . import ep
        return getattr(ep, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
