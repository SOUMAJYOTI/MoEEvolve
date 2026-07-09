"""Utilities: distributed helpers and the MoE-aware PerfTracker."""

from __future__ import annotations

from .dist import (
    cleanup_distributed,
    format_parameter_count,
    is_main_process,
    setup_distributed,
)

__all__ = [
    "setup_distributed",
    "cleanup_distributed",
    "is_main_process",
    "format_parameter_count",
    "PerfTracker",
]


def __getattr__(name):
    if name == "PerfTracker":
        from .perf import PerfTracker
        return PerfTracker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
