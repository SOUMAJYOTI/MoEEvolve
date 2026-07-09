"""Data namespace: tokenizer, memmap dataset, distributed loader."""

from __future__ import annotations

__all__ = ["GPT2Tokenizer", "MemmapTokenDataset", "create_distributed_dataloader"]


def __getattr__(name):
    if name == "GPT2Tokenizer":
        from .tokenizer import GPT2Tokenizer
        return GPT2Tokenizer
    if name == "MemmapTokenDataset":
        from .dataset import MemmapTokenDataset
        return MemmapTokenDataset
    if name == "create_distributed_dataloader":
        from .loader import create_distributed_dataloader
        return create_distributed_dataloader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
