"""MemmapTokenDataset: fork-safe dataset over a flat uint16 .bin token stream."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import Dataset


class MemmapTokenDataset(Dataset):
    """Dataset over a flat uint16 .bin token stream, backed by np.memmap.

    The 40GB+ token file is shared across all DDP ranks (and DataLoader workers)
    via the OS page cache: every process maps the same file read-only, so
    physical RAM holds roughly one copy, not world_size copies.

    Fork-safety: a np.memmap object does not survive pickling across a
    DataLoader-worker / DDP fork cleanly, so __init__ stores only the path +
    token count. The actual memmap is opened lazily on first __getitem__ in
    whichever process touches it. Each item is a non-overlapping context_window
    window; target y is the same window shifted by one token.
    """

    def __init__(self, bin_path: str, context_window: int):
        self.bin_path = bin_path
        self.context_window = context_window
        # Determine token count from file size without holding the mmap open.
        nbytes = os.path.getsize(bin_path)
        self.n_tokens = nbytes // 2  # uint16 -> 2 bytes/token
        if self.n_tokens < context_window + 1:
            raise ValueError(
                f"{bin_path} has {self.n_tokens} tokens, need > {context_window}"
            )
        # Non-overlapping windows; need 1 extra token for the shifted target,
        # so the last window must satisfy start + ctx + 1 <= n_tokens.
        self._len = (self.n_tokens - 1) // context_window
        self._arr = None  # opened lazily, per-process

    def _ensure_open(self):
        if self._arr is None:
            self._arr = np.memmap(self.bin_path, dtype=np.uint16, mode="r")

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        self._ensure_open()
        ctx = self.context_window
        start = idx * ctx
        # Copy to int64 (astype copies out of the mmap; source pages stay shared).
        chunk = self._arr[start : start + ctx + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
