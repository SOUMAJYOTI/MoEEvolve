from __future__ import annotations
import os
import numpy as np
import torch
from torch.utils.data import Dataset

class MemmapTokenDataset(Dataset):

    def __init__(self, bin_path: str, context_window: int):
        self.bin_path = bin_path
        self.context_window = context_window
        nbytes = os.path.getsize(bin_path)
        self.n_tokens = nbytes // 2
        if self.n_tokens < context_window + 1:
            raise ValueError(f'{bin_path} has {self.n_tokens} tokens, need > {context_window}')
        self._len = (self.n_tokens - 1) // context_window
        self._arr = None

    def _ensure_open(self):
        if self._arr is None:
            self._arr = np.memmap(self.bin_path, dtype=np.uint16, mode='r')

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        self._ensure_open()
        ctx = self.context_window
        start = idx * ctx
        chunk = self._arr[start:start + ctx + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return (x, y)
