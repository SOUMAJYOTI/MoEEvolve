"""Cross-entropy loss with an optional quack fused fp16/bf16 fast path."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ._quack import quack_cross_entropy


def custom_cross_entropy(logits, targets):
    """Cross-entropy over 2-D logits (M, N) and 1-D int64 targets.

    Routes through quack's fused kernel only for fp16/bf16 and N % 8 == 0
    (bf16 vec-load — pad vocab to 50304). quack 0.3.3's mean/sum backward
    asserts mDLoss.stride[0] == 1, but autograd hands it a 0-stride scalar, so
    we call reduction='none' and reduce in PyTorch (vector dLoss, stride 1).
    reduction='none' itself needs QUACK_CACHE_ENABLED=0 (Dao-AILab/quack#105),
    which train.py sets when PERFORMANT_GPT_USE_QUACK=1. Any exception falls
    back to PyTorch so training never crashes mid-step.
    """
    if (
        quack_cross_entropy is not None
        and logits.dtype in (torch.float16, torch.bfloat16)
        and logits.size(-1) % 8 == 0
    ):
        try:
            return quack_cross_entropy(logits, targets, reduction="none").mean()
        except Exception:
            pass
    return F.cross_entropy(logits, targets)
