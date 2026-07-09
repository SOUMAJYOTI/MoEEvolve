"""Optional quack kernels (Dao-AI Lab/quack) — shared detection/gating.

quack provides hand-tuned CUDA kernels for RMSNorm and cross-entropy that beat
the stock PyTorch implementations on memory-bound shapes. They are entirely
optional — import-gated, activated only when ``PERFORMANT_GPT_USE_QUACK=1`` and
the input dtype is fp16/bf16 (the kernels' supported regime).

Hardware constraints (per quack README):
  - Hopper (H100, SM 9.0), Blackwell (B200/B300, SM 10), or RTX 50 only.
    Ampere (A100/A10G, SM 8.x) is NOT supported.
  - CUDA toolkit 12.9+, Python 3.12.

When any prerequisite is missing the RMSNorm / cross-entropy wrappers fall
through to PyTorch's stock implementation, so the codebase runs unchanged.

NOTE: the ``PERFORMANT_GPT_*`` env-var names are a deployment contract (the
launch YAMLs and monitoring skills set them). They are intentionally preserved
across the moegpt rename; the config unification in a later step subsumes them.
"""

from __future__ import annotations

import os

_USE_QUACK = os.environ.get("PERFORMANT_GPT_USE_QUACK", "0") == "1"
# Per-kernel opt-ins. Both rmsnorm and cross_entropy in quack 0.3.3 fail on the
# backward path on this B200 / torch 2.7 stack:
#   - rmsnorm._rmsnorm_bwd   -> cudaErrorInvalidDeviceFunction
#   - cross_entropy backward -> mDLoss.stride[0] mismatch (autograd scalar
#                               broadcast vs kernel expectation)
# Forward of both works. Default both OFF so PERFORMANT_GPT_USE_QUACK=1 alone is
# safe to set on this stack — the user has to explicitly opt in to either kernel
# with PERFORMANT_GPT_USE_QUACK_RMSNORM=1 / _USE_QUACK_CE=1 (forward-only path).
_USE_QUACK_RMSNORM = (
    _USE_QUACK and os.environ.get("PERFORMANT_GPT_USE_QUACK_RMSNORM", "0") == "1"
)
_USE_QUACK_CE = (
    _USE_QUACK and os.environ.get("PERFORMANT_GPT_USE_QUACK_CE", "0") == "1"
)
try:
    if _USE_QUACK:
        if _USE_QUACK_RMSNORM:
            from quack import rmsnorm as quack_rmsnorm
        else:
            quack_rmsnorm = None
        if _USE_QUACK_CE:
            from quack import cross_entropy as quack_cross_entropy
        else:
            quack_cross_entropy = None
    else:
        quack_rmsnorm = None
        quack_cross_entropy = None
except Exception:  # ImportError on missing pkg, RuntimeError on unsupported GPU
    quack_rmsnorm = None
    quack_cross_entropy = None
    _USE_QUACK = False
