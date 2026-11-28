from __future__ import annotations
import os
_USE_QUACK = os.environ.get('PERFORMANT_GPT_USE_QUACK', '0') == '1'
_USE_QUACK_RMSNORM = _USE_QUACK and os.environ.get('PERFORMANT_GPT_USE_QUACK_RMSNORM', '0') == '1'
_USE_QUACK_CE = _USE_QUACK and os.environ.get('PERFORMANT_GPT_USE_QUACK_CE', '0') == '1'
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
except Exception:
    quack_rmsnorm = None
    quack_cross_entropy = None
    _USE_QUACK = False
