from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from .base import RouterStrategy, register_routing

@register_routing('sinkhorn_bal')
class SinkhornBalRouting(RouterStrategy):
    uses_batch_aux = False

    def __init__(self, n_experts, topk, config=None):
        super().__init__(n_experts, topk, config)
        self.iters = getattr(config, 'sinkhorn_iters', 4) if config is not None else 4
        self.eps = getattr(config, 'sinkhorn_eps', 0.5) if config is not None else 0.5

    def _sinkhorn_bal(self, logits: torch.Tensor) -> torch.Tensor:
        (N, E) = logits.shape
        logP = logits.float() / self.eps
        log_target = math.log(max(1, self.topk) * N / E)
        for _ in range(self.iters):
            logP = logP - torch.logsumexp(logP, dim=1, keepdim=True)
            logP = logP - torch.logsumexp(logP, dim=0, keepdim=True) + log_target
        return logP

    def select(self, logits: torch.Tensor, training: bool):
        (B, T, E) = logits.shape
        sel = self._sinkhorn_bal(logits.reshape(-1, E)).reshape_as(logits)
        (_, indices) = torch.topk(sel, k=self.topk, dim=-1)
        sel_clean = torch.gather(logits, -1, indices)
        gating_output = F.softmax(sel_clean, dim=-1)
        return (gating_output, indices)
