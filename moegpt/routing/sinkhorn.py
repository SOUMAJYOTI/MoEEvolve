"""Corrected Sinkhorn routing (sinkhorn_bal) — OT-balanced selection.

Balance the optimal-transport plan for the ACTUAL top-k load. The original
S-BASE sinkhorn normalized expert columns to N/E (a top-1 share) which is off by
a factor of topk for top-k routing, so over-used experts were under-penalized and
starved. Here the column target is topk*N/E (the real balanced per-expert load):
the per-expert column logsumexp acts as a loss-free-style additive bias that, at
the correct scale + low eps + a few iterations, suppresses over-subscribed
experts across ALL rows so the downstream top-k spreads load.

Selection is on the balanced (Sinkhorn) log-plan; the combine weight is a clean
softmax over the ORIGINAL logits at the selected experts (balanced selection,
clean gradient). Structurally balanced -> no Switch aux loss (uses_batch_aux =
False). Applied at BOTH train and eval (verified fix — the earlier "starvation"
was a measurement artifact of bypassing sinkhorn at eval).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .base import RouterStrategy, register_routing


@register_routing("sinkhorn_bal")
class SinkhornBalRouting(RouterStrategy):
    uses_batch_aux = False

    def __init__(self, n_experts, topk, config=None):
        super().__init__(n_experts, topk, config)
        self.iters = getattr(config, "sinkhorn_iters", 4) if config is not None else 4
        self.eps = getattr(config, "sinkhorn_eps", 0.5) if config is not None else 0.5

    def _sinkhorn_bal(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: [N, E] -> balanced log-plan (fp32, log-space). Column target is
        # the CORRECTED topk*N/E (real balanced per-expert load for top-k routing).
        N, E = logits.shape
        logP = logits.float() / self.eps
        log_target = math.log(max(1, self.topk) * N / E)
        for _ in range(self.iters):
            logP = logP - torch.logsumexp(logP, dim=1, keepdim=True)               # rows -> sum 1
            logP = logP - torch.logsumexp(logP, dim=0, keepdim=True) + log_target  # cols -> topk*N/E
        return logP

    def select(self, logits: torch.Tensor, training: bool):
        B, T, E = logits.shape
        # Balance the plan (applied at train AND eval — the verified fix).
        sel = self._sinkhorn_bal(logits.reshape(-1, E)).reshape_as(logits)
        _, indices = torch.topk(sel, k=self.topk, dim=-1)                          # [B,T,K]
        # Combine weight = clean softmax over ORIGINAL logits at the selected experts.
        sel_clean = torch.gather(logits, -1, indices)                              # [B,T,K]
        gating_output = F.softmax(sel_clean, dim=-1)
        return gating_output, indices
