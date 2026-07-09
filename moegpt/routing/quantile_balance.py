"""Quantile-Balance routing (qbal) — Su Jianlin, kexue.fm/archives/11619.

A hyperparameter-free Loss-Free variant. Load balancing is posed as an optimal
assignment LP (each of m tokens picks k experts, each expert hit exactly m*k/n
times, maximizing total router score). The Lagrangian collapses to: token i
selects Top-k(s_i - beta), where beta is a per-EXPERT bias found by ALTERNATING
QUANTILES:
    alpha <- quantile(s - beta, 1 - k/n, axis=expert)   # per-token slack
    beta  <- quantile(s - alpha, 1 - k/n, axis=token)   # per-expert bias
(the 1-k/n quantile is exactly the (k+1)-th of n.) Like Loss-Free/DeepSeek, beta
ONLY reorders the top-k; the combine weight is the RAW router prob at the
selected experts, so beta injects no gradient and no train/infer mismatch.

CAUSALITY (blog "small trap"): select with the OLD beta first, THEN update beta
from this batch. We keep a persistent per-expert beta buffer, select with it,
then run one alternating-quantile step from the current batch to refresh it —
the faithful low-variance form (vs recomputing from beta=0 each step).
Structurally balanced -> no Switch aux (uses_batch_aux=False).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import RouterStrategy, register_routing


@register_routing("quantile_balance")
class QuantileBalanceRouting(RouterStrategy):
    uses_batch_aux = False

    def __init__(self, n_experts, topk, config=None):
        super().__init__(n_experts, topk, config)
        # Persistent per-expert bias beta (buffer, no grad), carried across steps.
        self.register_buffer("beta", torch.zeros(n_experts, dtype=torch.float32))
        self.q = 1.0 - topk / n_experts               # the 1 - k/n quantile

    def _quantile_step(self, s: torch.Tensor) -> torch.Tensor:
        # s: [N, E] score matrix. One alternating-quantile step -> new beta [E].
        alpha = torch.quantile(s - self.beta.view(1, -1), self.q, dim=1, keepdim=True)  # [N,1]
        return torch.quantile(s - alpha, self.q, dim=0)                                 # [E]

    def select(self, logits: torch.Tensor, training: bool):
        B, T, E = logits.shape
        s = logits.float()
        # CAUSAL: select with the OLD beta first (bias reorders the top-k only).
        adj = s - self.beta.view(1, 1, E)                                     # [B,T,E]
        indices = torch.topk(adj, self.topk, dim=-1).indices.to(torch.int64)  # [B,T,K]
        # Combine gate = RAW router probs at the selected experts (bias not in gate).
        probs = F.softmax(s, dim=-1)
        gathered = torch.gather(probs, -1, indices)                           # [B,T,K]
        gating_output = gathered / (gathered.sum(dim=-1, keepdim=True) + 1e-9)
        # THEN refresh beta from THIS batch (train only; no leakage — selection
        # above used the pre-update beta). copy_ in place to preserve the
        # registered-buffer identity (device/dtype stable; DDP-buffer safe).
        if training:
            with torch.no_grad():
                self.beta.copy_(self._quantile_step(s.reshape(B * T, E)))
        return gating_output.to(logits.dtype), indices
