"""Dynamic Top-p routing (dtopp) — arXiv 2512.13996 (Jin et al., Dec 2025).

Top-p (nucleus) routing: activate the smallest prefix of experts whose cumulative
prob mass reaches p, so confident tokens use fewer experts and ambiguous tokens
recruit more. DTop-p adds (1) a PI-controlled threshold p driving the mean
activated-expert count to a target, and (2) dynamic routing normalization
(z-scored logits, per-layer temperature).

FIXED-TOPK REFRAMING (topk stays a compile-time constant — per-token variable-k
would break Muon stacked-shape grouping + torch.compile static dispatch): keep K
= topk STATIC slots per token and emulate top-p by GATE-ZEROING slots outside the
nucleus (a zeroed slot recombines with weight 0 -> a true no-op "unactivated"
expert in the paper's a_t count). Steps:
  (1) route on z-scored logits (dynamic routing normalization, theta=1);
  (2) select the top-K experts (a superset of any nucleus of size <= K);
  (3) keep a slot iff the cumulative mass BEFORE it was < p (slot 0 always kept
      so >=1 expert fires); renormalize the surviving gates over the nucleus.
The PI threshold's steady state is approximated per-batch: pick the single global
p (over a fixed grid — compile-safe, no data-dependent shapes) whose batch-mean
activated count is closest to the target T ~= 0.6*K. Deterministic in train+eval.

Balanced enough to skip the Switch aux? No — nucleus pruning doesn't guarantee
balance, so this keeps the batch aux loss (uses_batch_aux = True) like baseline.
"""

from __future__ import annotations

import torch

from .base import RouterStrategy, register_routing


@register_routing("dynamic_top_p")
class DynamicTopPRouting(RouterStrategy):
    uses_batch_aux = True

    def __init__(self, n_experts, topk, config=None):
        super().__init__(n_experts, topk, config)
        # Target average activated experts per token. Must be < K for the nucleus
        # to prune (T==K keeps every slot -> reduces to top-k). ~60% of the slots.
        self.target = max(1.0, round(0.6 * topk))
        self.grid = 33  # fixed candidate-threshold count (compile-safe)

    def select(self, logits: torch.Tensor, training: bool):
        B, T, E = logits.shape
        K = self.topk
        N = B * T
        # (1) Dynamic Routing Normalization (Eq.7), theta := 1 (pure z-score).
        z = logits.float()
        mu = z.mean(dim=-1, keepdim=True)
        sigma = z.std(dim=-1, keepdim=True) + 1e-5
        probs = ((z - mu) / sigma).softmax(dim=-1)                     # [B,T,E]
        # (2) fixed-K superset: top-K experts by prob, sorted descending.
        g_sel, indices = torch.topk(probs, K, dim=-1)                  # [B,T,K]
        indices = indices.to(torch.int64)
        # exclusive prefix sum: cumulative mass BEFORE each sorted slot.
        cumprev = g_sel.cumsum(dim=-1) - g_sel                         # [B,T,K]
        # (3) approximate the PI threshold p as the batch fixed point: the global p
        # whose mean activated count (#slots with cumprev < p) is closest to target.
        with torch.no_grad():
            cp = cumprev.reshape(N, K)
            cands = torch.linspace(0.0, 1.0, self.grid, device=logits.device)  # [G]
            counts = (cp.unsqueeze(0) < cands.view(self.grid, 1, 1)).float().sum(dim=-1)  # [G,N]
            mean_cnt = counts.mean(dim=1)                              # [G]
            p = cands[torch.argmin((mean_cnt - self.target).abs())].reshape(1, 1, 1)
        # nucleus mask within the K slots; slot 0 always kept (>=1 active expert).
        keep = cumprev < p                                            # [B,T,K]
        keep = keep.clone()
        keep[..., 0] = True
        gate = g_sel * keep.to(g_sel.dtype)                           # zero post-nucleus slots
        gating_output = gate / (gate.sum(dim=-1, keepdim=True) + 1e-9)
        return gating_output.to(logits.dtype), indices
