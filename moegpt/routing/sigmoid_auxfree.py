"""Sigmoid aux-free routing (DeepSeek-V3 §6.6 / OLMoE loss-free balancing).

Selection is on ``sigmoid(logits) + bias`` where ``bias`` is a NON-trainable
per-expert buffer nudged once per optimizer step toward balance (loss-free — no
gradient, so no train/infer mismatch). The combine weight is the CLEAN sigmoid
at the selected experts, renormalized over the selected k (bias steers ordering
only). Structurally balanced by the controller, so the Switch batch aux loss is
dropped (uses_batch_aux = False).

The controller (update): once per optimizer step, raise the bias of under-loaded
experts and lower over-loaded ones. offset = mean(load) - load; RMS-normalize;
bias += update_rate * update; re-center to zero mean (DeepSeek-V3 bias_centering).

z-loss note (this repo, 2026-07-03): on the independent-sigmoid gate the softmax
logsumexp z-loss WORSENS starvation (z1e-3/1e-2 catastrophic, even 1e-4 non-zero
-starving), so it is left OFF here — unlike the softmax routers which keep 1e-4.
"""

from __future__ import annotations

import torch

from .base import RouterStrategy, register_routing


@register_routing("sigmoid_auxfree")
class SigmoidAuxFreeRouting(RouterStrategy):
    # Loss-free controller keeps balance; no Switch BATCH aux loss. But keep a
    # light SEQUENCE-level aux (§6.6) as a belt-and-suspenders balance floor
    # alongside the bias controller (matches the deployed trainer).
    uses_batch_aux = False
    uses_seq_aux = True

    def __init__(self, n_experts, topk, config=None):
        super().__init__(n_experts, topk, config)
        # Per-expert selection bias — a fp32 buffer (not a Parameter: no grad).
        self.register_buffer("bias", torch.zeros(n_experts, dtype=torch.float32))
        self.update_rate = getattr(config, "moe_bias_update_rate", 0.0) if config is not None else 0.0

    def select(self, logits: torch.Tensor, training: bool):
        # Independent per-expert affinity in [0,1]; NOT a distribution.
        s_clean = torch.sigmoid(logits)                                   # [B,T,E]
        # Bias steers SELECTION only (loss-free): pick top-k of sigmoid + bias.
        sel_scores = s_clean + self.bias.to(logits.dtype)
        _, indices = torch.topk(sel_scores, k=self.topk, dim=-1)          # [B,T,K]
        # Combine weight = CLEAN sigmoid at the selected experts, renormed over k
        # (DeepSeek-V3 compute_routing_scores for topk>1). No bias in the gate.
        sel_clean = torch.gather(s_clean, -1, indices)                    # [B,T,K]
        gating_output = sel_clean / (sel_clean.sum(dim=-1, keepdim=True) + 1e-20)
        return gating_output, indices

    @torch.no_grad()
    def update(self, tok_per_expert: torch.Tensor) -> None:
        """Loss-free bias controller — call once per optimizer step with the
        full-batch per-expert token counts. No-op when update_rate == 0."""
        if self.update_rate <= 0.0 or tok_per_expert is None:
            return
        c = tok_per_expert.float()
        offset = c.mean() - c                          # +ve => under-loaded => raise bias
        rms = torch.sqrt(torch.mean(offset ** 2) + 1e-8)
        update = offset / rms                          # RMS-normalized (DeepSeek-V3 §6.6)
        self.bias += self.update_rate * update
        self.bias -= self.bias.mean()                  # re-center to zero mean
