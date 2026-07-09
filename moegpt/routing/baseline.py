"""Baseline routing: Switch/DeepSeek top-k selection + softmax-over-selected gate.

The control strategy. Select the top-k experts by raw logit, gate with a softmax
over the selected logits. MoEBlock adds the standard Switch batch-wise
load-balance aux loss (uses_batch_aux = True). Behavior-identical to the
original inline Router.forward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import RouterStrategy, register_routing


@register_routing("baseline")
class BaselineRouting(RouterStrategy):
    uses_batch_aux = True

    def select(self, logits: torch.Tensor, training: bool):
        # logits: [B, T, E] -> top-k selection, softmax over the selected logits.
        topk_logits, indices = torch.topk(logits, k=self.topk, dim=-1)  # [B,T,K]
        gating_output = F.softmax(topk_logits, dim=-1)                  # [B,T,K]
        return gating_output, indices
