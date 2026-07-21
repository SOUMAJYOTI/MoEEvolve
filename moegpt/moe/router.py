"""MoE router: the gate projection + a pluggable routing strategy.

The router owns the gate ``nn.Linear`` (d_model -> n_experts) and delegates the
selection/gating math to a RouterStrategy chosen by ``config.routing_type``
(see moegpt.routing). The default "baseline" strategy is Switch/DeepSeek top-k
selection + softmax-over-selected — identical to the original inline router.

forward returns (gating_output [B,T,K], indices [B,T,K], logits [B,T,E]) so the
MoE block can compute the load-balance aux loss + starved metric from the full
logits, exactly as before.
"""

import torch.nn as nn

from ..routing import build_routing


class Router(nn.Module):
    def __init__(self, d_model, n_experts, topk, config=None):
        super().__init__()
        self.linear = nn.Linear(d_model, n_experts)
        # Tag so init_weights can special-case the gate for the optional
        # zero-router-init trick (config.router_init_std); untagged Linears use
        # the standard N(0, init_std) path.
        self.linear._is_router = True
        self.topk = topk
        self.n_experts = n_experts
        routing_type = getattr(config, "routing_type", "baseline") if config is not None else "baseline"
        self.strategy = build_routing(routing_type, n_experts, topk, config)

    @property
    def uses_batch_aux(self) -> bool:
        """Whether the MoE block should add the Switch batch-wise aux loss."""
        return self.strategy.uses_batch_aux

    def forward(self, inputs):
        # inputs: [B, T, D]
        logits = self.linear(inputs)  # [B, T, E]
        gating_output, indices = self.strategy.select(logits, self.training)
        return gating_output, indices, logits
