import torch
import torch.nn as nn
import torch.nn.functional as F
from ...routing import build_routing

class Router(nn.Module):

    def __init__(self, d_model, n_experts, topk, config=None):
        super().__init__()
        self.n_null = int(getattr(config, 'null_experts', 0) or 0) if config is not None else 0
        self.linear = nn.Linear(d_model, n_experts + (1 if self.n_null > 0 else 0))
        self.linear._is_router = True
        self.topk = topk
        self.n_experts = n_experts
        self.row_norm = getattr(config, 'router_row_norm', None) if config is not None else None
        self.fp32 = bool(getattr(config, 'router_fp32', False)) if config is not None else False
        routing_type = getattr(config, 'routing_type', 'baseline') if config is not None else 'baseline'
        self.strategy = build_routing(routing_type, n_experts, topk, config)
        self.combine_rule = getattr(config, 'combine_rule', None) if config is not None else None
        if self.combine_rule is not None and self.n_null > 0:
            raise ValueError('combine_rule cannot be combined with null experts')

    @property
    def uses_batch_aux(self) -> bool:
        return self.strategy.uses_batch_aux

    def forward(self, inputs):
        if not self.fp32:
            return self._route(inputs)
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            return self._route(inputs.float())

    def _route(self, inputs):
        if self.row_norm is not None:
            w = self.linear.weight
            w = w * (float(self.row_norm) / w.norm(dim=1, keepdim=True).clamp(min=1e-06))
            logits = F.linear(inputs, w, self.linear.bias)
        else:
            logits = self.linear(inputs)
        if getattr(self.strategy, 'wants_inputs', False):
            (gating_output, indices) = self.strategy.select(logits, self.training, inputs=inputs)
        else:
            (gating_output, indices) = self.strategy.select(logits, self.training)
        if self.combine_rule is not None:
            sel = torch.gather(logits, -1, indices).float()
            if self.combine_rule == 'softmax':
                gating_output = F.softmax(sel, dim=-1)
            elif self.combine_rule == 'sigmoid_norm':
                s = torch.sigmoid(sel)
                gating_output = s / (s.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                raise ValueError(f'unknown combine_rule {self.combine_rule!r}')
            gating_output = gating_output.to(logits.dtype)
        return (gating_output, indices, logits)
