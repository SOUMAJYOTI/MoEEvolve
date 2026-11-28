from __future__ import annotations
import torch
from torch.nn import functional as F
from ._quack import quack_cross_entropy

def logit_z_loss(logits: torch.Tensor, weight: float) -> torch.Tensor:
    if weight == 0.0:
        return logits.new_zeros(())
    return weight * torch.logsumexp(logits.float(), dim=-1).square().mean()

def chunked_linear_cross_entropy(hidden, weight, targets, chunk_tokens: int=8192, logit_z_loss_weight: float=0.0, return_parts: bool=False):
    from torch.utils.checkpoint import checkpoint
    n = hidden.shape[0]
    total = None

    def _chunk_loss(h, t):
        logits = F.linear(h, weight).float()
        ce_sum = F.cross_entropy(logits, t, reduction='sum')
        if logit_z_loss_weight:
            z_sum = logit_z_loss_weight * torch.logsumexp(logits, dim=-1).square().sum()
        else:
            z_sum = ce_sum.new_zeros(())
        return torch.stack([ce_sum, z_sum])
    for s in range(0, n, chunk_tokens):
        if torch.is_grad_enabled():
            part = checkpoint(_chunk_loss, hidden[s:s + chunk_tokens], targets[s:s + chunk_tokens], use_reentrant=False)
        else:
            part = _chunk_loss(hidden[s:s + chunk_tokens], targets[s:s + chunk_tokens])
        total = part if total is None else total + part
    (ce_mean, z_mean) = (total[0] / n, total[1] / n)
    if return_parts:
        return (ce_mean, z_mean)
    return ce_mean + z_mean

def custom_cross_entropy(logits, targets):
    if quack_cross_entropy is not None and logits.dtype in (torch.float16, torch.bfloat16) and (logits.size(-1) % 8 == 0):
        try:
            return quack_cross_entropy(logits, targets, reduction='none').mean()
        except Exception:
            pass
    return F.cross_entropy(logits, targets)
