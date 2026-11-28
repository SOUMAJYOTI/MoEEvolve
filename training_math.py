import torch
import torch.distributed as dist

def _ep_clip_grad_norm_(parameters, max_norm):
    params = [p for p in parameters if p.grad is not None]
    if not (dist.is_available() and dist.is_initialized()) or not any((getattr(p, '_ep_local', False) for p in params)):
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    rep = [p for p in params if not getattr(p, '_ep_local', False)]
    loc = [p for p in params if getattr(p, '_ep_local', False)]
    rep_sq = torch.stack([p.grad.detach().float().norm() for p in rep]).square().sum() if rep else torch.zeros((), device=params[0].grad.device)
    loc_sq = torch.stack([p.grad.detach().float().norm() for p in loc]).square().sum() if loc else torch.zeros((), device=params[0].grad.device)
    dist.all_reduce(loc_sq, op=dist.ReduceOp.SUM)
    total = torch.sqrt(rep_sq + loc_sq)
    if max_norm != float('inf'):
        coef = (max_norm / (total + 1e-06)).clamp(max=1.0)
        for p in params:
            p.grad.detach().mul_(coef.to(p.grad.dtype))
    return total
