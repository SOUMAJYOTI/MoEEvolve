from __future__ import annotations
import math
from typing import Dict, List, Optional
import torch
import torch.distributed as dist

def _dist_on() -> bool:
    return dist.is_available() and dist.is_initialized()

def _reduce_sum(t: torch.Tensor) -> torch.Tensor:
    if _dist_on():
        t = t.clone()
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t

def to_global(local: torch.Tensor, n_global: int, ep_rank: int, n_local: int, *, dp_identical: bool) -> torch.Tensor:
    local = local.float()
    if local.numel() == n_global:
        return local if dp_identical else _reduce_sum(local)
    full = local.new_zeros(n_global)
    full[ep_rank * n_local:(ep_rank + 1) * n_local] = local
    return _reduce_sum(full)

class ExposureState:

    def __init__(self, n_experts: int, never_window: int=50, starved_threshold: float=0.05):
        self.n_experts = n_experts
        self.never_window = never_window
        self.starved_threshold = starved_threshold
        self.selected: Optional[torch.Tensor] = None
        self.dispatched: Optional[torch.Tensor] = None
        self.zero_streak: Optional[torch.Tensor] = None

    @torch.no_grad()
    def end_step(self, selected_accum: torch.Tensor, dispatched_accum: Optional[torch.Tensor]) -> torch.Tensor:
        sel = _reduce_sum(selected_accum.float())
        dsp = _reduce_sum(dispatched_accum.float()) if dispatched_accum is not None else sel.clone()
        (self.selected, self.dispatched) = (sel, dsp)
        if self.zero_streak is None or self.zero_streak.device != sel.device or self.zero_streak.numel() != sel.numel():
            self.zero_streak = torch.zeros_like(sel)
        self.zero_streak = torch.where(sel > 0, torch.zeros_like(sel), self.zero_streak + 1)
        return sel

    @torch.no_grad()
    def summary(self) -> Dict[str, float]:
        if self.selected is None:
            return {}
        (sel, dsp) = (self.selected, self.dispatched)
        total = float(sel.sum().item())
        E = sel.numel()
        uniform = total / E if E else 0.0
        if total > 0 and E > 1:
            p = sel / total
            nz = p[p > 0]
            ent = float(-(nz * nz.log()).sum().item()) / math.log(E)
            min_frac = float((sel.min() / uniform).item())
            max_ratio = float((sel.max() / uniform).item())
        else:
            ent = min_frac = max_ratio = 0.0
        return {'exposure_starved': float((sel < self.starved_threshold * uniform).sum().item()), 'exposure_min_frac': min_frac, 'exposure_max_ratio': max_ratio, 'exposure_entropy': ent, 'exposure_dropped_frac': float(1.0 - dsp.sum().item() / max(total, 1.0)), f'never_selected_{self.never_window}': float((self.zero_streak >= self.never_window).sum().item()), 'exposure_tokens': total}

@torch.no_grad()
def per_expert_output_rms(expert_outs: torch.Tensor, keep_mask: torch.Tensor, n_experts_global: int, ep_rank: int=0) -> torch.Tensor:
    e_local = expert_outs.shape[0]
    sq = expert_outs.norm(dim=-1).float().pow(2) / float(expert_outs.shape[-1])
    sq_sum = (sq * keep_mask.float()).sum(dim=1)
    cnt = keep_mask.float().sum(dim=1)
    sq_g = to_global(sq_sum, n_experts_global, ep_rank, e_local, dp_identical=False)
    cnt_g = to_global(cnt, n_experts_global, ep_rank, e_local, dp_identical=False)
    return (sq_g / cnt_g.clamp(min=1.0)).sqrt()

def per_expert_output_rms_rows(out_rows: torch.Tensor, e_idx: torch.Tensor, counts: torch.Tensor, n_experts_global: int, ep_rank: int=0) -> torch.Tensor:
    e_local = int(counts.numel())
    sq = out_rows.norm(dim=-1).float().pow(2) / float(out_rows.shape[-1])
    sq_sum = torch.zeros(e_local, device=out_rows.device, dtype=torch.float32).index_add_(0, e_idx, sq)
    cnt = counts.float()
    sq_g = to_global(sq_sum, n_experts_global, ep_rank, e_local, dp_identical=False)
    cnt_g = to_global(cnt, n_experts_global, ep_rank, e_local, dp_identical=False)
    return (sq_g / cnt_g.clamp(min=1.0)).sqrt()

def vector_summary(prefix: str, v: torch.Tensor) -> Dict[str, float]:
    if v is None or v.numel() == 0:
        return {}
    vf = v.float()
    return {f'{prefix}_min': float(vf.min()), f'{prefix}_med': float(vf.median()), f'{prefix}_max': float(vf.max())}
