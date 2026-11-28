from __future__ import annotations
import math
import os
import torch
from torch import nn
MARIN_ADAMW_DEFAULTS = {'lr': 0.0006, 'weight_decay': 0.1, 'betas': (0.9, 0.95), 'eps': 1e-08}
MARIN_SCHEDULE_DEFAULTS = {'warmup': 0.01, 'lr_schedule': 'cosine', 'min_lr_ratio': 0.1, 'max_grad_norm': 1.0}

class TrackedAdamW(torch.optim.AdamW):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._capture_update = False
        self.last_update = {}
        self.last_update_rms = None
        self.last_update_ratio = None

    def enable_update_capture(self):
        self._capture_update = True

    @torch.no_grad()
    def step(self, closure=None):
        capture = self._capture_update
        self._capture_update = False
        self.last_update = {}
        self.last_update_rms = None
        self.last_update_ratio = None
        if not capture:
            return super().step(closure=closure)
        params = [p for group in self.param_groups for p in group['params'] if p.grad is not None]
        before = [p.detach().clone() for p in params]
        loss = super().step(closure=closure)
        after = [p.detach() for p in params]
        deltas = torch._foreach_sub(after, before)
        d_norms = torch.stack(torch._foreach_norm(deltas))
        w_norms = torch.stack(torch._foreach_norm(after))
        packed = torch.stack((d_norms, w_norms), dim=1).double().cpu().tolist()
        total_d2 = total_w2 = 0.0
        total_n = 0
        for (p, (d_norm, w_norm)) in zip(params, packed):
            n = p.numel()
            root_n = math.sqrt(n) if n else 1.0
            self.last_update[id(p)] = (d_norm / root_n, w_norm / root_n)
            total_d2 += d_norm * d_norm
            total_w2 += w_norm * w_norm
            total_n += n
        if total_n:
            self.last_update_rms = math.sqrt(total_d2 / total_n)
            weight_rms = math.sqrt(total_w2 / total_n)
            self.last_update_ratio = self.last_update_rms / weight_rms if weight_rms > 0 else None
        return loss

def _is_mhc_parameter(name: str) -> bool:
    return '.hc_attn.' in name or '.hc_ff.' in name or name.startswith('hc_head.')

def _is_router_parameter(name: str) -> bool:
    return '.router.' in name

def _is_routed_expert_parameter(name: str) -> bool:
    return ('.grouped.' in name or '.experts.' in name) and 'shared_experts' not in name

def _router_numerics(router_betas, router_eps) -> dict:
    out = {}
    if router_betas is not None:
        out['betas'] = tuple((float(b) for b in router_betas))
    if router_eps is not None:
        out['eps'] = float(router_eps)
    return out

def _base_width_fan_in_groups(model, groups):
    unify = os.environ.get('MOEEVOLVE_UNIFY_OUTPROJ_LR', '0') == '1' and any((getattr(b, 'rp', None) is not None and (getattr(b.rp, 'normalizes_branch', False) or hasattr(b.rp, '_out_norm')) for b in getattr(model, 'blocks', [])))
    result = []
    for group in groups:
        parts = {}
        for p in group['params']:
            div = float(getattr(p, '_mup_lr_div', 1.0))
            if unify and getattr(p, '_is_attn_out_weight', False):
                div = 1.0
            parts.setdefault(div, []).append(p)
        if set(parts) <= {1.0}:
            result.append(group)
            continue
        for (div, params) in parts.items():
            split = {**group, 'params': params}
            if div != 1.0:
                split['group_name'] = f"{group.get('group_name', 'base_decay')}_expand{div:g}"
                if 'lr' in split:
                    split['lr'] /= div
                else:
                    split['lr_mult'] = 1.0 / div
            result.append(split)
    return result

def configure_adamw_param_groups(model: nn.Module, weight_decay: float, *, mhc_lr: float | None=None, expert_lr: float | None=None, router_lr: float | None=None, hidden_lr_mult: float | None=None, expert_weight_decay: float | None=None, router_weight_decay: float | None=None, router_betas: tuple | None=None, router_eps: float | None=None):
    if hidden_lr_mult == 1.0:
        groups = configure_adamw_param_groups(model, weight_decay, mhc_lr=mhc_lr, expert_lr=expert_lr, router_lr=router_lr, hidden_lr_mult=None, expert_weight_decay=expert_weight_decay, router_weight_decay=router_weight_decay, router_betas=router_betas, router_eps=router_eps)
        return _base_width_fan_in_groups(model, groups)
    embedding_param_ids = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            embedding_param_ids.update((id(p) for p in module.parameters(recurse=False)))
    (decay, no_decay) = ([], [])
    (mhc_decay, mhc_no_decay) = ([], [])
    fam = {'expert': ([], []), 'router': ([], [])}
    for (name, p) in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = id(p) in embedding_param_ids or name.endswith('pos_emb') or name.endswith('bias') or (p.dim() < 2) or getattr(p, '_no_weight_decay', False)
        if mhc_lr is not None and _is_mhc_parameter(name):
            (mhc_no_decay if no_wd else mhc_decay).append(p)
        elif (expert_lr is not None or expert_weight_decay is not None) and _is_routed_expert_parameter(name):
            fam['expert'][1 if no_wd else 0].append(p)
        elif (router_lr is not None or router_weight_decay is not None or router_betas is not None or (router_eps is not None)) and _is_router_parameter(name):
            fam['router'][1 if no_wd else 0].append(p)
        elif no_wd:
            no_decay.append(p)
        else:
            decay.append(p)
    if hidden_lr_mult is not None and hidden_lr_mult != 1.0:
        if mhc_lr is not None or expert_lr is not None:
            raise ValueError('hidden_lr_mult cannot be combined with mhc_lr / expert_lr')
        router = [p for (n, p) in model.named_parameters() if p.requires_grad and _is_router_parameter(n) and (p.dim() >= 2)]
        router_nd = [p for (n, p) in model.named_parameters() if p.requires_grad and _is_router_parameter(n) and (p.dim() < 2)]
        router_ids = {id(p) for p in router} | {id(p) for p in router_nd}
        no_decay_clean = [p for p in no_decay if id(p) not in router_ids]
        unify_outproj_lr = os.environ.get('MOEEVOLVE_UNIFY_OUTPROJ_LR', '0') == '1'
        has_branch_norm = unify_outproj_lr and any((getattr(b, 'rp', None) is not None and (getattr(b.rp, 'normalizes_branch', False) or hasattr(b.rp, '_out_norm')) for b in getattr(model, 'blocks', [])))
        (hidden_std, hidden_expanded) = ([], {})
        for p in decay:
            if id(p) in router_ids:
                continue
            div = float(getattr(p, '_mup_lr_div', 1.0))
            if has_branch_norm and getattr(p, '_is_attn_out_weight', False):
                div = 1.0
            if div != 1.0:
                hidden_expanded.setdefault(div, []).append(p)
            else:
                hidden_std.append(p)
        r_lr_kw = {} if router_lr is None else {'lr': router_lr}
        groups = [{'params': hidden_std, 'weight_decay': weight_decay, 'lr_mult': hidden_lr_mult, 'group_name': 'hidden_decay'}, {'params': router, 'weight_decay': weight_decay if router_weight_decay is None else router_weight_decay, **r_lr_kw, 'group_name': 'router_decay', **_router_numerics(router_betas, router_eps)}, {'params': no_decay_clean, 'weight_decay': 0.0, 'group_name': 'base_no_decay'}]
        if router_nd:
            groups.append({'params': router_nd, 'weight_decay': 0.0, **r_lr_kw, 'group_name': 'router_no_decay', **_router_numerics(router_betas, router_eps)})
        for (div, ps) in sorted(hidden_expanded.items()):
            groups.append({'params': ps, 'weight_decay': weight_decay, 'lr_mult': hidden_lr_mult / div, 'group_name': f'hidden_expand{div:g}_decay'})
        if expert_weight_decay is not None:
            (d, nd) = fam['expert']
            if not d:
                raise ValueError('expert_weight_decay was set but the model has no routed-expert parameters')
            groups.append({'params': d, 'weight_decay': expert_weight_decay, 'lr_mult': hidden_lr_mult, 'group_name': 'expert_decay'})
            if nd:
                groups.append({'params': nd, 'weight_decay': 0.0, 'lr_mult': hidden_lr_mult, 'group_name': 'expert_no_decay'})
        expected_n = sum((1 for p in model.parameters() if p.requires_grad))
        actual_n = sum((len(g['params']) for g in groups))
        assert actual_n == expected_n, f'AdamW param group count mismatch: {actual_n} != {expected_n}'
        return groups
    if mhc_lr is None and expert_lr is None and (router_lr is None) and (expert_weight_decay is None) and (router_weight_decay is None) and (router_betas is None) and (router_eps is None):
        return [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}]
    if mhc_lr is None:
        groups = [{'params': decay, 'weight_decay': weight_decay, 'group_name': 'base_decay'}, {'params': no_decay, 'weight_decay': 0.0, 'group_name': 'base_no_decay'}]
        for (key, lr_v) in (('expert', expert_lr), ('router', router_lr)):
            fam_wd = expert_weight_decay if key == 'expert' else router_weight_decay
            wd_v = fam_wd if fam_wd is not None else weight_decay
            num = _router_numerics(router_betas, router_eps) if key == 'router' else {}
            if lr_v is None and wd_v == weight_decay and (not num):
                continue
            (d, nd) = fam[key]
            if not d and (not nd):
                raise ValueError(f'{key}_lr / {key}_weight_decay was set but the model has no {key} parameters')
            lr_kw = {} if lr_v is None else {'lr': lr_v}
            groups.append({'params': d, 'weight_decay': wd_v, **lr_kw, **num, 'group_name': f'{key}_decay'})
            if nd:
                groups.append({'params': nd, 'weight_decay': 0.0, **lr_kw, **num, 'group_name': f'{key}_no_decay'})
        return groups
    if expert_lr is not None or router_lr is not None or expert_weight_decay is not None or (router_weight_decay is not None) or (router_betas is not None) or (router_eps is not None):
        raise ValueError('per-family lr / weight_decay knobs cannot be combined with mhc_lr (one per-family experiment at a time)')
    if not mhc_decay and (not mhc_no_decay):
        raise ValueError('mhc_lr was set but the model has no mHC parameters')
    return [{'params': decay, 'weight_decay': weight_decay, 'group_name': 'base_decay'}, {'params': no_decay, 'weight_decay': 0.0, 'group_name': 'base_no_decay'}, {'params': mhc_decay, 'weight_decay': weight_decay, 'lr': mhc_lr, 'group_name': 'mhc_decay'}, {'params': mhc_no_decay, 'weight_decay': 0.0, 'lr': mhc_lr, 'group_name': 'mhc_no_decay'}]

def build_adamw_optimizer(model: nn.Module, lr: float=MARIN_ADAMW_DEFAULTS['lr'], weight_decay: float=MARIN_ADAMW_DEFAULTS['weight_decay'], *, betas=MARIN_ADAMW_DEFAULTS['betas'], eps: float=MARIN_ADAMW_DEFAULTS['eps'], fused: bool | None=None, mhc_lr: float | None=None, expert_lr: float | None=None, router_lr: float | None=None, hidden_lr_mult: float | None=None, expert_weight_decay: float | None=None, router_weight_decay: float | None=None, router_betas: tuple | None=None, router_eps: float | None=None) -> TrackedAdamW:
    groups = configure_adamw_param_groups(model, weight_decay, mhc_lr=mhc_lr, expert_lr=expert_lr, router_lr=router_lr, hidden_lr_mult=hidden_lr_mult, expert_weight_decay=expert_weight_decay, router_weight_decay=router_weight_decay, router_betas=router_betas, router_eps=router_eps)
    for g in groups:
        if 'lr_mult' in g:
            g['lr'] = lr * g.pop('lr_mult')
    if fused is None:
        fused = next(model.parameters()).is_cuda
    return TrackedAdamW(groups, lr=lr, betas=betas, eps=eps, fused=fused)
