from __future__ import annotations
import math
import torch
from torch import nn
from ..layers.moe.block import MoEBlock

def init_weights(module: nn.Module, config) -> None:
    from ..layers.moe.ep import GroupedExperts
    if isinstance(module, nn.Linear):
        mhc_seed = getattr(module, '_mhc_init_seed', None)
        if mhc_seed is not None:
            generator = torch.Generator(device=module.weight.device)
            generator.manual_seed(mhc_seed)
            torch.nn.init.normal_(module.weight, mean=0.0, std=config.init_std, generator=generator)
            return
        std = config.init_std
        if getattr(config, 'init_scheme', 'gpt2') == 'mup':
            std = config.init_std / math.sqrt(config.width_mult)
        fan_in_mult = getattr(module, '_fan_in_mult', None)
        if fan_in_mult is not None:
            std /= math.sqrt(float(fan_in_mult))
        if getattr(module, '_is_residual', False):
            std /= math.sqrt(2 * config.n_layers)
        router_std = getattr(config, 'router_init_std', None)
        if router_std is not None and getattr(module, '_is_router', False):
            std = router_std
        elif getattr(module, '_is_router', False):
            router_scale = getattr(config, 'router_init_scale', None)
            if router_scale is not None:
                std = router_scale / math.sqrt(module.in_features)
        torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        if getattr(config, 'attn_out_zero_init', False) and getattr(module, '_is_attn_out', False):
            torch.nn.init.zeros_(module.weight)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=config.init_embed_std)
    elif isinstance(module, GroupedExperts):
        std = config.init_std
        std3 = std / math.sqrt(2 * config.n_layers)
        if getattr(config, 'init_scheme', 'gpt2') == 'mup':
            std = config.init_std / math.sqrt(config.width_mult)
            std3 = std / math.sqrt(2 * config.n_layers)
        if getattr(module, 'ep_size', 1) > 1:
            (E, el, r) = (module.n_experts_global, module.n_experts, module.ep_rank)
            for (name, _std) in (('w1_EHD', std), ('w2_EHD', std), ('w3_EDH', std3)):
                p_local = getattr(module, name)
                full = torch.empty(E, *p_local.shape[1:], dtype=p_local.dtype, device=p_local.device)
                torch.nn.init.normal_(full, mean=0.0, std=_std)
                with torch.no_grad():
                    p_local.copy_(full[r * el:(r + 1) * el])
        else:
            torch.nn.init.normal_(module.w1_EHD, mean=0.0, std=std)
            torch.nn.init.normal_(module.w2_EHD, mean=0.0, std=std)
            torch.nn.init.normal_(module.w3_EDH, mean=0.0, std=std3)

def configure_optimizer_param_groups(model: nn.Module, weight_decay: float):
    (decay, no_decay) = ([], [])
    for (name, p) in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith('pos_emb') or p.dim() < 2 or getattr(p, '_no_weight_decay', False):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}]

def apply_backbone_init(module: nn.Module, fn) -> None:
    from ..layers.residual_path import ResidualPath
    if isinstance(module, ResidualPath):
        return
    for child in module.children():
        apply_backbone_init(child, fn)
    fn(module)

def collect_aux_losses(model: nn.Module) -> torch.Tensor:
    from ..layers.residual_path import ResidualPath
    total = torch.tensor(0.0)
    for m in model.modules():
        if isinstance(m, MoEBlock):
            total = total + m.aux_loss
        elif isinstance(m, ResidualPath):
            el = m.extra_loss()
            if el is not None:
                total = total + el
    return total
