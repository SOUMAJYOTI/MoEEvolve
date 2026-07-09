"""build_muon_optimizer: group model params into Muon (2D matrices) / AdamW.

2D matrix weights (excluding token_emb / pos_emb / lm_head) go to Muon, grouped
by shape; embeddings, head, norms, biases, and 1D params go to AdamW. With tied
embeddings the shared tensor appears once in named_parameters() and routes to
AdamW.

The Muon/Adam hyperparameters (momentum, betas, ns_steps, beta2) were formerly
module-level constants in train.py; they are passed in here so this factory is
self-contained. ``muon_matrix_lr`` is the Muon matrix LR (the HPO --lr, ~50×
Adam's); ``adam_lr`` is the fixed AdamW group LR.
"""

from __future__ import annotations

from ..utils.dist import is_main_process
from .muon import MuonAdamW


def build_muon_optimizer(
    model,
    muon_matrix_lr,
    adam_lr,
    weight_decay,
    *,
    adam_betas=(0.9, 0.95),
    muon_momentum=0.95,
    muon_ns_steps=5,
    muon_beta2=0.95,
):
    """Group OUR model's params: 2D matrix weights (not emb/head) -> Muon by shape;
    embeddings, lm_head, norms, biases, 1D -> AdamW. base = unwrapped DDP module.
    """
    base = model.module if hasattr(model, "module") else model
    muon_params, adam_params = [], []
    for name, p in base.named_parameters():
        if not p.requires_grad: continue
        is_emb = ("token_emb" in name) or name.endswith("pos_emb")
        is_head = name.startswith("head") or ".head" in name or "lm_head" in name
        # 2D matrix weights -> Muon (grouped by shape). Also route the 3D grouped-expert
        # params [E,H,D] (tagged _is_grouped_expert by GroupedExperts): the fused Muon
        # kernel batches Newton-Schulz over the leading E dim, orthogonalizing each
        # expert's trailing (H,D) matrix exactly as the per-expert nn.Linear weights were.
        is_grouped_expert = getattr(p, "_is_grouped_expert", False)
        if (p.dim() == 2 or is_grouped_expert) and not is_emb and not is_head:
            muon_params.append(p)
        else:
            adam_params.append(p)
    groups = [dict(kind='adamw', params=adam_params, lr=adam_lr, betas=adam_betas,
                   eps=1e-10, weight_decay=0.0)]
    by_shape = {}
    for p in muon_params:
        by_shape.setdefault(tuple(p.shape), []).append(p)
    for shape in sorted(by_shape):
        groups.append(dict(kind='muon', params=by_shape[shape], lr=muon_matrix_lr,
                           momentum=muon_momentum, ns_steps=muon_ns_steps,
                           beta2=muon_beta2, weight_decay=weight_decay))
    opt = MuonAdamW(groups)
    for g in opt.param_groups:
        g["initial_lr"] = g["lr"]
    if is_main_process():
        nm = sum(p.numel() for p in muon_params); na = sum(p.numel() for p in adam_params)
        print(f"[muon] {len(muon_params)} matrix params ({nm/1e6:.1f}M) -> Muon (lr={muon_matrix_lr}); "
              f"{len(adam_params)} params ({na/1e6:.1f}M) -> AdamW (lr={adam_lr}); shape-groups={len(by_shape)}", flush=True)
    return opt
