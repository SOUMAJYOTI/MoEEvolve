"""Analytical parameter counter for the moegpt granular-MoE architecture.

Torch-free. Matches the LIVE model exactly (verified against torch counts):
  - GatedRopeAttention  -> 5*d^2 + 5*d per layer (W_q + kv_proj(2d^2) + W_gate + out_proj, all with bias); RoPE adds no params
  - RMSNorm (weight only)-> (2*L + 1) * d
  - SwiGLU FFN          -> 3 * d * hidden  (w1, w2: d->hidden ; w3: hidden->d ; no bias)
  - granular experts    -> hidden = moe_expert_hidden (set directly, NOT derived from an expansion ratio)
  - dense FFN (layer 0) -> hidden = int(4*d/3)  (SwiGLU default)
  - router              -> d*E + E (with bias) per MoE layer
  - embeddings          -> vocab*d ; head -> vocab*d  (0 if tie_embeddings)

Active params = total - (inactive routed-expert fraction). Only `topk` of the
`n_routed_experts` fire per token; shared experts + dense FFN are always active.

The canonical calculator for planning new geometries (~1B total / ~100M active).
Two big levers vs a generic MoE formula:
  * tie_embeddings (head shares token_emb -> -vocab*d from both total and active)
  * attention is 5*d^2 (gated+RoPE), not 4*d^2
"""
from __future__ import annotations


def swiglu_params(d: int, hidden: int) -> int:
    return 3 * d * hidden


def count_params(
    d_model: int,
    n_layers: int,
    vocab_size: int = 50304,
    n_routed_experts: int = 32,
    topk: int = 4,
    n_shared_experts: int = 1,
    moe_expert_hidden: int = 256,
    shared_expert_hidden: int | None = None,   # coarse shared expert hidden; None -> = moe_expert_hidden
    dense_ffn_hidden: int | None = None,   # default int(4*d/3) (SwiGLU)
    moe_dense_layers: int = 1,             # first k layers dense, rest MoE
    tie_embeddings: bool = False,
    attn_kind: str = "gated_rope",         # "gated_rope" (5d^2) | "mha" (4d^2)
):
    """Return dict with total, active, sparsity, and a per-component breakdown."""
    d = d_model
    n_moe_layers = n_layers - moe_dense_layers
    if dense_ffn_hidden is None:
        dense_ffn_hidden = int(4 * d / 3)

    # attention per layer
    attn_per_layer = (5 * d * d + 5 * d) if attn_kind == "gated_rope" else (4 * d * d + 4 * d)
    attn = attn_per_layer * n_layers

    norms = (2 * n_layers + 1) * d                       # RMSNorm weight-only
    dense_ffn = swiglu_params(d, dense_ffn_hidden) * moe_dense_layers
    routed = n_moe_layers * n_routed_experts * swiglu_params(d, moe_expert_hidden)
    h_shared = shared_expert_hidden if shared_expert_hidden is not None else moe_expert_hidden
    shared = n_moe_layers * n_shared_experts * swiglu_params(d, h_shared)
    router = n_moe_layers * (d * n_routed_experts + n_routed_experts)
    emb = vocab_size * d
    head = 0 if tie_embeddings else vocab_size * d

    total = emb + head + attn + norms + dense_ffn + routed + shared + router
    inactive_routed = n_moe_layers * (n_routed_experts - topk) * swiglu_params(d, moe_expert_hidden)
    active = total - inactive_routed

    return {
        "total": total,
        "active": active,
        "sparsity": 1 - active / total,
        "total_over_active": total / active,
        "breakdown": {
            "token_emb": emb, "head": head, "attn": attn, "norms": norms,
            "dense_ffn": dense_ffn, "routed_experts": routed,
            "shared_experts": shared, "router": router,
            "active_experts": n_moe_layers * topk * swiglu_params(d, moe_expert_hidden),
        },
    }


def from_config(config) -> dict:
    """Count from a GPTConfig instance (uses the same fields the model reads)."""
    return count_params(
        d_model=config.d_model, n_layers=config.n_layers, vocab_size=config.vocab_size,
        n_routed_experts=config.n_experts, topk=config.topk,
        n_shared_experts=getattr(config, "n_shared_experts", 0),
        moe_expert_hidden=getattr(config, "moe_expert_hidden", None) or int(4 * config.d_model / 3),
        shared_expert_hidden=getattr(config, "shared_expert_hidden", None),
        moe_dense_layers=getattr(config, "moe_dense_layers", 0),
        tie_embeddings=getattr(config, "tie_embeddings", False),
        attn_kind="gated_rope" if config.get("attention_type", "softmax") == "gated"
                  and config.get("rope_pos_embds", False) else "mha",
    )


if __name__ == "__main__":
    r = count_params(d_model=640, n_layers=8, n_routed_experts=32, topk=4,
                     n_shared_experts=1, moe_expert_hidden=256, moe_dense_layers=1,
                     tie_embeddings=False)
    print(f"current model: total={r['total']:,} active={r['active']:,} "
          f"sparsity={r['sparsity']*100:.0f}% ratio={r['total_over_active']:.2f}x")
