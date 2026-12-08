from __future__ import annotations
import math

def swiglu_params(d: int, hidden: int) -> int:
    return 3 * d * hidden

def _mamba2_mixer_params(d: int, expand: int=2, head_dim: int=64, n_groups: int=8, state_size: int=128, conv_kernel: int=4) -> int:
    inter = int(expand) * d
    hd = math.gcd(inter, int(head_dim))
    num_heads = inter // hd
    ng = math.gcd(num_heads, int(n_groups))
    conv_dim = inter + 2 * ng * int(state_size)
    proj_size = inter + conv_dim + num_heads
    in_proj = d * proj_size
    conv1d = conv_dim * int(conv_kernel) + conv_dim
    ssm_1d = 3 * num_heads + inter
    out_proj = inter * d
    return in_proj + conv1d + ssm_1d + out_proj

def count_params(d_model: int, n_layers: int, vocab_size: int=50304, n_routed_experts: int=32, topk: int=4, n_shared_experts: int=1, moe_expert_hidden: int=256, shared_expert_hidden: int | None=None, dense_ffn_hidden: int | None=None, moe_dense_layers: int=1, tie_embeddings: bool=False, attn_kind: str='gated_rope', d_mla: int | None=None, moe_latent_dim: int | None=None, embed_norm: bool=False, hc_branches: int | None=None, hc_dynamic: bool=True, kda: bool=False, kda_full_attn_every: int | None=4, n_heads: int | None=None, kda_conv_kernel: int=4, mamba2: bool=False, mamba2_full_attn_every: int | None=4, mamba2_hybrid_pattern: str | None=None, mamba2_full_attn_count: int | None=None, mamba2_full_attn_type: str='gated', mamba2_expand: int=2, mamba2_head_dim: int=64, mamba2_n_groups: int=8, mamba2_state_size: int=128, mamba2_conv_kernel: int=4, mamba2_n_kv_heads: int | None=None, pos_emb_len: int=0, null_experts: int=0, attn_bias: bool=True, attn_sink: bool=False):
    d = d_model
    n_moe_layers = n_layers - moe_dense_layers
    if dense_ffn_hidden is None:
        dense_ffn_hidden = int(4 * d / 3)
    H_eff = n_heads if n_heads is not None else max(1, d // 64)
    sink_terms = H_eff if attn_sink else 0
    if attn_kind == 'gated_mla':
        d_m = d_mla if d_mla is not None else max(H_eff, d // 2)
        q_hd = d // H_eff
        kv_hd = d_m // H_eff
        w_terms = 3 * d * d + 2 * d * d_m + 4 * kv_hd * q_hd
        bias_terms = 3 * d + 2 * d_m + 2 * q_hd if attn_bias else 0
        attn_per_layer = w_terms + bias_terms + sink_terms
    else:
        bias_terms = (5 * d if attn_kind == 'gated_rope' else 4 * d) if attn_bias else 0
        attn_per_layer = (5 * d * d if attn_kind == 'gated_rope' else 4 * d * d) + bias_terms + sink_terms
    if kda:
        H = n_heads if n_heads is not None else max(1, d // 64)
        K = d // H
        kda_per_layer = 4 * d * d + 4 * d * K + d * H + 3 * d * kda_conv_kernel + H + d + K
        n_full = sum((1 for i in range(n_layers) if kda_full_attn_every is not None and (i + 1) % kda_full_attn_every == 0))
        attn = attn_per_layer * n_full + kda_per_layer * (n_layers - n_full)
    elif mamba2:
        m2_per_layer = _mamba2_mixer_params(d, expand=mamba2_expand, head_dim=mamba2_head_dim, n_groups=mamba2_n_groups, state_size=mamba2_state_size, conv_kernel=mamba2_conv_kernel)
        if mamba2_full_attn_type == 'nemotron_h':
            H = n_heads if n_heads is not None else max(1, d // 64)
            H_kv = H if mamba2_n_kv_heads is None else int(mamba2_n_kv_heads)
            hd = d // H
            full_per_layer = 2 * d * d + 2 * d * (H_kv * hd) + (H if attn_sink else 0)
        else:
            full_per_layer = attn_per_layer
        if mamba2_full_attn_count is not None:
            n_full = int(mamba2_full_attn_count)
        else:
            from ...models.config import resolve_mamba2_hybrid_flags
            n_full = sum(resolve_mamba2_hybrid_flags(n_layers, mamba2_full_attn_every, mamba2_hybrid_pattern))
        attn = full_per_layer * n_full + m2_per_layer * (n_layers - n_full)
    else:
        attn = attn_per_layer * n_layers
    norms = (2 * n_layers + 1 + int(embed_norm)) * d
    if hc_branches is None:
        hyper_conn = 0
    else:
        n = hc_branches
        per_module = 2 * n + n * n
        if hc_dynamic:
            per_module += n * d * (2 * n + n * n) + 3
        hyper_head = n * n * d + n + 1
        hyper_conn = 2 * n_layers * per_module + hyper_head
    dense_ffn = swiglu_params(d, dense_ffn_hidden) * moe_dense_layers
    dx = moe_latent_dim if moe_latent_dim is not None else d
    latent_proj = 0 if moe_latent_dim is None else n_moe_layers * (2 * d * dx + dx)
    routed = n_moe_layers * n_routed_experts * swiglu_params(dx, moe_expert_hidden)
    h_shared = shared_expert_hidden if shared_expert_hidden is not None else moe_expert_hidden
    shared = n_moe_layers * n_shared_experts * swiglu_params(d, h_shared)
    router_rows = n_routed_experts + (1 if null_experts > 0 else 0)
    router = n_moe_layers * (d * router_rows + router_rows)
    emb = vocab_size * d + int(pos_emb_len) * d
    head = 0 if tie_embeddings else vocab_size * d
    total = emb + head + attn + norms + dense_ffn + routed + shared + router + latent_proj + hyper_conn
    k_eff = topk * n_routed_experts / (n_routed_experts + null_experts)
    inactive_routed = int(round(n_moe_layers * (n_routed_experts - k_eff) * swiglu_params(dx, moe_expert_hidden)))
    active = total - inactive_routed
    return {'total': total, 'active': active, 'sparsity': 1 - active / total, 'total_over_active': total / active, 'breakdown': {'token_emb': emb, 'head': head, 'attn': attn, 'norms': norms, 'dense_ffn': dense_ffn, 'routed_experts': routed, 'shared_experts': shared, 'router': router, 'latent_proj': latent_proj, 'hyper_conn': hyper_conn, 'active_experts': int(round(n_moe_layers * k_eff * swiglu_params(dx, moe_expert_hidden)))}}

def from_config(config) -> dict:
    import sys
    is_mamba2 = config.get('attention_type', 'softmax') in ('mamba2', 'nemotron_h')
    hybrid_pattern = getattr(config, 'mamba2_hybrid_pattern', None)
    full_attn_count = None
    if is_mamba2 and hybrid_pattern is None and ('torch' in sys.modules):
        try:
            from ...routing.base import resolve_hybrid_full_attn_flags
            full_attn_count = sum(resolve_hybrid_full_attn_flags(config))
        except Exception:
            full_attn_count = None
    return count_params(d_model=config.d_model, n_layers=config.n_layers, vocab_size=config.vocab_size, n_routed_experts=config.n_experts, topk=config.topk, n_shared_experts=getattr(config, 'n_shared_experts', 0), moe_expert_hidden=getattr(config, 'moe_expert_hidden', None) or int(4 * config.d_model / 3), shared_expert_hidden=getattr(config, 'shared_expert_hidden', None), moe_dense_layers=getattr(config, 'moe_dense_layers', 0), tie_embeddings=getattr(config, 'tie_embeddings', False), moe_latent_dim=getattr(config, 'moe_latent_dim', None), embed_norm=getattr(config, 'embed_norm', False), hc_branches=getattr(config, 'hc_branches', None), hc_dynamic=getattr(config, 'hc_dynamic', True), attn_kind='gated_mla' if config.get('attention_type', 'softmax') == 'gated_mla' else 'gated_rope' if config.get('attention_type', 'softmax') in ('gated', 'kda', 'mamba2', 'nemotron_h') else 'mha', d_mla=getattr(config, 'd_mla', None), kda=config.get('attention_type', 'softmax') == 'kda', kda_full_attn_every=getattr(config, 'kda_full_attn_every', 4), n_heads=getattr(config, 'n_heads', None), kda_conv_kernel=getattr(config, 'kda_conv_kernel', 4), mamba2=is_mamba2, mamba2_full_attn_every=getattr(config, 'mamba2_full_attn_every', 4), mamba2_hybrid_pattern=hybrid_pattern, mamba2_full_attn_count=full_attn_count, mamba2_full_attn_type=getattr(config, 'mamba2_full_attn_type', 'gated'), mamba2_expand=getattr(config, 'mamba2_expand', 2), mamba2_head_dim=getattr(config, 'mamba2_head_dim', 64), mamba2_n_groups=getattr(config, 'mamba2_n_groups', 8), mamba2_state_size=getattr(config, 'mamba2_state_size', 128), mamba2_conv_kernel=getattr(config, 'mamba2_conv_kernel', 4), mamba2_n_kv_heads=getattr(config, 'mamba2_n_kv_heads', None), pos_emb_len=0 if getattr(config, 'rope_pos_embds', True) else int(getattr(config, 'context_window', 0)), null_experts=getattr(config, 'null_experts', 0) or 0, attn_bias=getattr(config, 'attn_bias', True), attn_sink=getattr(config, 'attn_sink', False))
if __name__ == '__main__':
    r = count_params(d_model=640, n_layers=8, n_routed_experts=32, topk=4, n_shared_experts=1, moe_expert_hidden=256, moe_dense_layers=1, tie_embeddings=False)
    print(f"current model: total={r['total']:,} active={r['active']:,} sparsity={r['sparsity'] * 100:.0f}% ratio={r['total_over_active']:.2f}x")
