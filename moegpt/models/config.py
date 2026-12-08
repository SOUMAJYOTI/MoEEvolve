from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Optional


def normalize_mamba2_hybrid_pattern(pattern: Optional[str]) -> Optional[str]:
    if pattern is None:
        return None
    if not isinstance(pattern, str):
        raise ValueError(f'mamba2_hybrid_pattern must be a str or None, got {type(pattern).__name__}')
    clean = re.sub(r'[\s\-_/,]+', '', pattern).upper()
    if not clean or any((ch not in ('M', 'A') for ch in clean)):
        raise ValueError(f"mamba2_hybrid_pattern must be a non-empty string of 'M' (Mamba-2) and 'A' (global attention), got {pattern!r}")
    return clean


def resolve_mamba2_hybrid_flags(n_layers: int, every: Optional[int]=4, pattern: Optional[str]=None) -> tuple[bool, ...]:
    if n_layers < 1:
        raise ValueError(f'n_layers must be >= 1, got {n_layers}')
    if pattern is not None:
        clean = normalize_mamba2_hybrid_pattern(pattern)
        assert clean is not None
        if len(clean) > n_layers or n_layers % len(clean) != 0:
            raise ValueError(f'mamba2_hybrid_pattern {pattern!r} (length {len(clean)}) must divide n_layers={n_layers} evenly')
        expanded = clean * (n_layers // len(clean))
        return tuple((ch == 'A' for ch in expanded))
    if every is None:
        return (False,) * n_layers
    if every <= 1:
        return (True,) * n_layers
    return tuple(((i + 1) % every == 0 for i in range(n_layers)))

@dataclass
class GPTConfig:
    vocab_size: int
    context_window: int
    d_model: int
    n_layers: int
    n_heads: int
    dropout: float = 0.0
    kv_reuse_layer: Optional[int] = None
    d_mla: Optional[int] = None
    norm_layer_type: str = 'layernorm'
    attention_type: str = 'softmax'
    attn_bias: bool = True
    attn_sink: bool = False
    use_checkpoint: bool = False
    rope_pos_embds: bool = False
    hc_branches: Optional[int] = None
    hc_dynamic: bool = True
    hc_sinkhorn_iters: int = 20
    kda_full_attn_every: Optional[int] = 4
    kda_conv_kernel: int = 4
    kda_chunk_size: int = 64
    mamba2_full_attn_every: Optional[int] = 4
    mamba2_hybrid_pattern: Optional[str] = None
    mamba2_full_attn_type: str = 'gated'
    mamba2_expand: int = 2
    mamba2_head_dim: int = 64
    mamba2_n_groups: int = 8
    mamba2_state_size: int = 128
    mamba2_conv_kernel: int = 4
    mamba2_chunk_size: int = 128
    mamba2_n_kv_heads: Optional[int] = None
    n_experts: int = 1
    topk: int = 1
    moe_aux_loss_coeff: float = 0.01
    n_shared_experts: int = 0
    moe_expert_hidden: Optional[int] = None
    shared_expert_hidden: Optional[int] = None
    moe_dense_layers: int = 0
    moe_capacity_factor: float = 4.0
    latent_moe: bool = False
    moe_latent_dim: Optional[int] = None
    moe_expert_path: str = 'gmm'
    moe_block_rows: int = 64
    routing_type: str = 'baseline'
    moe_bias_update_rate: float = 0.0
    id_balance_ki: float = 0.006
    id_balance_kd: float = 0.006
    id_balance_clip_error: float = 0.0
    id_balance_warmup: int = 0
    sinkhorn_iters: int = 4
    sinkhorn_eps: float = 0.5
    null_experts: int = 0
    gumbel_tau: float = 0.01
    gumbel_rho: int = 12
    lflb_eps: float = 0.0001
    gumbel_noise_eval: bool = False
    router_row_norm: Optional[float] = None
    router_z_loss_weight: float = 0.0
    router_fp32: bool = False
    combine_rule: Optional[str] = None
    routed_scale: float = 1.0
    null_gate_mode: str = 'renorm'
    null_bias_rate: float = 0.01
    init_std: float = 0.02
    init_embed_std: float = 0.02
    attn_out_zero_init: bool = False
    router_init_scale: Optional[float] = 0.5
    router_init_std: Optional[float] = None
    init_scheme: str = 'gpt2'
    mup_base_width: int = 512
    output_mult: Optional[float] = None

    @property
    def width_mult(self) -> float:
        return self.d_model / self.mup_base_width if self.init_scheme == 'mup' else 1.0
    qk_norm: bool = True
    logit_z_loss_weight: float = 0.0001
    embed_norm: bool = True
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads')
        if self.context_window <= 0:
            raise ValueError('context_window must be positive')
        if self.vocab_size <= 0:
            raise ValueError('vocab_size must be positive')
        if self.n_experts <= 0:
            raise ValueError('n_experts must be positive')
        if self.topk <= 0:
            raise ValueError('topk must be positive')
        if self.topk > self.n_experts:
            raise ValueError('topk must be <= n_experts')
        if self.router_init_scale is not None and self.router_init_scale <= 0:
            raise ValueError('router_init_scale must be positive or None')
        if self.router_init_std is not None and self.router_init_std < 0:
            raise ValueError('router_init_std must be non-negative or None')
        if self.init_scheme not in ('gpt2', 'mup'):
            raise ValueError(f"init_scheme must be 'gpt2' or 'mup', got {self.init_scheme!r}")
        if self.output_mult is not None and self.output_mult <= 0:
            raise ValueError('output_mult must be positive or None')
        if self.mup_base_width <= 0:
            raise ValueError('mup_base_width must be positive')
        if self.gumbel_tau < 0 or self.gumbel_rho < 1 or self.lflb_eps <= 0:
            raise ValueError('gumbel_tau >= 0, gumbel_rho >= 1 and lflb_eps > 0 are required')
        if self.router_row_norm is not None and self.router_row_norm <= 0:
            raise ValueError('router_row_norm must be positive or None')
        if self.router_z_loss_weight < 0:
            raise ValueError('router_z_loss_weight must be non-negative')
        if self.combine_rule not in (None, 'softmax', 'sigmoid_norm'):
            raise ValueError(f"combine_rule must be None, 'softmax' or 'sigmoid_norm', got {self.combine_rule!r}")
        if self.combine_rule is not None and self.null_experts > 0:
            raise ValueError('combine_rule cannot be combined with null_experts (pool indices beyond E)')
        if self.moe_expert_path not in ('padded', 'blocks', 'gmm'):
            raise ValueError(f"moe_expert_path must be 'padded', 'blocks' or 'gmm', got {self.moe_expert_path!r}")
        if self.moe_block_rows < 8 or self.moe_block_rows % 8:
            raise ValueError('moe_block_rows must be a positive multiple of 8')
        if not self.routed_scale > 0:
            raise ValueError('routed_scale must be positive')
        if self.logit_z_loss_weight < 0:
            raise ValueError('logit_z_loss_weight must be non-negative')
        if self.null_experts < 0:
            raise ValueError('null_experts must be >= 0')
        if self.null_gate_mode not in ('renorm', 'keep'):
            raise ValueError(f"null_gate_mode must be 'renorm' or 'keep', got {self.null_gate_mode!r}")
        if self.null_bias_rate < 0:
            raise ValueError('null_bias_rate must be non-negative')
        if self.null_experts > 0 and self.routing_type != 'null_experts' and ('.' not in str(self.routing_type)):
            raise ValueError("null_experts > 0 requires routing_type='null_experts' or an evolved candidate '<lineage>.c<nnn>'")
        if self.latent_moe:
            if self.d_model < 2 or self.d_model % 2:
                raise ValueError(f'latent_moe requires even d_model >= 2, got {self.d_model}')
            if self.moe_latent_dim is None:
                self.moe_latent_dim = self.d_model // 2
                self.moe_expert_hidden = self.moe_expert_hidden * 2 if self.moe_expert_hidden is not None else self.d_model
        if self.moe_latent_dim is not None and (not 0 < self.moe_latent_dim <= self.d_model):
            raise ValueError(f'moe_latent_dim must be in (0, d_model={self.d_model}], got {self.moe_latent_dim}')
        if self.mamba2_full_attn_type not in ('gated', 'nemotron_h'):
            raise ValueError(f"mamba2_full_attn_type must be 'gated' or 'nemotron_h', got {self.mamba2_full_attn_type!r}")
        if self.mamba2_full_attn_every is not None and self.mamba2_full_attn_every < 1:
            raise ValueError('mamba2_full_attn_every must be >= 1 or None')
        if self.mamba2_hybrid_pattern is not None:
            self.mamba2_hybrid_pattern = normalize_mamba2_hybrid_pattern(self.mamba2_hybrid_pattern)
            resolve_mamba2_hybrid_flags(self.n_layers, self.mamba2_full_attn_every, self.mamba2_hybrid_pattern)
        if self.mamba2_expand < 1 or self.mamba2_head_dim < 1 or self.mamba2_n_groups < 1:
            raise ValueError('mamba2_expand, mamba2_head_dim, and mamba2_n_groups must be >= 1')
        if self.mamba2_state_size < 1 or self.mamba2_conv_kernel < 1 or self.mamba2_chunk_size < 1:
            raise ValueError('mamba2_state_size, mamba2_conv_kernel, and mamba2_chunk_size must be >= 1')
        if self.mamba2_n_kv_heads is not None and (self.mamba2_n_kv_heads < 1 or self.n_heads % self.mamba2_n_kv_heads != 0):
            raise ValueError('mamba2_n_kv_heads must divide n_heads')

    def get(self, key: str, default=None):
        return getattr(self, key, default)
