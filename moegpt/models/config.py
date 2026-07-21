"""Model configuration dataclass.

``GPTConfig`` is the single dispatch table for the whole architecture: almost
every architectural choice is a field here, and the model builders branch on it
(no factory files). Adding a variant = add a field + branch in the relevant
builder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class GPTConfig:
    """Configuration parameters for the GPT model.

    Attributes
    ----------
    vocab_size : int
        Size of the token vocabulary.
    context_window : int
        Maximum sequence length (block size) the model can handle.
    d_model : int
        Embedding / model dimension.
    n_layers : int
        Number of Transformer blocks.
    n_heads : int
        Number of attention heads.
    dropout : float
        Dropout probability used in attention and feed-forward layers.
    kv_reuse_layer : int
        Layer index beyond which KV reuse is applied.
    d_mla : int
        Latent dimension of multi-latent attention (MLA). None disables MLA.
    """
    vocab_size: int
    context_window: int
    d_model: int
    n_layers: int
    n_heads: int
    dropout: float = 0.0
    kv_reuse_layer: Optional[int] = None
    d_mla: Optional[int] = None
    norm_layer_type: str = "layernorm"
    attention_type: str = "softmax"
    use_checkpoint: bool = False
    rope_pos_embds: bool = False
    hc_branches: Optional[int] = None
    dynamic_hyper: bool = False
    n_experts: int = 1
    topk: int = 1
    moe_aux_loss_coeff: float = 0.01
    # Granular + shared MoE (DeepSeek-style). n_experts is the number of ROUTED
    # granular experts (e.g. 8 coarse x granularity 4 = 32). topk routes over
    # those. n_shared_experts are always-on experts applied to every token.
    # moe_expert_hidden sets each expert's SwiGLU hidden dim (granular experts
    # are narrower than a dense FFN); None -> SwiGLU's 4d/3 default.
    # moe_dense_layers keeps the first k transformer layers dense (no routing).
    n_shared_experts: int = 0
    moe_expert_hidden: Optional[int] = None
    # Coarse shared expert: if set, shared experts use THIS hidden dim instead
    # of moe_expert_hidden, so routed experts can be granular (narrow) while the
    # always-on shared expert stays coarse (wide). None -> = moe_expert_hidden.
    shared_expert_hidden: Optional[int] = None
    moe_dense_layers: int = 0
    moe_capacity_factor: float = 4.0
    # Routing algorithm (config is the dispatch table). "baseline" = Switch/
    # DeepSeek top-k + softmax-over-selected + batch aux loss (the control).
    # Other strategies (sigmoid_auxfree, sinkhorn_bal, quantile_balance,
    # dynamic_top_p, ...) live in moegpt.routing and are selected by name; each
    # reads the knobs below. Any strategy MUST return exactly ``topk`` static
    # indices per token (Muon stacked-shape + torch.compile invariant).
    routing_type: str = "baseline"
    # Loss-free / aux-free bias controller (DeepSeek-V3 §6.6): per-optimizer-step
    # update rate for the per-expert selection bias. 0 disables the controller.
    moe_bias_update_rate: float = 0.0
    # Sinkhorn/OT balanced selection knobs (sinkhorn_bal).
    sinkhorn_iters: int = 4
    sinkhorn_eps: float = 0.5
    # Init hparams. Linear weights ~ N(0, init_std) with residual projections
    # (attention out_proj, SwiGLU w3) further scaled by 1/sqrt(2*n_layers) so
    # signal doesn't blow up through deep stacks. Embeddings get their own std
    # so token-emb scale can be decoupled from in-layer matmul scale.
    init_std: float = 0.02
    init_embed_std: float = 0.02
    # Router-gate init override (18B TS-run "zero router init" trick, per
    # Valentyn/Moritz). None -> the gate is init'd like any other nn.Linear
    # (N(0, init_std)); set to 0.0 to zero-init the gate so every expert sees an
    # identical (zero) logit at step 0 -> maximally uniform routing before any
    # expert specializes. Gate bias is already zero-init'd, so std=0 makes step-0
    # logits exactly uniform; gradients break the symmetry from step 1. Useful
    # for muP and beyond (uniform expert treatment). DEFAULT OFF (None).
    router_init_std: Optional[float] = None
    # Weight-tying: share lm_head.weight with token_emb.weight (GPT-2 style).
    # Frees the head's vocab*d params from the active budget AND from total.
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.context_window <= 0:
            raise ValueError("context_window must be positive")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.n_experts <= 0:
            raise ValueError("n_experts must be positive")
        if self.topk <= 0:
            raise ValueError("topk must be positive")
        if self.topk > self.n_experts:
            raise ValueError("topk must be <= n_experts")

    def get(self, key: str, default=None):
        """Get config attribute with default fallback, like dict.get()."""
        return getattr(self, key, default)
