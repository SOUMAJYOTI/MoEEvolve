"""Attention variants + a config-driven builder.

``build_attention(config)`` dispatches on ``config.attention_type`` (and
``rope_pos_embds`` for the gated variant), mirroring the original ``_build_attn``.
"""

from __future__ import annotations

from .gated import GatedAttention
from .mla import MultiLatentAttention
from .rope import GatedRopeAttention, apply_rope, build_rope_cache
from .softmax import CausalSelfAttention, SoftmaxAttention

__all__ = [
    "SoftmaxAttention",
    "CausalSelfAttention",
    "GatedAttention",
    "GatedRopeAttention",
    "MultiLatentAttention",
    "apply_rope",
    "build_rope_cache",
    "build_attention",
]


def build_attention(config):
    """Build the attention module for a layer from config."""
    attn_type = config.get("attention_type", "softmax")
    use_rope = config.get("rope_pos_embds", False)
    if attn_type == "softmax":
        return SoftmaxAttention(config)
    elif attn_type == "gated":
        return GatedRopeAttention(config) if use_rope else GatedAttention(config)
    elif attn_type == "gated_mla":
        return MultiLatentAttention(config)
    raise ValueError(f"Unknown attention_type: {attn_type}")
