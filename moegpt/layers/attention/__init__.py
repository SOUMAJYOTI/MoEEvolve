from __future__ import annotations
from .gated import GatedAttention
from .kda import KimiDeltaAttention
from .mamba2 import NemotronHAttention, NemotronHMamba2Mixer, NemotronHRMSNormGated, is_mamba2_full_attn_layer
from .mla import MultiLatentAttention
from .rope import GatedRopeAttention, apply_rope, build_rope_cache
from .softmax import CausalSelfAttention, SoftmaxAttention
__all__ = ['SoftmaxAttention', 'CausalSelfAttention', 'GatedAttention', 'GatedRopeAttention', 'MultiLatentAttention', 'KimiDeltaAttention', 'NemotronHMamba2Mixer', 'NemotronHRMSNormGated', 'NemotronHAttention', 'is_mamba2_full_attn_layer', 'apply_rope', 'build_rope_cache', 'build_attention']

def build_attention(config, layer_id=None):
    attn_type = config.get('attention_type', 'softmax')
    use_rope = config.get('rope_pos_embds', False)
    if attn_type == 'kda':
        every = config.get('kda_full_attn_every', 4)
        is_full = layer_id is not None and every is not None and ((layer_id + 1) % every == 0)
        if not is_full:
            return KimiDeltaAttention(config)
        return GatedRopeAttention(config) if use_rope else GatedAttention(config)
    if attn_type in ('mamba2', 'nemotron_h'):
        every = config.get('mamba2_full_attn_every', 4)
        if not is_mamba2_full_attn_layer(layer_id, every):
            return NemotronHMamba2Mixer(config)
        full_kind = config.get('mamba2_full_attn_type', 'gated')
        if full_kind == 'nemotron_h':
            return NemotronHAttention(config)
        return GatedRopeAttention(config) if use_rope else GatedAttention(config)
    if attn_type == 'softmax':
        return SoftmaxAttention(config)
    elif attn_type == 'gated':
        return GatedRopeAttention(config) if use_rope else GatedAttention(config)
    elif attn_type == 'gated_mla':
        return MultiLatentAttention(config)
    raise ValueError(f'Unknown attention_type: {attn_type}')
