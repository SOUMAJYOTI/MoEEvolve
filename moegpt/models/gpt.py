from __future__ import annotations
from typing import Optional, Tuple
import os
import torch
_NVTX = os.environ.get('MOEGPT_NVTX', '0') == '1' and torch.cuda.is_available()
from torch import nn
from torch.nn import functional as F
from ..layers.cross_entropy import custom_cross_entropy, logit_z_loss
from ..layers.norm import RMSNorm, get_norm_layer
from ._blocks import TransformerBlock
from ._utils import apply_backbone_init, collect_aux_losses, init_weights
from .config import GPTConfig

class GPTModel(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_norm = RMSNorm(config.d_model) if config.embed_norm else None
        if not config.rope_pos_embds:
            self.pos_emb = nn.Parameter(torch.zeros(1, config.context_window, config.d_model))
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config, layer_id=i) for i in range(config.n_layers)])
        self.ln_f = get_norm_layer(config.norm_layer_type, config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.output_mult = float(config.output_mult) if config.output_mult is not None else 1.0 / config.width_mult
        apply_backbone_init(self, self._init_weights)
        if config.tie_embeddings:
            self.head.weight = self.token_emb.weight

    def _init_weights(self, module: nn.Module) -> None:
        init_weights(module, self.config)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        (bsz, seq_len) = idx.size()
        assert seq_len <= self.config.context_window, f'Sequence length {seq_len} exceeds context window {self.config.context_window}'
        x = self.token_emb(idx)
        if not self.config.rope_pos_embds:
            x = x + self.pos_emb[:, :seq_len, :]
        if self.embed_norm is not None:
            x = self.embed_norm(x)
        x = self.dropout(x)
        cached_kv = None
        for (i, block) in enumerate(self.blocks):
            if self.config.kv_reuse_layer is not None and i == self.config.kv_reuse_layer:
                cached_kv = block.attn.kv_proj(block.ln1(x))
            kv_to_pass = cached_kv if self.config.kv_reuse_layer is not None and i > self.config.kv_reuse_layer else None
            if _NVTX:
                with torch.cuda.nvtx.range(f'layer{i}'):
                    x = block(x, kv_to_pass)
            else:
                x = block(x, kv_to_pass)
        x = self.ln_f(x)
        x = x * self.output_mult
        if targets is not None and os.environ.get('MOEGPT_CHUNKED_CE', '1') == '1':
            from ..layers.cross_entropy import chunked_linear_cross_entropy
            chunked_ce_kwargs = {}
            if self.config.logit_z_loss_weight:
                chunked_ce_kwargs['logit_z_loss_weight'] = self.config.logit_z_loss_weight
            (ce, zl) = chunked_linear_cross_entropy(x.reshape(-1, x.size(-1)), self.head.weight, targets.reshape(-1), return_parts=True, **chunked_ce_kwargs)
            return (None, self._assemble_loss(ce, zl))
        logits = self.head(x)
        loss: Optional[torch.Tensor] = None
        if targets is not None:
            ce = custom_cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            zl = logit_z_loss(logits, self.config.logit_z_loss_weight) if self.config.logit_z_loss_weight else ce.new_zeros(())
            loss = self._assemble_loss(ce, zl)
        return (logits, loss)

    def _assemble_loss(self, ce, zl):
        aux = collect_aux_losses(self)
        if not torch.is_tensor(aux) or aux.device != ce.device:
            aux = torch.as_tensor(aux, device=ce.device, dtype=ce.dtype)
        (self.loss_ce, self.loss_logit_z, self.loss_aux) = (ce.detach(), zl.detach(), aux.detach())
        return ce + zl + aux

    @property
    def loss_parts(self):
        if getattr(self, 'loss_ce', None) is None:
            return None
        return {'ce': self.loss_ce, 'logit_z': self.loss_logit_z, 'aux': self.loss_aux}

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_window:]
            (logits, _) = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
