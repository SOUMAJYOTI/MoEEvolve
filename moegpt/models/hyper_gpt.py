"""HyperGPTModel: GPT stack with hyper-connections replacing residuals."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ..layers.cross_entropy import custom_cross_entropy
from ..layers.norm import get_norm_layer
from ._blocks import HyperTransformerBlock
from ._utils import collect_aux_losses, init_weights
from .config import GPTConfig


class HyperGPTModel(nn.Module):
    """GPT model with hyper-connections replacing standard residual connections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        if not config.rope_pos_embds:
            self.pos_emb = nn.Parameter(torch.zeros(1, config.context_window, config.d_model))
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            HyperTransformerBlock(config, layer_id=i) for i in range(config.n_layers)
        ])
        self.ln_f = get_norm_layer(config.norm_layer_type, config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.head.weight = self.token_emb.weight

    def _init_weights(self, module: nn.Module) -> None:
        init_weights(module, self.config)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len = idx.size()
        assert seq_len <= self.config.context_window

        x = self.token_emb(idx)
        if not self.config.rope_pos_embds:
            x = x + self.pos_emb[:, :seq_len, :]
        x = self.dropout(x)  # [B, T, d]

        # expand to r branches: [B, T, r, d]
        h = x.unsqueeze(2).expand(-1, -1, self.config.hc_branches, -1).contiguous()

        for block in self.blocks:
            h = block(h)  # [B, T, r, d]

        # collapse branches by averaging
        x = h.mean(dim=2)  # [B, T, d]
        x = self.ln_f(x)
        logits = self.head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = custom_cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss = loss + collect_aux_losses(self)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_window:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
