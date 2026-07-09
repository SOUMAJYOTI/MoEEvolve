"""GPTModel: the standard (non-hyper-connection) GPT stack."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ..layers.cross_entropy import custom_cross_entropy
from ..layers.norm import get_norm_layer
from ._blocks import TransformerBlock
from ._utils import collect_aux_losses, init_weights
from .config import GPTConfig


class GPTModel(nn.Module):
    """A small GPT-style language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        # Learnable absolute positional embeddings — skipped when RoPE is on
        # (RoPE injects relative position inside attention).
        if not config.rope_pos_embds:
            self.pos_emb = nn.Parameter(torch.zeros(1, config.context_window, config.d_model))
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config, layer_id=i) for i in range(config.n_layers)
        ])
        self.ln_f = get_norm_layer(config.norm_layer_type, config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_embeddings:
            # tie AFTER init so the shared tensor isn't re-initialized twice
            self.head.weight = self.token_emb.weight

    def _init_weights(self, module: nn.Module) -> None:
        init_weights(module, self.config)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len = idx.size()
        assert seq_len <= self.config.context_window, (
            f"Sequence length {seq_len} exceeds context window {self.config.context_window}"
        )

        x = self.token_emb(idx)  # (bsz, seq_len, d_model)
        if not self.config.rope_pos_embds:
            x = x + self.pos_emb[:, :seq_len, :]
        x = self.dropout(x)

        # KV reuse logic
        cached_kv = None
        for i, block in enumerate(self.blocks):
            if self.config.kv_reuse_layer is not None and i == self.config.kv_reuse_layer:
                cached_kv = block.attn.kv_proj(block.ln1(x))
            kv_to_pass = cached_kv if self.config.kv_reuse_layer is not None and i > self.config.kv_reuse_layer else None
            x = block(x, kv_to_pass)

        x = self.ln_f(x)
        logits = self.head(x)  # (bsz, seq_len, vocab_size)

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
            logits = logits[:, -1, :]  # (bsz, vocab_size)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx
