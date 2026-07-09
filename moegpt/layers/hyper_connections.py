"""Hyper-connections: learned width/depth residual mixing across r branches.

Replaces the standard residual with a HyperNetwork that mixes r parallel
branches (static, or input-dependent when ``dynamic=True``). Used by
HyperTransformerBlock / HyperGPTModel.
"""

import torch
from torch import nn


class HyperNetwork(nn.Module):
    def __init__(self, num_branches, dim, layer_id, dynamic=False):
        super().__init__()

        self.num_branches = num_branches
        self.layer_id = layer_id
        self.dynamic = dynamic

        self.static_beta = nn.Parameter(torch.ones((self.num_branches)))

        init_alpha0 = torch.zeros((self.num_branches, 1))
        init_alpha0[layer_id % num_branches, 0] = 1.
        self.static_alpha = nn.Parameter(torch.cat([init_alpha0, torch.eye((num_branches))], dim=1))

        if self.dynamic:
            self.dynamic_alpha_fn = nn.Parameter(torch.zeros((dim, num_branches + 1)))
            self.dynamic_alpha_scale = nn.Parameter(torch.ones(1,) * 0.01)
            self.dynamic_beta_fn = nn.Parameter(torch.zeros((dim, ), ))
            self.dynamic_beta_scale = nn.Parameter(torch.ones(1,) * 0.01)
            self.layer_norm = nn.LayerNorm(dim)

    def width_connection(self, h):
        # h: [B, T, r, d]
        if self.dynamic:
            norm_h = self.layer_norm(h)
            wc_weight = norm_h @ self.dynamic_alpha_fn   # [B, T, r, r+1]
            wc_weight = torch.tanh(wc_weight)
            dynamic_alpha = wc_weight * self.dynamic_alpha_scale
            alpha = dynamic_alpha + self.static_alpha[None, None, ...]

            dc_weight = norm_h @ self.dynamic_beta_fn    # [B, T, r]
            dc_weight = torch.tanh(dc_weight)
            dynamic_beta = dc_weight * self.dynamic_beta_scale
            beta = dynamic_beta + self.static_beta[None, None, ...]
        else:
            alpha = self.static_alpha[None, None, ...]   # [1, 1, r, r+1]
            beta = self.static_beta[None, None, ...]     # [1, 1, r]

        # width connection: [B, T, r+1, d]
        mix_h = alpha.transpose(-1, -2) @ h
        return mix_h, beta

    def depth_connection(self, mix_h, h_o, beta):
        # h_o: [B, T, d]; beta: [B, T, r] or [1, 1, r]; mix_h: [B, T, r+1, d]
        h = torch.einsum("bld,blr->blrd", h_o, beta) + mix_h[..., 1:, :]
        return h
