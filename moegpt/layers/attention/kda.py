from __future__ import annotations
import math
from typing import TYPE_CHECKING, Optional
import torch
from torch import nn
from torch.nn import functional as F
if TYPE_CHECKING:
    from ...models.config import GPTConfig

@torch.no_grad()
def kda_recurrent_reference(q, k, v, g, beta, scale=None):
    (B, T, H, K) = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K ** (-0.5)
    (q, k, v, g, beta) = (x.float() for x in (q, k, v, g, beta))
    q = q * scale
    S = q.new_zeros(B, H, K, V)
    o = torch.zeros(B, T, H, V, dtype=torch.float32, device=q.device)
    for t in range(T):
        (q_t, k_t, v_t, g_t, b_t) = (q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t])
        S = S * g_t[..., None].exp()
        S = S + torch.einsum('bhk,bhv->bhkv', b_t[..., None] * k_t, v_t - (k_t[..., None] * S).sum(-2))
        o[:, t] = torch.einsum('bhk,bhkv->bhv', q_t, S)
    return o

def _decayed_gram(a, b, g, keep_diag: bool):
    C = a.shape[-2]
    cols = []
    for i in range(C):
        gi = g[..., i:i + 1, :]
        cols.append(torch.einsum('...cd,...d->...c', a * (g - gi).clamp(max=0.0).exp(), b[..., i, :]))
    M = torch.stack(cols, dim=-1)
    mask = torch.triu(torch.ones(C, C, dtype=torch.bool, device=a.device), diagonal=0 if not keep_diag else 1)
    return M.masked_fill(mask, 0.0)

def kda_chunk(q, k, v, g, beta, chunk_size: int=64, scale=None):
    (B, T, H, K) = q.shape
    V = v.shape[-1]
    if scale is None:
        scale = K ** (-0.5)
    C = min(chunk_size, T)
    pad = -T % C
    if pad:
        (q, k, v, g, beta) = (F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad)) if x.dim() > 3 else F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, g, beta))
    Tp = T + pad
    NT = Tp // C
    out_dtype = v.dtype
    (q, k, v, g, beta) = (x.float() for x in (q, k, v, g, beta))
    q = q.view(B, NT, C, H, K).permute(0, 3, 1, 2, 4) * scale
    k = k.view(B, NT, C, H, K).permute(0, 3, 1, 2, 4)
    v = v.view(B, NT, C, H, V).permute(0, 3, 1, 2, 4)
    g = g.view(B, NT, C, H, K).permute(0, 3, 1, 2, 4).cumsum(-2)
    beta = beta.view(B, NT, C, H).permute(0, 3, 1, 2)
    M = _decayed_gram(k, k, g, keep_diag=False) * beta[..., None]
    eye = torch.eye(C, dtype=torch.float32, device=q.device)
    Tm = torch.linalg.solve_triangular(eye + M, eye.expand_as(M), upper=False)
    Wm = Tm * beta[..., None, :]
    w = Wm @ (g.exp() * k)
    u = Wm @ v
    Aqk = _decayed_gram(q, k, g, keep_diag=True)
    S = q.new_zeros(B, H, K, V)
    outs = []
    for i in range(NT):
        (q_i, k_i, g_i, w_i, u_i, A_i) = (q[:, :, i], k[:, :, i], g[:, :, i], w[:, :, i], u[:, :, i], Aqk[:, :, i])
        v_i = u_i - w_i @ S
        outs.append(q_i * g_i.exp() @ S + A_i @ v_i)
        g_last = g_i[:, :, -1]
        S = S * g_last[..., None].exp() + ((g_last[:, :, None, :] - g_i).exp() * k_i).transpose(-1, -2) @ v_i
    o = torch.stack(outs, dim=2)
    o = o.permute(0, 2, 3, 1, 4).reshape(B, Tp, H, V)[:, :T]
    return o.to(out_dtype)

class ShortConv(nn.Module):

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, padding=kernel_size - 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        y = self.conv(x.transpose(1, 2))[..., :T].transpose(1, 2)
        return F.silu(y)

class KimiDeltaAttention(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        (d, H) = (config.d_model, config.n_heads)
        assert d % H == 0, 'd_model must be divisible by n_heads'
        (self.d_model, self.num_heads, self.head_dim) = (d, H, d // H)
        self.chunk_size = int(getattr(config, 'kda_chunk_size', 64))
        kernel = int(getattr(config, 'kda_conv_kernel', 4))
        K = self.head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.q_conv = ShortConv(d, kernel)
        self.k_conv = ShortConv(d, kernel)
        self.v_conv = ShortConv(d, kernel)
        self.f_a_proj = nn.Linear(d, K, bias=False)
        self.f_b_proj = nn.Linear(K, d, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.empty(H, dtype=torch.float32).uniform_(1, 16)))
        dt = torch.exp(torch.rand(d, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=0.0001)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.b_proj = nn.Linear(d, H, bias=False)
        self.g_a_proj = nn.Linear(d, K, bias=False)
        self.g_b_proj = nn.Linear(K, d, bias=False)
        self.o_norm_weight = nn.Parameter(torch.ones(K))
        self.o_proj = nn.Linear(d, d, bias=False)
        self.o_proj._is_residual = True
        self.o_proj._is_attn_out = True

    def gates(self, x: torch.Tensor):
        (B, T, _) = x.shape
        f = self.f_b_proj(self.f_a_proj(x)).float() + self.dt_bias
        log_a = -self.A_log.exp()[None, None, :, None] * F.softplus(f.view(B, T, self.num_heads, self.head_dim))
        beta = torch.sigmoid(self.b_proj(x).float())
        return (log_a, beta)

    def forward(self, x: torch.Tensor, kv: Optional[torch.Tensor]=None) -> torch.Tensor:
        (B, T, _) = x.shape
        (H, K) = (self.num_heads, self.head_dim)
        q = self.q_conv(self.q_proj(x)).view(B, T, H, K)
        k = self.k_conv(self.k_proj(x)).view(B, T, H, K)
        v = self.v_conv(self.v_proj(x)).view(B, T, H, K)
        (log_a, beta) = self.gates(x)
        gate = torch.sigmoid(self.g_b_proj(self.g_a_proj(x))).view(B, T, H, K)
        device_type = 'cuda' if x.is_cuda else 'cpu'
        with torch.autocast(device_type=device_type, enabled=False):
            q = F.normalize(q.float(), dim=-1)
            k = F.normalize(k.float(), dim=-1)
            o = kda_chunk(q, k, v.float(), log_a, beta, chunk_size=self.chunk_size)
            o = F.rms_norm(o, (K,), weight=self.o_norm_weight.float(), eps=1e-06)
        o = (o * gate.float()).to(x.dtype).reshape(B, T, self.d_model)
        return self.o_proj(o)
