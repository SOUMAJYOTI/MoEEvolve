from __future__ import annotations
import math
import os
from typing import TYPE_CHECKING, Optional, Tuple
import torch
from torch import nn
from torch.nn import functional as F
from ..norm import rms_norm_no_scale
from .gated import _use_sdpa, collect_attn_sink_stats, sdpa_with_sink
if TYPE_CHECKING:
    from ...models.config import GPTConfig
try:
    from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined as _triton_ssd_combined
except Exception:
    _triton_ssd_combined = None

def _use_mamba_kernels() -> bool:
    return _triton_ssd_combined is not None and os.environ.get('MOEGPT_MAMBA_KERNELS', '1') == '1'

def resolve_mamba2_geometry(d_model: int, expand: int=2, head_dim: int=64, n_groups: int=8) -> Tuple[int, int, int, int]:
    intermediate_size = int(expand) * int(d_model)
    head_dim_eff = math.gcd(intermediate_size, int(head_dim))
    num_heads = intermediate_size // head_dim_eff
    n_groups_eff = math.gcd(num_heads, int(n_groups))
    return (intermediate_size, num_heads, head_dim_eff, n_groups_eff)

def is_mamba2_full_attn_layer(layer_id: Optional[int], every: Optional[int]=4, *, pattern: Optional[str]=None, n_layers: Optional[int]=None) -> bool:
    if layer_id is None:
        return False
    if pattern is not None:
        from ...models.config import normalize_mamba2_hybrid_pattern, resolve_mamba2_hybrid_flags
        clean = normalize_mamba2_hybrid_pattern(pattern)
        assert clean is not None
        total = n_layers if n_layers is not None else max(len(clean), layer_id + 1)
        if n_layers is None and total % len(clean) != 0:
            total = (total // len(clean) + 1) * len(clean)
        return resolve_mamba2_hybrid_flags(total, every=every, pattern=clean)[layer_id]
    if every is None:
        return False
    if every <= 1:
        return True
    return (layer_id + 1) % every == 0


def is_config_mamba2_full_attn_layer(config, layer_id: Optional[int]) -> bool:
    if layer_id is None:
        return False
    from ...routing.base import resolve_hybrid_full_attn_flags
    flags = resolve_hybrid_full_attn_flags(config)
    if 0 <= layer_id < len(flags):
        return flags[layer_id]
    return is_mamba2_full_attn_layer(layer_id, config.get('mamba2_full_attn_every', 4), pattern=config.get('mamba2_hybrid_pattern', None))

class NemotronHRMSNormGated(nn.Module):

    def __init__(self, hidden_size: int, group_size: int, eps: float=1e-05) -> None:
        super().__init__()
        if hidden_size % group_size != 0:
            raise ValueError(f'hidden_size ({hidden_size}) must be divisible by group_size ({group_size})')
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)
        self.group_size = int(group_size)

    def forward(self, hidden_states: torch.Tensor, gate: Optional[torch.Tensor]=None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        h = hidden_states.to(torch.float32)
        if gate is not None:
            h = h * F.silu(gate.to(torch.float32))
        (*prefix_dims, last_dim) = h.shape
        group_count = last_dim // self.group_size
        h_group = h.view(*prefix_dims, group_count, self.group_size)
        variance = h_group.pow(2).mean(-1, keepdim=True)
        h_group = h_group * torch.rsqrt(variance + self.variance_epsilon)
        h = h_group.view(*prefix_dims, last_dim)
        return (self.weight.to(torch.float32) * h).to(input_dtype)

def exp_segment_sum(input_tensor: torch.Tensor) -> torch.Tensor:
    chunk_size = input_tensor.size(-1)
    x = input_tensor[..., None].expand(*input_tensor.size(), chunk_size)
    tril_strict = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=-1)
    segsum = torch.cumsum(x.masked_fill(~tril_strict, 0.0), dim=-2)
    tril_diag = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool), diagonal=0)
    return torch.exp(segsum.masked_fill(~tril_diag, 0.0).clamp(max=0.0)).masked_fill(~tril_diag, 0.0)

@torch.no_grad()
def mamba2_recurrent_reference(hidden_states: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D: Optional[torch.Tensor]=None, dt_bias: Optional[torch.Tensor]=None, dt_softplus: bool=True, dt_limit: Tuple[float, float]=(0.0, float('inf')), initial_states: Optional[torch.Tensor]=None, return_final_states: bool=False):
    (bsz, seq_len, num_heads, head_dim) = hidden_states.shape
    num_groups = B.shape[2]
    state_size = B.shape[3]
    heads_per_group = num_heads // num_groups
    x_f = hidden_states.float()
    dt_f = dt.float()
    if dt_bias is not None:
        dt_f = dt_f + dt_bias.float()
    if dt_softplus:
        dt_f = F.softplus(dt_f)
    dt_f = torch.clamp(dt_f, min=dt_limit[0], max=dt_limit[1])
    A_f = A.float()
    B_h = B.float().repeat_interleave(heads_per_group, dim=2)
    C_h = C.float().repeat_interleave(heads_per_group, dim=2)
    D_f = D.float() if D is not None else None
    state = initial_states.float().clone() if initial_states is not None else x_f.new_zeros(bsz, num_heads, head_dim, state_size)
    outputs = torch.empty_like(x_f)
    for t in range(seq_len):
        dt_t = dt_f[:, t]
        dA_t = torch.exp(dt_t * A_f[None, :])[..., None, None]
        dB_t = dt_t[..., None, None] * B_h[:, t, :, None, :]
        state = state * dA_t + dB_t * x_f[:, t, :, :, None]
        y_t = torch.einsum('bhpn,bhn->bhp', state, C_h[:, t])
        if D_f is not None:
            y_t = y_t + x_f[:, t] * D_f[None, :, None]
        outputs[:, t] = y_t
    if return_final_states:
        return (outputs, state)
    return outputs

def mamba2_ssd_chunk(hidden_states: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, chunk_size: int=128, D: Optional[torch.Tensor]=None, dt_bias: Optional[torch.Tensor]=None, initial_states: Optional[torch.Tensor]=None, dt_softplus: bool=True, dt_limit: Tuple[float, float]=(0.0, float('inf')), return_final_states: bool=False):
    (bsz, seq_len, num_heads, head_dim) = hidden_states.shape
    num_groups = B.shape[2]
    state_size = B.shape[3]
    heads_per_group = num_heads // num_groups
    out_dtype = hidden_states.dtype
    mm_dtype = hidden_states.dtype if hidden_states.is_cuda and hidden_states.dtype in (torch.bfloat16, torch.float16) else torch.float32
    eff_chunk = min(int(chunk_size), seq_len) if seq_len > 0 else int(chunk_size)
    pad_size = -seq_len % eff_chunk
    tp = seq_len + pad_size
    n_chunks = tp // eff_chunk
    dt_f = dt.float()
    if dt_bias is not None:
        dt_f = dt_f + dt_bias.float()
    if dt_softplus:
        dt_f = F.softplus(dt_f)
    dt_f = torch.clamp(dt_f, min=dt_limit[0], max=dt_limit[1])
    x_f = hidden_states.float()
    D_residual = D.float()[None, None, :, None] * x_f if D is not None else None
    x_dt = x_f * dt_f[..., None]
    dA = dt_f * A.float()[None, None, :]
    if pad_size > 0:
        x_dt = F.pad(x_dt, (0, 0, 0, 0, 0, pad_size))
        dA = F.pad(dA, (0, 0, 0, pad_size))
        B = F.pad(B, (0, 0, 0, 0, 0, pad_size))
        C = F.pad(C, (0, 0, 0, 0, 0, pad_size))
    dA_c = dA.view(bsz, n_chunks, eff_chunk, num_heads).permute(0, 3, 1, 2).contiguous()
    A_cumsum = torch.cumsum(dA_c, dim=-1)
    x_c = x_dt.view(bsz, n_chunks, eff_chunk, num_heads, head_dim).permute(0, 1, 3, 2, 4).contiguous()
    B_c = B.view(bsz, n_chunks, eff_chunk, num_groups, state_size).permute(0, 1, 3, 2, 4).contiguous()
    C_c = C.view(bsz, n_chunks, eff_chunk, num_groups, state_size).permute(0, 1, 3, 2, 4).contiguous()
    L_mat = exp_segment_sum(dA_c)
    decay_states = L_mat[..., -1, :].contiguous()
    G_mat = torch.matmul(C_c.to(mm_dtype), B_c.to(mm_dtype).transpose(-1, -2)).float()
    M_mm = (G_mat.unsqueeze(3) * L_mat.permute(0, 2, 1, 3, 4).view(bsz, n_chunks, num_groups, heads_per_group, eff_chunk, eff_chunk)).reshape(bsz, n_chunks, num_heads, eff_chunk, eff_chunk).to(mm_dtype)
    del L_mat, G_mat
    Y_diag = torch.matmul(M_mm, x_c.to(mm_dtype)).float()
    x_dec = x_c * decay_states.permute(0, 2, 1, 3).unsqueeze(-1)
    B_h = B_c.to(mm_dtype).unsqueeze(3).expand(bsz, n_chunks, num_groups, heads_per_group, eff_chunk, state_size).reshape(bsz, n_chunks, num_heads, eff_chunk, state_size)
    states = torch.matmul(x_dec.to(mm_dtype).transpose(-1, -2), B_h).float()
    prev_state = initial_states[:, None].to(dtype=torch.float32, device=states.device) if initial_states is not None else states.new_zeros(bsz, 1, num_heads, head_dim, state_size)
    states_padded = torch.cat([prev_state, states], dim=1)
    chunk_ends = F.pad(dA_c.sum(dim=-1), (1, 0))
    decay_chunk = exp_segment_sum(chunk_ends)
    new_states = torch.einsum('bhzc,bchpn->bzhpn', decay_chunk, states_padded)
    (states_start, final_state) = (new_states[:, :-1], new_states[:, -1])
    C_h = C_c.to(mm_dtype).unsqueeze(3).expand(bsz, n_chunks, num_groups, heads_per_group, eff_chunk, state_size).reshape(bsz, n_chunks, num_heads, eff_chunk, state_size)
    C_times_states = torch.matmul(C_h, states_start.to(mm_dtype).transpose(-1, -2)).float()
    state_decay_out = torch.exp(A_cumsum.clamp(max=0.0)).permute(0, 2, 1, 3).unsqueeze(-1)
    Y_off = C_times_states * state_decay_out
    out = (Y_diag + Y_off).permute(0, 1, 3, 2, 4).reshape(bsz, tp, num_heads, head_dim)
    if pad_size > 0:
        out = out[:, :seq_len]
    if D_residual is not None:
        out = out + D_residual
    out = out.to(out_dtype)
    if return_final_states:
        return (out, final_state)
    return out
_COMPILED_SSD_FN = None

def _get_compiled_ssd_chunk():
    global _COMPILED_SSD_FN
    if _COMPILED_SSD_FN is None:
        _COMPILED_SSD_FN = torch.compile(mamba2_ssd_chunk, dynamic=False)
    return _COMPILED_SSD_FN

class NemotronHMamba2Mixer(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        d = config.d_model
        expand = int(getattr(config, 'mamba2_expand', 2))
        req_head_dim = int(getattr(config, 'mamba2_head_dim', 64))
        req_groups = int(getattr(config, 'mamba2_n_groups', 8))
        (inter, num_heads, head_dim, n_groups) = resolve_mamba2_geometry(d, expand=expand, head_dim=req_head_dim, n_groups=req_groups)
        self.d_model = d
        self.hidden_size = d
        self.expand = expand
        self.intermediate_size = inter
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.n_groups = n_groups
        self.ssm_state_size = int(getattr(config, 'mamba2_state_size', 128))
        self.conv_kernel_size = int(getattr(config, 'mamba2_conv_kernel', 4))
        self.chunk_size = int(getattr(config, 'mamba2_chunk_size', 128))
        self.time_step_limit: Tuple[float, float] = (0.0, float('inf'))
        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        projection_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = nn.Linear(d, projection_size, bias=False)
        self.conv1d = nn.Conv1d(in_channels=self.conv_dim, out_channels=self.conv_dim, bias=True, kernel_size=self.conv_kernel_size, groups=self.conv_dim, padding=self.conv_kernel_size - 1)
        self.conv1d.weight._no_weight_decay = True
        (dt_min, dt_max, dt_floor) = (0.001, 0.1, 0.0001)
        dt = torch.exp(torch.rand(self.num_heads, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True
        (a_min, a_max) = getattr(config, 'mamba2_a_init_range', (1.0, 16.0))
        A_init = torch.empty(self.num_heads, dtype=torch.float32).uniform_(float(a_min), float(a_max))
        self.A_log = nn.Parameter(torch.log(A_init))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.num_heads, dtype=torch.float32))
        self.D._no_weight_decay = True
        self.norm = NemotronHRMSNormGated(self.intermediate_size, group_size=self.intermediate_size // self.n_groups, eps=1e-05)
        self.out_proj = nn.Linear(self.intermediate_size, d, bias=False)
        self.out_proj._is_residual = True
        self.out_proj._is_attn_out = True
        self.out_proj.weight._is_attn_out_weight = True
        if self.expand != 1:
            self.out_proj._fan_in_mult = float(self.expand)
            self.out_proj.weight._mup_lr_div = float(self.expand)

    def forward(self, x: torch.Tensor, kv: Optional[torch.Tensor]=None) -> torch.Tensor:
        (bsz, seq_len, _) = x.shape
        dtype = x.dtype
        projected_states = self.in_proj(x)
        A = -torch.exp(self.A_log.float().clamp(max=20.0))
        if x.is_cuda and _use_mamba_kernels():
            return _triton_ssd_combined(projected_states, self.conv1d.weight.squeeze(1), self.conv1d.bias, self.dt_bias, A, D=self.D, chunk_size=self.chunk_size, activation='silu', rmsnorm_weight=self.norm.weight, rmsnorm_eps=self.norm.variance_epsilon, outproj_weight=self.out_proj.weight, outproj_bias=self.out_proj.bias, headdim=self.head_dim, ngroups=self.n_groups, norm_before_gate=False, dt_limit=self.time_step_limit, return_final_states=False)
        (gate, hidden_states_B_C, dt) = projected_states.split([self.intermediate_size, self.conv_dim, self.num_heads], dim=-1)
        conv_out = self.conv1d(hidden_states_B_C.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        conv_out = F.silu(conv_out)
        (x_ssm, B, C) = conv_out.split([self.intermediate_size, self.n_groups * self.ssm_state_size, self.n_groups * self.ssm_state_size], dim=-1)
        device_type = 'cuda' if x.is_cuda else 'cpu'
        ssd_fn = _get_compiled_ssd_chunk() if x.is_cuda and os.environ.get('MOEGPT_COMPILE_MAMBA2', '1') == '1' and (not torch.compiler.is_compiling()) else mamba2_ssd_chunk
        with torch.autocast(device_type=device_type, enabled=False):
            scan_out = ssd_fn(x_ssm.view(bsz, seq_len, self.num_heads, self.head_dim), dt, A, B.view(bsz, seq_len, self.n_groups, self.ssm_state_size), C.view(bsz, seq_len, self.n_groups, self.ssm_state_size), chunk_size=self.chunk_size, D=self.D, dt_bias=self.dt_bias, dt_softplus=True, dt_limit=self.time_step_limit)
        scan_out = scan_out.reshape(bsz, seq_len, self.intermediate_size)
        scan_out = self.norm(scan_out, gate)
        return self.out_proj(scan_out.to(dtype))

class NemotronHAttention(nn.Module):

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.d_model % config.n_heads == 0, 'd_model must be divisible by n_heads'
        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        n_kv = getattr(config, 'mamba2_n_kv_heads', None)
        self.num_kv_heads = self.num_heads if n_kv is None else int(n_kv)
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f'n_heads ({self.num_heads}) must be divisible by mamba2_n_kv_heads ({self.num_kv_heads})')
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.qk_norm = config.qk_norm
        self.q_proj = nn.Linear(self.d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.d_model, bias=False)
        self.o_proj._is_residual = True
        self.o_proj._is_attn_out = True
        self.o_proj.weight._is_attn_out_weight = True
        if getattr(config, 'attn_sink', False):
            self.sinks = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.sinks._no_weight_decay = True
        else:
            self.register_parameter('sinks', None)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.register_buffer('mask', torch.tril(torch.ones(config.context_window, config.context_window)).unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, kv: Optional[torch.Tensor]=None) -> torch.Tensor:
        (bsz, seq_len, _) = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = rms_norm_no_scale(q)
            k = rms_norm_no_scale(k)
        if self.num_kv_groups > 1:
            k = k[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim)
            k = k.reshape(bsz, self.num_heads, seq_len, self.head_dim)
            v = v[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim)
            v = v.reshape(bsz, self.num_heads, seq_len, self.head_dim)
        if getattr(self, 'collect_attn_stats', False):
            self.last_attn_stats = collect_attn_sink_stats(q, k, self.sinks, gate=None)
        ctx = sdpa_with_sink(q, k, v, self.sinks, dropout_p=self.attn_dropout.p if self.training else 0.0, attn_dropout=self.attn_dropout, mask=self.mask, use_sdpa=_use_sdpa())
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(ctx)
