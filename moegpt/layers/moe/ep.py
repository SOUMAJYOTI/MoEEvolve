import math
import os
import re
import torch
import torch.distributed as dist
import torch.nn as nn

def ep_enabled() -> bool:
    return os.environ.get('MOEEVOLVE_EP', '0') == '1'

def ep_world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return (dist.get_world_size(), dist.get_rank())
    return (1, 0)

class AllToAllTokenDispatcher:

    def __init__(self, n_experts: int, topk: int, group=None):
        (self.n_experts, self.topk, self.group) = (n_experts, topk, group)
        self.ep_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        assert n_experts % self.ep_size == 0, f'n_experts {n_experts} % ep_size {self.ep_size} != 0'
        self.e_local = n_experts // self.ep_size

    def _local_reorder(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        token_indices_experts_sorted_N = torch.argsort(topk_expert_ids_TK.view(-1), stable=True)
        topk_scores_experts_sorted_N = topk_scores_TK.view(-1)[token_indices_experts_sorted_N]
        token_indices_experts_sorted_N = token_indices_experts_sorted_N // self.topk
        routed_input_ND = x_TD[token_indices_experts_sorted_N]
        return (routed_input_ND, token_indices_experts_sorted_N, topk_scores_experts_sorted_N)

    @staticmethod
    def _a2a_autograd(x, output_splits, input_splits, group):
        from torch.distributed.nn.functional import all_to_all_single
        out = x.new_empty(int(sum(output_splits)), *x.shape[1:])
        return all_to_all_single(out, x, output_split_sizes=list(output_splits), input_split_sizes=list(input_splits), group=group)

    def dispatch(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
        (ep, e) = (self.ep_size, self.e_local)
        (routed_input_ND, tok_sorted_N, scores_sorted_N) = self._local_reorder(x_TD, topk_scores_TK, topk_expert_ids_TK)
        with torch.no_grad():
            num_local_tokens_per_expert_E = torch.bincount(topk_expert_ids_TK.reshape(-1), minlength=self.n_experts)
            recv_counts = torch.empty_like(num_local_tokens_per_expert_E)
            dist.all_to_all_single(recv_counts, num_local_tokens_per_expert_E.contiguous(), group=self.group)
            input_splits = num_local_tokens_per_expert_E.view(ep, e).sum(1).tolist()
            output_splits = recv_counts.view(ep, e).sum(1).tolist()
            num_global_tokens_per_local_expert_E = recv_counts.reshape(-1)
        routed_input_RD = self._a2a_autograd(routed_input_ND, output_splits, input_splits, self.group)
        (input_shape, routed_input_RD, permuted_indices, counts_e) = self._permute(routed_input_RD, num_global_tokens_per_local_expert_E)
        meta = dict(tok_sorted_N=tok_sorted_N, scores_sorted_N=scores_sorted_N, input_shape=input_shape, permuted_indices=permuted_indices, input_splits=input_splits, output_splits=output_splits)
        return (routed_input_RD, counts_e, meta)

    def _permute(self, routed_input_RD, num_global_tokens_per_local_expert_E):
        (ep, e) = (self.ep_size, self.e_local)
        device = num_global_tokens_per_local_expert_E.device
        total = routed_input_RD.shape[0]
        t_mat = num_global_tokens_per_local_expert_E.view(ep, e)
        input_starts = (num_global_tokens_per_local_expert_E.cumsum(0) - num_global_tokens_per_local_expert_E).view(ep, e)
        segment_lens = t_mat.t().reshape(-1)
        input_starts = input_starts.t().reshape(-1)
        seg_ids = torch.arange(segment_lens.shape[0], device=device).repeat_interleave(segment_lens, output_size=total)
        output_starts = segment_lens.cumsum(0) - segment_lens
        permuted_indices = input_starts[seg_ids] + torch.arange(seg_ids.shape[0], device=device) - output_starts[seg_ids]
        return (routed_input_RD.shape, routed_input_RD[permuted_indices, :], permuted_indices, t_mat.sum(0))

    @staticmethod
    def _unpermute(routed_output_RD, input_shape, permuted_indices):
        out = routed_output_RD.new_empty(input_shape)
        out[permuted_indices, :] = routed_output_RD
        return out

    def combine(self, routed_output_RD, meta, x_TD):
        routed_output_RD = self._unpermute(routed_output_RD, meta['input_shape'], meta['permuted_indices'])
        routed_output_RD = self._a2a_autograd(routed_output_RD, meta['input_splits'], meta['output_splits'], self.group)
        out_TD = torch.zeros_like(x_TD)
        weighted = routed_output_RD.to(torch.float32) * meta['scores_sorted_N'].reshape(-1, 1)
        out_TD.index_add_(0, meta['tok_sorted_N'], weighted.to(out_TD.dtype))
        return out_TD

def pad_expert_major(routed_RD: torch.Tensor, counts_e: torch.Tensor, bucket: int=128):
    e = counts_e.numel()
    cap = int(counts_e.max().item()) if e else 0
    cap = max(bucket, (cap + bucket - 1) // bucket * bucket)
    e_idx = torch.arange(e, device=routed_RD.device).repeat_interleave(counts_e, output_size=routed_RD.shape[0])
    starts = counts_e.cumsum(0) - counts_e
    slot = torch.arange(routed_RD.shape[0], device=routed_RD.device) - starts[e_idx]
    buf = routed_RD.new_zeros(e, cap, routed_RD.shape[1])
    buf[e_idx, slot] = routed_RD
    return (buf, e_idx, slot)

class GroupedExperts(nn.Module):

    def __init__(self, n_experts: int, d_model: int, hidden: int, dropout: float=0.0):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.hidden = hidden
        self.w1_EHD = nn.Parameter(torch.empty(n_experts, hidden, d_model))
        self.w2_EHD = nn.Parameter(torch.empty(n_experts, hidden, d_model))
        self.w3_EDH = nn.Parameter(torch.empty(n_experts, d_model, hidden))
        self.w3_EDH._is_residual = True
        for p in (self.w1_EHD, self.w2_EHD, self.w3_EDH):
            p._is_grouped_expert = True
        self.dropout = nn.Dropout(dropout)
        (self.ep_size, self.ep_rank, self.n_experts_global) = (1, 0, n_experts)
        self.reset_parameters()

    @torch.no_grad()
    def shard(self, ep_size: int, rank: int) -> 'GroupedExperts':
        assert self.n_experts % ep_size == 0
        el = self.n_experts // ep_size
        sl = slice(rank * el, (rank + 1) * el)
        for name in ('w1_EHD', 'w2_EHD', 'w3_EDH'):
            full = getattr(self, name)
            local = nn.Parameter(full.data[sl].clone())
            local._is_grouped_expert = True
            local._ep_local = True
            setattr(self, name, local)
        (self.ep_size, self.ep_rank, self.n_experts_global) = (ep_size, rank, self.n_experts)
        self.n_experts = el
        return self

    def reset_parameters(self):
        for p in (self.w1_EHD, self.w2_EHD, self.w3_EDH):
            nn.init.kaiming_uniform_(p, a=5 ** 0.5)

    def forward(self, dispatch: torch.Tensor) -> torch.Tensor:
        (w1, w2, w3) = (self.w1_EHD, self.w2_EHD, self.w3_EDH)
        h = torch.bmm(dispatch, w1.transpose(1, 2))
        g = torch.bmm(dispatch, w2.transpose(1, 2))
        silu = g * torch.sigmoid(g)
        out = torch.bmm(h * silu, w3.transpose(1, 2))
        return self.dropout(out)

    def forward_blocks(self, x_blocks: torch.Tensor, block_expert: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled():
            try:
                dt = torch.get_autocast_dtype(x_blocks.device.type)
            except (AttributeError, RuntimeError):
                dt = torch.get_autocast_gpu_dtype()
        else:
            dt = x_blocks.dtype
        w1 = self.w1_EHD.to(dt)[block_expert]
        w2 = self.w2_EHD.to(dt)[block_expert]
        w3 = self.w3_EDH.to(dt)[block_expert]
        xb = x_blocks.to(dt)
        h = torch.bmm(xb, w1.transpose(1, 2))
        g = torch.bmm(xb, w2.transpose(1, 2))
        silu = g * torch.sigmoid(g)
        out = torch.bmm(h * silu, w3.transpose(1, 2))
        return self.dropout(out)

    def forward_gmm(self, x_rows: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
        from .gmm import grouped_swiglu
        dt = x_rows.dtype
        out = grouped_swiglu(x_rows, self.w1_EHD.to(dt), self.w2_EHD.to(dt), self.w3_EDH.to(dt), sizes)
        return self.dropout(out)

def convert_modulelist_state_dict(state_dict: dict) -> dict:
    pat = re.compile('^(?:(.*)\\.)?experts\\.(\\d+)\\.swiglu\\.(w[123])\\.weight$')
    stacks: dict = {}
    out = {}
    for (k, v) in state_dict.items():
        m = pat.match(k)
        if m is None:
            out[k] = v
            continue
        (prefix, e, w) = (m.group(1) or '', int(m.group(2)), m.group(3))
        stacks.setdefault((prefix, w), {})[e] = v
    for ((prefix, w), per_e) in stacks.items():
        E = max(per_e) + 1
        assert sorted(per_e) == list(range(E)), f'{prefix}: missing experts for {w}'
        name = {'w1': 'w1_EHD', 'w2': 'w2_EHD', 'w3': 'w3_EDH'}[w]
        key = f'{prefix}.grouped.{name}' if prefix else f'grouped.{name}'
        out[key] = torch.stack([per_e[e] for e in range(E)], dim=0)
    return out
