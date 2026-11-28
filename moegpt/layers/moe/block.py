import math
import os
import torch
import torch.distributed as dist
_NVTX = os.environ.get('MOEGPT_NVTX', '0') == '1' and torch.cuda.is_available()
_EP_TRACE = os.environ.get('MOEEVOLVE_EP_TRACE', '')
import torch.nn as nn
import torch.nn.functional as F
from ..norm import RMSNorm
from .expert import Expert

def _nvtx_push(name):
    if _NVTX:
        torch.cuda.nvtx.range_push(name)

def _nvtx_pop():
    if _NVTX:
        torch.cuda.nvtx.range_pop()
from .router import Router

def _static_counts(ids: torch.Tensor, n: int) -> torch.Tensor:
    return torch.zeros(n, dtype=torch.long, device=ids.device).scatter_add_(0, ids, torch.ones_like(ids))

class MoEBlock(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.d_model = config.d_model
        self.n_experts = config.n_experts
        self.topk = config.topk
        self.n_shared = getattr(config, 'n_shared_experts', 0)
        self.expert_hidden = getattr(config, 'moe_expert_hidden', None)
        self.shared_hidden = getattr(config, 'shared_expert_hidden', None) or self.expert_hidden
        self.capacity_factor = getattr(config, 'moe_capacity_factor', 4.0)
        self.dropless = os.environ.get('MOEEVOLVE_DROPLESS', '0') == '1'
        self.expert_path = getattr(config, 'moe_expert_path', 'gmm') or 'gmm'
        self.block_rows = int(getattr(config, 'moe_block_rows', 64) or 64)
        if self.expert_path == 'gmm' and torch.cuda.is_available():
            from .gmm import have_kernel
            if not have_kernel():
                if os.environ.get('MOEEVOLVE_GMM_STRICT', '0') == '1':
                    raise RuntimeError('moe_expert_path=gmm on CUDA but the grouped_gemm extension is not importable (MOEEVOLVE_GMM_STRICT=1)')
                if not getattr(MoEBlock, '_gmm_fallback_warned', False):
                    print('[moe] WARNING: moe_expert_path=gmm but grouped_gemm is not importable on this CUDA box; falling back to the padded cf-4 path for every MoE layer (set MOEEVOLVE_GMM_STRICT=1 to error)', flush=True)
                    MoEBlock._gmm_fallback_warned = True
                self.expert_path = 'padded'
        self.router = Router(config.d_model, self.n_experts, self.topk, config=config)
        _cf = getattr(self.router.strategy, 'capacity_factor', None)
        if _cf is not None:
            self.capacity_factor = float(_cf)
        self.gate_mass_accum = None
        self.routed_scale = float(getattr(config, 'routed_scale', 1.0) or 1.0)
        self.n_null = int(self.router.n_null)
        self.k_eff = self.topk * self.n_experts / (self.n_experts + self.n_null)
        self.latent_dim = getattr(config, 'moe_latent_dim', None)
        self.expert_dim = self.latent_dim or self.d_model
        if self.latent_dim is not None:
            self.latent_down = nn.Linear(self.d_model, self.latent_dim, bias=False)
            self.latent_norm = RMSNorm(self.latent_dim)
            self.latent_up = nn.Linear(self.latent_dim, self.d_model, bias=False)
            self.latent_up._is_residual = True
        else:
            self.latent_down = self.latent_norm = self.latent_up = None
        from .ep import AllToAllTokenDispatcher, GroupedExperts, ep_enabled, ep_world
        _eh = self.expert_hidden if self.expert_hidden is not None else int(4 * self.expert_dim / 3)
        self.grouped = GroupedExperts(self.n_experts, self.expert_dim, _eh, dropout=config.dropout)
        (self._ep_size, self._ep_rank) = ep_world() if ep_enabled() else (1, 0)
        self._ep = self._ep_size > 1
        self._ep_dispatcher = None
        if self._ep:
            if self.n_null > 0:
                raise NotImplementedError('null_experts is not supported under expert parallelism (MOEEVOLVE_EP=1)')
            self.grouped.shard(self._ep_size, self._ep_rank)
            self._ep_dispatcher = AllToAllTokenDispatcher(self.n_experts, self.topk)
            _inv = 1.0 / self._ep_size
            for _p in self.grouped.parameters():
                _p.register_hook(lambda g, _inv=_inv: None if g is None else g * _inv)
        self.shared_experts = nn.ModuleList([Expert(config, hidden_dim=self.shared_hidden) for _ in range(self.n_shared)])
        self.aux_loss_coeff = config.moe_aux_loss_coeff
        self.router_z_loss_weight = float(getattr(config, 'router_z_loss_weight', 0.0) or 0.0)
        self.aux_loss: torch.Tensor = torch.tensor(0.0)
        self._starved_count_t = None
        self.starved_threshold = 0.05
        self.collect_stats: bool = False
        self.last_stats = None
        self.tok_per_expert = None
        self.tok_per_expert_accum = None
        from ...utils.expert_metrics import ExposureState
        self.exposure = ExposureState(self.n_experts)
        self.dispatched_accum = None
        self.out_rms_per_expert = None
        self.gate_mean_per_expert = None
        self.update_ratio_per_expert = None
        self.spec_probe = None
        self._layer_index = -1
        self.expert_mask = None
        self.null_slots_accum = None

    @property
    def starved_count(self) -> int:
        t = self._starved_count_t
        return 0 if t is None else int(t.item())

    def _load_balancing_loss(self, router_logits: torch.Tensor, indices: torch.Tensor, n_tokens: int) -> torch.Tensor:
        probs = F.softmax(router_logits, dim=-1)
        one_hot = F.one_hot(indices, self.n_experts).float()
        tokens_per_expert = one_hot.sum(dim=1).sum(dim=0)
        f = tokens_per_expert / n_tokens
        p = probs.mean(dim=0)
        return self.n_experts * (f * p).sum()

    def _seq_load_balancing_loss(self, router_logits, indices, B, T):
        E = self.n_experts
        probs = F.softmax(router_logits, dim=-1).reshape(B, T, E)
        one_hot = F.one_hot(indices.reshape(B, T, self.topk), E).float()
        f = one_hot.sum(dim=2).sum(dim=1) / T
        p = probs.mean(dim=1)
        return E * (f * p).sum(dim=-1).mean()

    def _ep_forward(self, routed_in, flat_gates, flat_indices):
        from .ep import pad_expert_major
        if _EP_TRACE:
            MoEBlock._ep_calls = getattr(MoEBlock, '_ep_calls', 0) + 1
            with open(os.path.join(_EP_TRACE, f'ep_trace_rank{self._ep_rank}.txt'), 'a') as _f:
                _f.write(f"call{MoEBlock._ep_calls} phase={os.environ.get('_EP_PHASE', '?')} training={self.training} grad={torch.is_grad_enabled()} N={routed_in.shape[0]}\n")
        _nvtx_push('moe.dispatch')
        (routed_RD, counts_e, meta) = self._ep_dispatcher.dispatch(routed_in, flat_gates, flat_indices)
        if self.expert_path == 'gmm':
            _nvtx_pop()
            return self._ep_forward_gmm(routed_RD, counts_e, meta, routed_in)
        (buf, e_idx, slot) = pad_expert_major(routed_RD, counts_e)
        _nvtx_pop()
        _nvtx_push('moe.experts')
        expert_outs = self.grouped(buf)
        if self.expert_mask is not None:
            el = expert_outs.shape[0]
            expert_outs = expert_outs * self.expert_mask.to(expert_outs.dtype)[self._ep_rank * el:(self._ep_rank + 1) * el, None, None]
        if self.collect_stats:
            with torch.no_grad():
                from ...utils.expert_metrics import per_expert_output_rms, vector_summary
                keep_mask = torch.zeros(expert_outs.shape[0], expert_outs.shape[1], dtype=torch.bool, device=expert_outs.device)
                keep_mask[e_idx, slot] = True
                self.out_rms_per_expert = per_expert_output_rms(expert_outs, keep_mask, self.grouped.n_experts_global, self._ep_rank)
                self.last_stats.update(vector_summary('out_rms', self.out_rms_per_expert))
        out_RD = expert_outs[e_idx, slot]
        _nvtx_pop()
        _nvtx_push('moe.combine')
        flat_outputs = self._ep_dispatcher.combine(out_RD, meta, routed_in)
        _nvtx_pop()
        return flat_outputs

    def _ep_forward_gmm(self, routed_RD, counts_e, meta, routed_in):
        from .gmm import have_kernel
        ALIGN = 8
        e = int(counts_e.numel())
        R = int(routed_RD.shape[0])
        Dx = int(routed_RD.shape[1])
        sizes = (counts_e + (ALIGN - 1)) // ALIGN * ALIGN
        starts = sizes.cumsum(0) - sizes
        e_idx = torch.arange(e, device=routed_RD.device).repeat_interleave(counts_e, output_size=R)
        real_starts = counts_e.cumsum(0) - counts_e
        slot = torch.arange(R, device=routed_RD.device) - real_starts[e_idx]
        pos = starts[e_idx] + slot
        R_pad = int(sizes.sum().item())
        dt = torch.bfloat16 if routed_RD.is_cuda and have_kernel() else routed_RD.dtype
        x_rows = routed_RD.new_zeros(R_pad, Dx, dtype=dt)
        x_rows[pos] = routed_RD.to(dt)
        _nvtx_push('moe.experts')
        out_rows = self.grouped.forward_gmm(x_rows, sizes)
        if self.expert_mask is not None:
            el = e
            row_mask = self.expert_mask.to(out_rows.dtype)[self._ep_rank * el:(self._ep_rank + 1) * el].repeat_interleave(sizes, output_size=R_pad)
            out_rows = out_rows * row_mask[:, None]
        out_RD = out_rows[pos].to(routed_RD.dtype)
        if self.collect_stats:
            with torch.no_grad():
                from ...utils.expert_metrics import per_expert_output_rms_rows, vector_summary
                self.out_rms_per_expert = per_expert_output_rms_rows(out_RD, e_idx, counts_e, self.grouped.n_experts_global, self._ep_rank)
                self.last_stats.update(vector_summary('out_rms', self.out_rms_per_expert))
        _nvtx_pop()
        _nvtx_push('moe.combine')
        flat_outputs = self._ep_dispatcher.combine(out_RD, meta, routed_in)
        _nvtx_pop()
        return flat_outputs

    def _blocks_forward(self, routed_in, flat_gates, dispatch_ids, is_null, N, nb):
        (E, K, BS) = (self.n_experts, self.topk, self.block_rows)
        Dx = routed_in.shape[1]
        dev = routed_in.device
        assign_expert = dispatch_ids.reshape(-1)
        assign_token = torch.arange(N, device=dev).repeat_interleave(K)
        assign_gate = flat_gates.reshape(-1)
        _nvtx_push('moe.dispatch')
        order = torch.argsort(assign_expert, stable=True)
        sorted_expert = assign_expert[order]
        counts_nb = _static_counts(sorted_expert, nb)
        counts = counts_nb[:E]
        first_idx = torch.zeros(nb + 1, dtype=torch.long, device=dev)
        first_idx[1:] = torch.cumsum(counts_nb, dim=0)
        slot_sorted = torch.arange(sorted_expert.numel(), device=dev) - first_idx[sorted_expert]
        slot = torch.empty_like(slot_sorted)
        slot[order] = slot_sorted
        blocks_e = (counts + (BS - 1)) // BS
        cum_blocks = torch.cumsum(blocks_e, dim=0)
        row_start_e = (cum_blocks - blocks_e) * BS
        Nb = (N * K + BS - 1) // BS + E
        block_expert = torch.searchsorted(cum_blocks, torch.arange(Nb, device=dev), right=True).clamp_(max=E - 1)
        keep = assign_expert < E
        if self.training:
            with torch.no_grad():
                _disp = counts.float()
                self.dispatched_accum = _disp if self.dispatched_accum is None else self.dispatched_accum + _disp
        kept_e = assign_expert[keep]
        kept_slot = slot[keep]
        kept_tok = assign_token[keep]
        pos = row_start_e[kept_e] + kept_slot
        x_pad = routed_in.new_zeros(Nb * BS, Dx)
        x_pad[pos] = routed_in[kept_tok]
        _nvtx_pop()
        _nvtx_push('moe.experts')
        out_blocks = self.grouped.forward_blocks(x_pad.view(Nb, BS, Dx), block_expert)
        if self.expert_mask is not None:
            out_blocks = out_blocks * self.expert_mask.to(out_blocks.dtype)[block_expert][:, None, None]
        out_rows = out_blocks.reshape(Nb * BS, Dx)
        _nvtx_pop()
        _nvtx_push('moe.combine')
        flat_outputs = torch.zeros_like(routed_in)
        gathered = out_rows[pos]
        weighted = gathered * assign_gate[keep].unsqueeze(-1)
        flat_outputs.index_add_(0, kept_tok, weighted.to(flat_outputs.dtype))
        _nvtx_pop()
        if self.collect_stats:
            with torch.no_grad():
                cap = max(1, int(counts.max().item()))
                dense = out_rows.new_zeros(E, cap, Dx)
                dense[kept_e, kept_slot] = gathered
                self._collect_dispatch_stats(keep, dense, dispatch_ids if is_null is None else dispatch_ids.masked_fill(is_null, 0), slot, cap, N, is_null)
                self.last_stats['dropped_frac'] = 0.0
                from ...utils.expert_metrics import per_expert_output_rms, vector_summary
                keep_mask = torch.zeros(E, cap, dtype=torch.bool, device=dense.device)
                keep_mask[kept_e, kept_slot] = True
                self.out_rms_per_expert = per_expert_output_rms(dense, keep_mask, E, 0)
                self.last_stats.update(vector_summary('out_rms', self.out_rms_per_expert))
        return flat_outputs

    def _gmm_forward(self, routed_in, flat_gates, dispatch_ids, is_null, N, nb):
        (E, K) = (self.n_experts, self.topk)
        ALIGN = 8
        Dx = routed_in.shape[1]
        dev = routed_in.device
        assign_expert = dispatch_ids.reshape(-1)
        assign_token = torch.arange(N, device=dev).repeat_interleave(K)
        assign_gate = flat_gates.reshape(-1)
        _nvtx_push('moe.dispatch')
        order = torch.argsort(assign_expert, stable=True)
        sorted_expert = assign_expert[order]
        counts_nb = _static_counts(sorted_expert, nb)
        counts = counts_nb[:E]
        first_idx = torch.zeros(nb + 1, dtype=torch.long, device=dev)
        first_idx[1:] = torch.cumsum(counts_nb, dim=0)
        slot_sorted = torch.arange(sorted_expert.numel(), device=dev) - first_idx[sorted_expert]
        slot = torch.empty_like(slot_sorted)
        slot[order] = slot_sorted
        R = N * K + ALIGN * E
        sizes = (counts + (ALIGN - 1)) // ALIGN * ALIGN
        sizes = sizes.clone()
        sizes[E - 1] = R - sizes[:E - 1].sum()
        starts = torch.cumsum(sizes, dim=0) - sizes
        keep = assign_expert < E
        if self.training:
            with torch.no_grad():
                _disp = counts.float()
                self.dispatched_accum = _disp if self.dispatched_accum is None else self.dispatched_accum + _disp
        if is_null is None:
            (kept_e, kept_slot, kept_tok, kept_gate) = (assign_expert, slot, assign_token, assign_gate)
        else:
            (kept_e, kept_slot, kept_tok, kept_gate) = (assign_expert[keep], slot[keep], assign_token[keep], assign_gate[keep])
        pos = starts[kept_e] + kept_slot
        from .gmm import have_kernel
        dt = torch.bfloat16 if routed_in.is_cuda and have_kernel() else routed_in.dtype
        x_rows = routed_in.new_zeros(R, Dx, dtype=dt)
        x_rows[pos] = routed_in[kept_tok].to(dt)
        _nvtx_pop()
        _nvtx_push('moe.experts')
        out_rows = self.grouped.forward_gmm(x_rows, sizes)
        if self.expert_mask is not None:
            row_mask = self.expert_mask.to(out_rows.dtype).repeat_interleave(sizes, output_size=R)
            out_rows = out_rows * row_mask[:, None]
        _nvtx_pop()
        _nvtx_push('moe.combine')
        flat_outputs = torch.zeros_like(routed_in)
        gathered = out_rows[pos].to(routed_in.dtype)
        weighted = gathered * kept_gate.unsqueeze(-1)
        flat_outputs.index_add_(0, kept_tok, weighted.to(flat_outputs.dtype))
        _nvtx_pop()
        if self.collect_stats:
            with torch.no_grad():
                cap = max(1, int(counts.max().item()))
                dense = gathered.new_zeros(E, cap, Dx)
                dense[kept_e, kept_slot] = gathered
                self._collect_dispatch_stats(keep, dense, dispatch_ids if is_null is None else dispatch_ids.masked_fill(is_null, 0), slot, cap, N, is_null)
                self.last_stats['dropped_frac'] = 0.0
                from ...utils.expert_metrics import per_expert_output_rms, vector_summary
                keep_mask = torch.zeros(E, cap, dtype=torch.bool, device=dense.device)
                keep_mask[kept_e, kept_slot] = True
                self.out_rms_per_expert = per_expert_output_rms(dense, keep_mask, E, 0)
                self.last_stats.update(vector_summary('out_rms', self.out_rms_per_expert))
        return flat_outputs

    @torch.no_grad()
    def update_bias(self) -> None:
        counts = self.tok_per_expert_accum if self.tok_per_expert_accum is not None else self.tok_per_expert
        if counts is None:
            return
        counts = self.exposure.end_step(counts, self.dispatched_accum)
        gm = self.gate_mass_accum
        if gm is not None and dist.is_available() and dist.is_initialized():
            gm = gm.clone()
            dist.all_reduce(gm, op=dist.ReduceOp.SUM)
        self.router.strategy.last_step_stats = {'gate_mass': gm, 'step': int(getattr(self, '_opt_step', 0))}
        self._opt_step = int(getattr(self, '_opt_step', 0)) + 1
        self.router.strategy.update(counts)
        self.gate_mass_accum = None
        self.tok_per_expert_accum = None
        self.dispatched_accum = None
        if self.null_slots_accum is not None:
            ns = self.null_slots_accum.clone()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(ns, op=dist.ReduceOp.SUM)
            self.router.strategy.update_null(ns[0], ns[1])
            self.null_slots_accum = None

    @torch.no_grad()
    def _collect_router_stats(self, router_logits, flat_gates, tok_per_expert, N, is_null=None):
        (E, K) = (self.n_experts, self.topk)
        z = router_logits.float()
        load = tok_per_expert.float()
        f = load / load.sum().clamp(min=1.0)
        probs = F.softmax(z, dim=-1)
        if is_null is not None:
            k_real = (K - is_null.sum(dim=-1)).float()
            (null_frac, k_real_mean, k_real_std) = (float(is_null.float().mean()), float(k_real.mean()), float(k_real.std(unbiased=False)))
        else:
            (null_frac, k_real_mean, k_real_std) = (0.0, float(K), 0.0)
        self.last_stats = {'load_frac': [float(v) for v in f], 'load_max_ratio': float(load.max() / (self.k_eff * N / E)), 'load_cv': float(load.std(unbiased=False) / load.mean().clamp(min=1e-12)), 'load_entropy': float(-(f * (f + 1e-12).log()).sum() / math.log(E)) if E > 1 else 1.0, 'aux_loss': float(self.aux_loss.detach()), 'logit_absmean': float(z.abs().mean()), 'logit_absmax': float(z.abs().max()), 'logit_sat_frac': float((z.abs() > 4.0).float().mean()), 'zloss': float(torch.logsumexp(z, dim=-1).pow(2).mean()), 'gate_top1_prob': float(flat_gates.max(dim=-1).values.mean()), 'gate_selected_mass': float(flat_gates.sum(dim=-1).mean()), 'score_var': float(probs.var(dim=0, unbiased=False).mean()), 'dropped_frac': 0.0, 'expert_ortho': 0.0, 'id_gate_frac': float(getattr(self.router.strategy, 'last_gate_frac', 0.0)), 'id_bias_std': float(getattr(self.router.strategy, 'last_bias_std', 0.0)), 'id_gain_scale': float(getattr(self.router.strategy, 'last_gain_scale', 1.0)), 'null_frac': null_frac, 'k_real_mean': k_real_mean, 'k_real_std': k_real_std, 'null_bias': float(getattr(self.router.strategy, 'null_bias', 0.0))}

    @torch.no_grad()
    def _collect_dispatch_stats(self, keep, expert_outs, flat_indices, slot, capacity, N, is_null=None):
        K = self.topk
        if is_null is None:
            self.last_stats['dropped_frac'] = float(1.0 - keep.float().mean())
        else:
            real = ~is_null.reshape(-1)
            self.last_stats['dropped_frac'] = float((real & ~keep).float().sum() / real.float().sum().clamp(min=1.0))
        if K < 2:
            return
        n_sample = min(512, N)
        idx = torch.randperm(N, device=keep.device)[:n_sample]
        keep_s = keep.reshape(N, K)[idx]
        slot_s = slot.reshape(N, K)[idx].clamp(max=capacity - 1)
        outs = expert_outs[flat_indices[idx], slot_s].float()
        outs = outs / outs.norm(dim=-1, keepdim=True).clamp(min=1e-08)
        cos = torch.einsum('skd,sld->skl', outs, outs)
        pair = keep_s.unsqueeze(2) & keep_s.unsqueeze(1)
        pair = pair & ~torch.eye(K, dtype=torch.bool, device=keep.device)
        denom = pair.sum().clamp(min=1)
        self.last_stats['expert_ortho'] = float((cos.pow(2) * pair).sum() / denom)

    def forward(self, inputs):
        (B, T, D) = inputs.shape
        _nvtx_push('moe.route')
        (gates, indices, router_logits) = self.router(inputs)
        _nvtx_pop()
        N = B * T
        flat_inputs = inputs.reshape(N, D)
        flat_gates = gates.reshape(N, self.topk)
        flat_indices = indices.reshape(N, self.topk)
        if self.n_null > 0:
            is_null = flat_indices >= self.n_experts
            dispatch_ids = flat_indices.masked_fill(is_null, self.n_experts)
            nb = self.n_experts + 1
        else:
            is_null = None
            dispatch_ids = flat_indices
            nb = self.n_experts
        if self.latent_down is not None:
            _nvtx_push('moe.latent_down')
            routed_in = self.latent_norm(self.latent_down(flat_inputs))
            _nvtx_pop()
        else:
            routed_in = flat_inputs
        Dx = routed_in.shape[1]
        strat = self.router.strategy
        if strat.uses_batch_aux:
            self.aux_loss = self.aux_loss_coeff * self._load_balancing_loss(router_logits.reshape(N, -1), flat_indices, N)
        elif strat.uses_seq_aux:
            self.aux_loss = self.aux_loss_coeff * self._seq_load_balancing_loss(router_logits.reshape(N, -1), flat_indices, B, T)
        else:
            self.aux_loss = router_logits.new_zeros(())
        _extra = strat.extra_loss()
        if _extra is not None:
            self.aux_loss = self.aux_loss + _extra
        if self.router_z_loss_weight > 0:
            lse = torch.logsumexp(router_logits.reshape(N, -1)[:, :self.n_experts].float(), dim=-1)
            self.aux_loss = self.aux_loss + self.router_z_loss_weight * (lse ** 2).mean()
        with torch.no_grad():
            tok_per_expert = _static_counts(dispatch_ids.reshape(-1), nb)[:self.n_experts].float()
            self.tok_per_expert = tok_per_expert
            if is_null is not None and self.training:
                ns = torch.stack([is_null.sum().float(), torch.tensor(float(is_null.numel()), device=is_null.device)])
                self.null_slots_accum = ns if self.null_slots_accum is None else self.null_slots_accum + ns
            if self.training:
                _gm = torch.zeros(nb, device=flat_gates.device, dtype=torch.float32).scatter_add_(0, dispatch_ids.reshape(-1), flat_gates.reshape(-1).float().detach())[:self.n_experts]
                self.gate_mass_accum = _gm if self.gate_mass_accum is None else self.gate_mass_accum + _gm
                self.tok_per_expert_accum = tok_per_expert.clone() if self.tok_per_expert_accum is None else self.tok_per_expert_accum + tok_per_expert
            uniform = self.k_eff * N / self.n_experts
            self._starved_count_t = (tok_per_expert < self.starved_threshold * uniform).sum()
        if self.collect_stats:
            self._collect_router_stats(router_logits.reshape(N, -1), flat_gates, tok_per_expert, N, is_null)
            with torch.no_grad():
                from ...utils.expert_metrics import to_global, vector_summary
                real_ids = flat_indices.reshape(-1).clamp(max=self.n_experts - 1)
                gsum = torch.zeros(self.n_experts, device=flat_gates.device, dtype=torch.float32).index_add_(0, real_ids, flat_gates.reshape(-1).float())
                gcnt = torch.zeros_like(gsum).index_add_(0, real_ids, torch.ones_like(gsum[real_ids]))
                (gsum, gcnt) = (to_global(gsum, self.n_experts, 0, self.n_experts, dp_identical=False), to_global(gcnt, self.n_experts, 0, self.n_experts, dp_identical=False))
                self.gate_mean_per_expert = gsum / gcnt.clamp(min=1.0)
                self.last_stats.update(vector_summary('gate_mean', self.gate_mean_per_expert))
        if self.spec_probe is not None and self.spec_probe.active and (getattr(self.spec_probe, 'cur_tokens', None) is not None):
            self.spec_probe.record(self._layer_index, flat_indices[:, :self.topk].clamp(max=self.n_experts - 1), self.spec_probe.cur_tokens, self.spec_probe.cur_positions)
        (E, K) = (self.n_experts, self.topk)
        if self._ep:
            flat_outputs = self._ep_forward(routed_in, flat_gates, flat_indices)
            if self.collect_stats:
                self.last_stats['dropped_frac'] = 0.0
        elif self.expert_path == 'blocks':
            flat_outputs = self._blocks_forward(routed_in, flat_gates, dispatch_ids, is_null, N, nb)
        elif self.expert_path == 'gmm':
            flat_outputs = self._gmm_forward(routed_in, flat_gates, dispatch_ids, is_null, N, nb)
        elif self.dropless:
            _counts = torch.bincount(dispatch_ids.reshape(-1), minlength=nb)[:E]
            capacity = int(_counts.max().item())
            capacity = max(128, (capacity + 127) // 128 * 128)
        else:
            capacity = int(math.ceil(self.capacity_factor * self.k_eff * N / E))
            capacity = max(capacity, 1)
        if not self._ep and self.expert_path not in ('blocks', 'gmm'):
            assign_expert = dispatch_ids.reshape(-1)
            assign_token = torch.arange(N, device=inputs.device).repeat_interleave(K)
            assign_gate = flat_gates.reshape(-1)
            _nvtx_push('moe.dispatch')
            order = torch.argsort(assign_expert, stable=True)
            sorted_expert = assign_expert[order]
            ones = torch.ones_like(sorted_expert)
            grp_cumsum = torch.cumsum(ones, dim=0)
            first_idx = torch.zeros(nb + 1, dtype=torch.long, device=inputs.device)
            counts = torch.bincount(sorted_expert, minlength=nb)
            first_idx[1:] = torch.cumsum(counts, dim=0)
            slot_sorted = grp_cumsum - 1 - first_idx[sorted_expert]
            slot = torch.empty_like(slot_sorted)
            slot[order] = slot_sorted
            keep = slot < capacity
            if is_null is not None:
                keep = keep & (assign_expert < E)
            if self.training:
                with torch.no_grad():
                    _disp = torch.bincount(assign_expert[keep], minlength=nb)[:E].float()
                    self.dispatched_accum = _disp if self.dispatched_accum is None else self.dispatched_accum + _disp
            dispatch = routed_in.new_zeros(E, capacity, Dx)
            kept_e = assign_expert[keep]
            kept_slot = slot[keep]
            kept_tok = assign_token[keep]
            dispatch[kept_e, kept_slot] = routed_in[kept_tok]
            _nvtx_pop()
            _nvtx_push('moe.experts')
            expert_outs = self.grouped(dispatch)
            if self.expert_mask is not None:
                expert_outs = expert_outs * self.expert_mask.to(expert_outs.dtype)[:, None, None]
            _nvtx_pop()
            _nvtx_push('moe.combine')
            flat_outputs = torch.zeros_like(routed_in)
            gathered = expert_outs[kept_e, kept_slot]
            weighted = gathered * assign_gate[keep].unsqueeze(-1)
            flat_outputs.index_add_(0, kept_tok, weighted.to(flat_outputs.dtype))
            _nvtx_pop()
            if self.collect_stats:
                self._collect_dispatch_stats(keep, expert_outs, dispatch_ids if is_null is None else dispatch_ids.masked_fill(is_null, 0), slot, capacity, N, is_null)
                with torch.no_grad():
                    from ...utils.expert_metrics import per_expert_output_rms, vector_summary
                    keep_mask = torch.zeros(E, capacity, dtype=torch.bool, device=expert_outs.device)
                    keep_mask[kept_e, kept_slot] = True
                    self.out_rms_per_expert = per_expert_output_rms(expert_outs, keep_mask, E, 0)
                    self.last_stats.update(vector_summary('out_rms', self.out_rms_per_expert))
        if self.latent_up is not None:
            _nvtx_push('moe.latent_up')
            flat_outputs = self.latent_up(flat_outputs)
            _nvtx_pop()
        if self.routed_scale != 1.0:
            flat_outputs = flat_outputs * self.routed_scale
        for shared in self.shared_experts:
            flat_outputs = flat_outputs + shared(flat_inputs)
        return flat_outputs.reshape(B, T, D)
