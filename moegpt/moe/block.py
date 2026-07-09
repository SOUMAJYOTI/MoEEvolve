"""MoEBlock: Switch/DeepSeek-style MoE with capacity-factor static dispatch.

Routed experts are "granular" (narrow SwiGLUs); the router selects topk of them
per token. Optional always-on shared experts (DeepSeekMoE) capture common
computation. Dispatch uses a FIXED per-expert buffer of size
``capacity = ceil(cf * topk * N / E)`` — overflow dropped, underflow zero-padded.

This static shaping is load-bearing: every expert is invoked every step, so
every expert weight always has a gradient. That keeps Muon's stacked same-shape
matrix count constant and lets ``torch.compile(fullgraph=True)`` compile once
(no recompiles). Any routing change MUST preserve static shapes + the
every-expert-gradient property.
"""

import math
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .expert import Expert
from .router import Router

# Upper bound on per-expert capacity for the EP dispatcher seam (only consulted
# when MOEEVOLVE_EP=1). The local (ep_size=1) path is bitwise-identical to the
# inline dispatch, which has no separate cap — so a large default is inert.
MOE_MAX_CAPACITY = int(os.environ.get("MOEEVOLVE_MOE_MAX_CAPACITY", "1000000000"))


class MoEBlock(nn.Module):
    """Switch/DeepSeek-style MoE block with optional shared experts."""

    def __init__(self, config):
        super().__init__()

        self.d_model = config.d_model
        self.n_experts = config.n_experts          # number of ROUTED (granular) experts
        self.topk = config.topk
        self.n_shared = getattr(config, "n_shared_experts", 0)
        self.expert_hidden = getattr(config, "moe_expert_hidden", None)
        # Coarse shared expert hidden dim (defaults to routed expert hidden).
        self.shared_hidden = getattr(config, "shared_expert_hidden", None) or self.expert_hidden
        # Capacity factor (GShard/Switch): each expert processes a FIXED number
        # of tokens per forward: capacity = ceil(cf * topk * N / n_experts).
        self.capacity_factor = getattr(config, "moe_capacity_factor", 4.0)

        self.router = Router(config.d_model, self.n_experts, self.topk, config=config)
        self.experts = nn.ModuleList([
            Expert(config, hidden_dim=self.expert_hidden) for _ in range(self.n_experts)
        ])
        # Expert-parallelism (M0, flag-gated). MOEEVOLVE_GROUPED=1 swaps the python
        # expert loop for one batched GEMM over GroupedExperts; built from the freshly
        # init'd ModuleList (identical weights) then the ModuleList is dropped so params
        # are counted ONCE. Default off -> ModuleList kept, behavior byte-identical.
        from .ep import GroupedExperts, build_dispatcher, ep_enabled, grouped_enabled
        self.grouped = None
        if grouped_enabled():
            _eh = self.expert_hidden if self.expert_hidden is not None else int(4 * self.d_model / 3)
            self.grouped = GroupedExperts(self.n_experts, self.d_model, _eh, dropout=config.dropout)
            self.grouped.load_from_modulelist(self.experts)
            self.experts = None   # free the ModuleList; grouped holds the weights now
        # MOEEVOLVE_EP=1 (M1+): route dispatch/combine through the TokenDispatcher seam.
        # LocalDispatcher (ep_size=1) is bitwise-identical to the inline path;
        # AllToAllDispatcher (ep_size>1) adds the cross-rank all_to_all.
        self._ep = ep_enabled()
        self._dispatcher = build_dispatcher(
            self.n_experts, self.topk, self.capacity_factor, MOE_MAX_CAPACITY
        ) if self._ep else None
        # Shared experts: always-on, coarse hidden size.
        self.shared_experts = nn.ModuleList([
            Expert(config, hidden_dim=self.shared_hidden) for _ in range(self.n_shared)
        ])

        self.aux_loss_coeff = config.moe_aux_loss_coeff
        self.aux_loss: torch.Tensor = torch.tensor(0.0)
        # Starved-experts metric (per forward): # of routed experts that receive
        # < 5% of the uniform-balanced load (topk*N/n_experts) this step.
        self.starved_count: int = 0
        self.starved_threshold = 0.05
        # Pre-drop per-expert token counts from the last forward — the signal the
        # loss-free bias controller (aux-free routing) consumes once per step.
        self.tok_per_expert = None
        # Summed across grad-accum micro-batches (reset each optimizer step by
        # update_bias) so the controller sees the FULL batch's load, not 1/accum.
        self.tok_per_expert_accum = None

    def _load_balancing_loss(self, router_logits: torch.Tensor, indices: torch.Tensor, n_tokens: int) -> torch.Tensor:
        """Switch Transformer load-balancing loss: L = n_experts * sum(f_i * P_i).

        f_i = fraction of tokens routed to expert i
        P_i = mean router probability for expert i (over all tokens)
        """
        probs = F.softmax(router_logits, dim=-1)  # [N, E]
        one_hot = F.one_hot(indices, self.n_experts).float()  # [N, K, E]
        tokens_per_expert = one_hot.sum(dim=1).sum(dim=0)  # [E]
        f = tokens_per_expert / n_tokens  # [E]
        p = probs.mean(dim=0)  # [E]
        return self.n_experts * (f * p).sum()

    def _seq_load_balancing_loss(self, router_logits, indices, B, T):
        """Sequence-level Switch aux (§6.6 seq_aux_loss): compute f·p PER SEQUENCE
        then average over the batch. router_logits/indices are flat [N=B*T, ...].
        Used by the aux-free strategy as a light balance floor alongside its bias
        controller."""
        E = self.n_experts
        probs = F.softmax(router_logits, dim=-1).reshape(B, T, E)          # [B,T,E]
        one_hot = F.one_hot(indices.reshape(B, T, self.topk), E).float()   # [B,T,K,E]
        f = one_hot.sum(dim=2).sum(dim=1) / T                              # [B,E] frac per seq
        p = probs.mean(dim=1)                                              # [B,E] mean gate per seq
        return E * (f * p).sum(dim=-1).mean()                             # per-seq, then batch-mean

    @torch.no_grad()
    def update_bias(self) -> None:
        """Run the routing strategy's loss-free bias controller once per OPTIMIZER
        step (after step()), from the grad-accum-SUMMED per-expert counts. Under
        DDP the counts are all-reduced (SUM) across ranks so every rank's
        controller sees the GLOBAL batch load and the bias buffers stay in sync
        (avoids DDP broadcast_buffers overwriting divergent per-rank updates).
        No-op for strategies without a controller (base update()).
        """
        counts = self.tok_per_expert_accum if self.tok_per_expert_accum is not None else self.tok_per_expert
        if counts is None:
            return
        if dist.is_available() and dist.is_initialized():
            counts = counts.clone()
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        self.router.strategy.update(counts)
        self.tok_per_expert_accum = None  # reset for the next optimizer step

    def forward(self, inputs):
        # inputs: [B, T, D]
        B, T, D = inputs.shape

        # Router output (over routed experts only)
        gates, indices, router_logits = self.router(inputs)  # [B,T,K], [B,T,K], [B,T,E]

        # Flatten tokens
        N = B * T
        flat_inputs = inputs.reshape(N, D)            # [N, D]
        flat_gates = gates.reshape(N, self.topk)      # [N, K]
        flat_indices = indices.reshape(N, self.topk)  # [N, K]

        # Load-balancing aux loss, computed before capacity dropping so it still
        # pushes toward balance. Three regimes, set by the strategy:
        #   uses_batch_aux -> the normal Switch BATCH-wise aux (baseline, dtopp);
        #   uses_seq_aux   -> a light SEQUENCE-level aux (§6.6) alongside the
        #                     aux-free bias controller (sigmoid_auxfree);
        #   neither        -> 0 (structurally balanced: sinkhorn, qbal).
        strat = self.router.strategy
        if strat.uses_batch_aux:
            self.aux_loss = self.aux_loss_coeff * self._load_balancing_loss(
                router_logits.reshape(N, -1), flat_indices, N
            )
        elif strat.uses_seq_aux:
            self.aux_loss = self.aux_loss_coeff * self._seq_load_balancing_loss(
                router_logits.reshape(N, -1), flat_indices, B, T
            )
        else:
            self.aux_loss = router_logits.new_zeros(())

        # Starved-experts metric + the loss-free controller's load signal. Under
        # grad-accum the forward runs every micro-batch but update_bias() fires
        # once per OPTIMIZER step, so tok_per_expert alone is only the LAST
        # micro-batch (1/grad_accum of the batch -> high-variance). Accumulate
        # across micro-batches; update_bias() consumes the sum and resets it.
        with torch.no_grad():
            tok_per_expert = torch.bincount(flat_indices.reshape(-1), minlength=self.n_experts).float()
            self.tok_per_expert = tok_per_expert
            if self.training:
                self.tok_per_expert_accum = (
                    tok_per_expert.clone() if self.tok_per_expert_accum is None
                    else self.tok_per_expert_accum + tok_per_expert
                )
            uniform = self.topk * N / self.n_experts
            self.starved_count = int((tok_per_expert < self.starved_threshold * uniform).sum().item())

        # --- Capacity-factor dispatch (fixed per-expert buffer) ---------------
        E, K = self.n_experts, self.topk

        if self._ep:
            # EP seam (M1+): the dispatcher owns capacity-dispatch + combine (local or
            # cross-rank all_to_all). It runs its own _route_slots (same math as the
            # inline block below), so we don't compute slots here. LocalDispatcher
            # (ep_size=1) reproduces the inline path; AllToAllDispatcher (ep_size>1)
            # relocates each expert's slice to its owner rank — same drop pattern.
            dispatch, _dmeta = self._dispatcher.dispatch(flat_inputs, flat_indices, flat_gates)
            if self.grouped is not None:
                expert_outs = self.grouped(dispatch, expert_slice=self._dispatcher.expert_slice)
            else:
                expert_outs = flat_inputs.new_zeros(*dispatch.shape)
                for e, expert in enumerate(self.experts):
                    expert_outs[e] = expert(dispatch[e])
            flat_outputs = self._dispatcher.combine(expert_outs, _dmeta)
        else:
            capacity = int(math.ceil(self.capacity_factor * K * N / E))
            capacity = max(capacity, 1)

            # Flatten the (token, route) assignment pairs: M = N*K assignments.
            assign_expert = flat_indices.reshape(-1)                   # [N*K] expert id per assignment
            assign_token = torch.arange(N, device=inputs.device).repeat_interleave(K)  # [N*K] source token
            assign_gate = flat_gates.reshape(-1)                      # [N*K] gate weight

            # Per-expert slot index for each assignment (position within that
            # expert's buffer), via a stable cumulative count. Assignments beyond
            # `capacity` for an expert get slot >= capacity and are dropped.
            order = torch.argsort(assign_expert, stable=True)         # group by expert
            sorted_expert = assign_expert[order]
            ones = torch.ones_like(sorted_expert)
            grp_cumsum = torch.cumsum(ones, dim=0)
            first_idx = torch.zeros(E + 1, dtype=torch.long, device=inputs.device)
            counts = torch.bincount(sorted_expert, minlength=E)
            first_idx[1:] = torch.cumsum(counts, dim=0)
            slot_sorted = grp_cumsum - 1 - first_idx[sorted_expert]   # 0-based slot within expert
            slot = torch.empty_like(slot_sorted)
            slot[order] = slot_sorted                                 # back to assignment order

            keep = slot < capacity                                    # capacity mask (drop overflow)

            # Build the dense dispatch buffer [E, capacity, D], zero-padded.
            dispatch = flat_inputs.new_zeros(E, capacity, D)
            kept_e = assign_expert[keep]
            kept_slot = slot[keep]
            kept_tok = assign_token[keep]
            dispatch[kept_e, kept_slot] = flat_inputs[kept_tok]

            # Run EVERY expert on its fixed-capacity buffer (static shape; every
            # expert always invoked → always gets a gradient → Muon-safe). With
            # MOEEVOLVE_GROUPED=1 the python loop becomes one batched GEMM.
            if self.grouped is not None:
                expert_outs = self.grouped(dispatch)                  # [E, capacity, D] batched bmm
            else:
                expert_outs = flat_inputs.new_zeros(E, capacity, D)
                for e, expert in enumerate(self.experts):
                    expert_outs[e] = expert(dispatch[e])

            # Scatter expert outputs back to tokens, weighted by the gate.
            flat_outputs = torch.zeros_like(flat_inputs)              # [N, D]
            gathered = expert_outs[kept_e, kept_slot]                 # [n_kept, D]
            weighted = gathered * assign_gate[keep].unsqueeze(-1)
            flat_outputs.index_add_(0, kept_tok, weighted)

        # Shared experts: applied to ALL tokens, summed in (no gating).
        for shared in self.shared_experts:
            flat_outputs = flat_outputs + shared(flat_inputs)

        return flat_outputs.reshape(B, T, D)
