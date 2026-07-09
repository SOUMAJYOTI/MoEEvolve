"""Expert-parallelism scaffolding for MoEEvolve — M0: batched (grouped) experts.

This module is ADDITIVE and flag-gated. Nothing here runs unless MOEEVOLVE_GROUPED=1
(M0, single-device batched compute) or, later, MOEEVOLVE_EP=1 (M1+, distributed).
Existing runs with both flags unset use the unchanged ModuleList path in block.py.

--------------------------------------------------------------------------------
M0 — GroupedExperts: replace the python expert loop with one batched GEMM.
--------------------------------------------------------------------------------
The MoE dispatch buffer in block.py is a DENSE, rectangular `dispatch[E, capacity, D]`
(static capacity: every expert gets exactly `capacity` rows, zero-padded on underflow,
overflow dropped). Because every expert group has the SAME length `capacity`, the local
expert compute is a plain **batched matmul** over the E axis — we do NOT need
`torch._grouped_mm` (that is for variable-length groups; it only becomes necessary for a
dropless / variable-count path or the EP local compute where per-rank token counts vary).

Replacing the loop
    for e, expert in enumerate(self.experts): expert_outs[e] = expert(dispatch[e])
with three `bmm`s eliminates the 192-iteration python/kernel-launch overhead that is the
prime suspect for the 0.1% MFU on the 1B run. It is ALSO the storage form EP and DeepEP
require (batched `[E,·,·]` params), so M0 is the shared prerequisite for the whole EP line.

Muon compatibility (the T2 tension, resolved):
  Each grouped param is `w1_EFD=[E,H,D]` etc. The fused Muon kernel (`_muon_step_fused`)
  already stacks same-shape params and runs Newton-Schulz batched over ALL leading dims
  (`A = X.mT @ X`, then `X @ B`), so a `[E,H,D]` param — or a `[n_layers, E, H, D]` stack —
  is orthogonalized per-expert on its trailing `(H,D)` matrix, exactly as the per-expert
  `nn.Linear` weights were in the ModuleList. The (H,D) shape, the `shape[-2]/shape[-1]`
  LR scale, and the reduction dim are all identical to the loop case → the optimizer step
  math is preserved bit-for-bit modulo GEMM reduction order. The only optimizer change is
  routing these params (tagged `_is_grouped_expert`) into a Muon shape-group even though
  they are >2D (see moegpt.optim.factory.build_muon_optimizer). No FSDP, no param
  sharding → Muon's full-matrix-per-rank invariant holds (EP-only design).

SwiGLU math reproduced exactly (see moegpt.layers.swiglu.SwiGLU):
    gate = w2(x); silu = gate*sigmoid(gate); out = w3(w1(x) * silu)
  with per-expert weights w1,w2: [H,D], w3: [D,H]. In batched form the linears become
  `bmm(x, w.transpose(1,2))`.
"""
import os

import torch
import torch.nn as nn


def grouped_enabled() -> bool:
    """M0 grouped-expert compute is active (single-device batched GEMM)."""
    return os.environ.get("MOEEVOLVE_GROUPED", "0") == "1"


def ep_enabled() -> bool:
    """M1+ expert-parallel dispatch active (TokenDispatcher seam). Default OFF."""
    return os.environ.get("MOEEVOLVE_EP", "0") == "1"


def ep_size() -> int:
    """Number of ranks the routed experts are sharded across (EP degree). 1 = local."""
    return int(os.environ.get("MOEEVOLVE_EP_SIZE", "1"))


# ---------------------------------------------------------------------------
# M1 — TokenDispatcher seam.
# ---------------------------------------------------------------------------
# The MoE forward's capacity-dispatch → expert-compute → combine block is factored
# into a swappable dispatcher object with two methods:
#   dispatch(flat_inputs, flat_indices, flat_gates) -> (buffer[E,cap,D], meta)
#   combine(expert_outs[E,cap,D], meta)             -> flat_outputs[N,D]
# The MoE block builds the dispatch buffer, runs experts on it, then combines.
# LocalDispatcher (ep_size=1) reproduces moe.py's exact static-capacity routing
# bitwise; AllToAllDispatcher (M2) adds the cross-rank all_to_all around it.
#
# Invariant: capacity is computed from the GLOBAL token count N (all tokens seen by
# the router on this rank; under EP the router still runs on the full local batch and
# every rank routes to the SAME global expert set), so the drop pattern is identical
# whether or not tokens are physically shuffled across ranks. This is the #1 EP parity
# trap — capacity must NOT be derived from post-dispatch per-rank counts.


class TokenDispatcher(nn.Module):
    """Base dispatcher. Subclasses implement dispatch()/combine()."""

    def __init__(self, n_experts: int, topk: int, capacity_factor: float, max_capacity: int):
        super().__init__()
        self.n_experts = n_experts
        self.topk = topk
        self.capacity_factor = capacity_factor
        self.max_capacity = max_capacity

    def _capacity(self, N: int) -> int:
        import math
        cap = max(1, int(math.ceil(self.capacity_factor * self.topk * N / self.n_experts)))
        return min(cap, N, self.max_capacity)

    def _route_slots(self, flat_indices, flat_gates, N, device):
        """Shared static-capacity slot assignment (identical to moe.py). Returns the
        per-assignment (expert, slot, source-token, gate, keep-mask) + capacity."""
        E, K = self.n_experts, self.topk
        capacity = self._capacity(N)
        assign_expert = flat_indices.reshape(-1)
        assign_token = torch.arange(N, device=device).repeat_interleave(K)
        assign_gate = flat_gates.reshape(-1)
        order = torch.argsort(assign_expert, stable=True)
        sorted_expert = assign_expert[order]
        ones = torch.ones_like(sorted_expert)
        grp_cumsum = torch.cumsum(ones, dim=0)
        first_idx = torch.zeros(E + 1, dtype=torch.long, device=device)
        counts = torch.bincount(sorted_expert, minlength=E)
        first_idx[1:] = torch.cumsum(counts, dim=0)
        slot_sorted = grp_cumsum - 1 - first_idx[sorted_expert]
        slot = torch.empty_like(slot_sorted)
        slot[order] = slot_sorted
        keep = slot < capacity
        return assign_expert, slot, assign_token, assign_gate, keep, capacity


class LocalDispatcher(TokenDispatcher):
    """ep_size=1: single-device path, bitwise-identical to moe.py's inline dispatch."""
    expert_slice = None   # runs all E experts locally (no sharding)

    def dispatch(self, flat_inputs, flat_indices, flat_gates):
        N, D = flat_inputs.shape
        E = self.n_experts
        assign_expert, slot, assign_token, assign_gate, keep, capacity = self._route_slots(
            flat_indices, flat_gates, N, flat_inputs.device)
        kept_e = assign_expert[keep]
        kept_slot = slot[keep]
        kept_tok = assign_token[keep]
        buffer = flat_inputs.new_zeros(E, capacity, D)
        buffer[kept_e, kept_slot] = flat_inputs[kept_tok]
        meta = (kept_e, kept_slot, kept_tok, assign_gate, keep, N, D)
        return buffer, meta

    def combine(self, expert_outs, meta):
        kept_e, kept_slot, kept_tok, assign_gate, keep, N, D = meta
        flat_outputs = expert_outs.new_zeros(N, D)
        gathered = expert_outs[kept_e, kept_slot]
        weighted = gathered * assign_gate[keep].unsqueeze(-1)
        flat_outputs.index_add_(0, kept_tok, weighted)
        return flat_outputs


class AllToAllDispatcher(TokenDispatcher):
    """M2: expert-parallel dispatch via a single all_to_all_single per direction.

    Experts are sharded across an EP process-group of `ep_size` ranks; each rank owns
    E_local = E/ep_size experts as FULL matrices (Muon-safe). The router still runs on the
    full local batch, so each rank produces the SAME local [E, C, D] dispatch buffer as the
    non-EP path (capacity C = the per-rank DDP capacity). We then RELOCATE expert-e's slice to
    the rank that owns e, run the local experts, and relocate the outputs back.

    Why this is bitwise-parity-clean with non-EP: capacity C is per-(source-rank, expert), the
    exact same value the local path uses, so the keep/drop decision for every (token,expert) is
    identical whether or not tokens are physically shuffled. all_to_all only changes WHICH DEVICE
    runs expert e — not the math. Static shapes throughout (every expert gets C slots from every
    source rank) → constant Muon stacked count + compiles once.

    Layout: local buffer [E, C, D] = [ep_size, E_local, C, D] (expert index factors as
    (owner_rank, local_expert)). all_to_all_single over the ep group swaps dim0 (owner_rank) with
    the implicit source-rank axis, so after dispatch each rank holds [ep_size(src), E_local, C, D]
    = its E_local experts' tokens from all sources → view [E_local, ep_size*C, D] for grouped compute.
    combine mirrors it (reverse all_to_all) then does the same gated index_add_ as LocalDispatcher.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        import torch.distributed as dist
        self._ep_size = ep_size()
        assert self.n_experts % self._ep_size == 0, \
            f"n_experts {self.n_experts} not divisible by ep_size {self._ep_size}"
        self.e_local = self.n_experts // self._ep_size
        # EP group: for now EP spans the whole world (dp handled by DDP over the replicated
        # non-expert params; expert grads all-reduce is a no-op set since each expert lives on
        # one rank — see MoEBlock DDP note). ep_group=None uses the default (world) group.
        self._rank = dist.get_rank() if dist.is_initialized() else 0
        # this rank owns experts [rank*el : (rank+1)*el] — pass to GroupedExperts.forward
        # so it runs ONLY the local shard on the [el, ep*C, D] gathered buffer.
        self.expert_slice = slice(self._rank * self.e_local, (self._rank + 1) * self.e_local)

    def _a2a(self, x):
        # autograd-aware all_to_all_single over the EP (world) group; backward = reverse a2a.
        import torch.distributed as dist
        from torch.distributed.nn.functional import all_to_all_single
        out = torch.empty_like(x)
        return all_to_all_single(out, x, group=None) if dist.is_initialized() else x

    def dispatch(self, flat_inputs, flat_indices, flat_gates):
        N, D = flat_inputs.shape
        E, C = self.n_experts, self._capacity(N)
        ep, el = self._ep_size, self.e_local
        assign_expert, slot, assign_token, assign_gate, keep, capacity = self._route_slots(
            flat_indices, flat_gates, N, flat_inputs.device)
        kept_e = assign_expert[keep]; kept_slot = slot[keep]; kept_tok = assign_token[keep]
        local = flat_inputs.new_zeros(E, C, D)
        local[kept_e, kept_slot] = flat_inputs[kept_tok]
        # [E,C,D]=[ep,el,C,D] -> contiguous [ep, el*C*D] for all_to_all_single across ep ranks
        send = local.reshape(ep, el * C * D).contiguous()
        recv = self._a2a(send)                                   # [ep(src), el*C*D]
        # -> [ep(src), el, C, D] -> [el, ep(src), C, D] -> [el, ep*C, D] for grouped experts
        buf = recv.reshape(ep, el, C, D).permute(1, 0, 2, 3).reshape(el, ep * C, D).contiguous()
        meta = (kept_e, kept_slot, kept_tok, assign_gate, keep, N, D, C, ep, el)
        return buf, meta

    def combine(self, expert_outs, meta):
        kept_e, kept_slot, kept_tok, assign_gate, keep, N, D, C, ep, el = meta
        E = self.n_experts
        # [el, ep*C, D] -> [el, ep, C, D] -> [ep, el, C, D] -> reverse all_to_all -> [E,C,D]
        back = expert_outs.reshape(el, ep, C, D).permute(1, 0, 2, 3).reshape(ep, el * C * D).contiguous()
        recv = self._a2a(back)                                   # [ep(owner), el*C*D]
        local = recv.reshape(E, C, D)
        flat_outputs = local.new_zeros(N, D)
        gathered = local[kept_e, kept_slot]
        weighted = gathered * assign_gate[keep].unsqueeze(-1)
        flat_outputs.index_add_(0, kept_tok, weighted)
        return flat_outputs


def deepep_available() -> bool:
    """True if the deep_ep extension is importable (built for this GPU arch).

    DeepEP's public build targets SM90 (Hopper). On B200/SM100 it must be built from source
    against NVSHMEM — see M4 findings. This probe lets the factory fall back to the all_to_all
    backend gracefully when DeepEP isn't present, so `MOEEVOLVE_EP_BACKEND=deepep` never hard-crashes."""
    try:
        import deep_ep  # noqa: F401
        return True
    except Exception:
        return False


class DeepEPDispatcher(AllToAllDispatcher):
    """M4: DeepEP-backed dispatch/combine (deep_ep.Buffer.dispatch/combine), same seam as AllToAll.

    Falls back to the all_to_all path if deep_ep is unavailable. Structure mirrors TorchTitan's
    DeepEPTokenDispatcher: a persistent Buffer sized to the max dispatch, dispatch() returns the
    permuted tokens + handle, combine() reverses it. Only the transport differs from AllToAll; the
    static-capacity routing + expert-slice + Muon invariants are inherited unchanged.

    NOTE: intentionally a thin wrapper for now — the actual deep_ep.Buffer calls are gated on a
    successful SM100 build (see evolve/probe_deepep.py). Until then this class == AllToAllDispatcher
    (so `MOEEVOLVE_EP_BACKEND=deepep` runs correctly via the fallback), and the deep_ep transport is
    dropped in once the build is verified. This keeps the seam swappable without a fragile hard dep."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._has_deepep = deepep_available()
        # When deep_ep is built for SM100, replace _a2a with deep_ep.Buffer.dispatch/combine here.


def build_dispatcher(n_experts, topk, capacity_factor, max_capacity):
    """Factory: LocalDispatcher (ep=1) | AllToAllDispatcher (ep>1) | DeepEPDispatcher (backend=deepep)."""
    if ep_enabled() and ep_size() > 1:
        backend = os.environ.get("MOEEVOLVE_EP_BACKEND", "alltoall").lower()
        if backend == "deepep":
            return DeepEPDispatcher(n_experts, topk, capacity_factor, max_capacity)
        return AllToAllDispatcher(n_experts, topk, capacity_factor, max_capacity)
    return LocalDispatcher(n_experts, topk, capacity_factor, max_capacity)


class GroupedExperts(nn.Module):
    """Batched SwiGLU experts: a drop-in replacement for a `ModuleList[Expert]`.

    Holds the E experts' weights as three batched parameters and computes all experts
    in one batched matmul each. Bias-free, matching model.SwiGLU (all `nn.Linear(..., bias=False)`).

    Parameters
    ----------
    n_experts : int   E
    d_model   : int   D
    hidden    : int   H (per-expert hidden width; the granular expert_hidden, e.g. 256)
    dropout   : float applied to the expert output (matches Expert.dropout)
    """

    def __init__(self, n_experts: int, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.n_experts = n_experts
        self.d_model = d_model
        self.hidden = hidden
        # w1,w2: [E, H, D] ; w3: [E, D, H]  (so bmm(x[E,cap,D], w1.mT[E,D,H]) -> [E,cap,H])
        self.w1_EHD = nn.Parameter(torch.empty(n_experts, hidden, d_model))
        self.w2_EHD = nn.Parameter(torch.empty(n_experts, hidden, d_model))
        self.w3_EDH = nn.Parameter(torch.empty(n_experts, d_model, hidden))
        # w3 feeds the residual stream — tag like SwiGLU.w3._is_residual for init parity.
        self.w3_EDH._is_residual = True
        # Route these to Muon despite being >2D (see train.build_muon_optimizer).
        for p in (self.w1_EHD, self.w2_EHD, self.w3_EDH):
            p._is_grouped_expert = True
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        # Provisional init (kaiming_uniform_, nn.Linear's default) so the params are
        # well-formed at construction. When built inside a GPTModel this is OVERWRITTEN
        # by moegpt.models._utils.init_weights (via model.apply), which re-inits w1/w2 to
        # normal_(0, init_std) and w3 to the residual-scaled std — matching the
        # ModuleList[Expert] loop path exactly. Parity tests copy real weights over
        # (load_from_modulelist), so this only affects a bare-GroupedExperts from-scratch use.
        for p in (self.w1_EHD, self.w2_EHD, self.w3_EDH):
            nn.init.kaiming_uniform_(p, a=5 ** 0.5)

    def forward(self, dispatch: torch.Tensor, expert_slice: "slice | None" = None) -> torch.Tensor:
        # dispatch: [E, cap, D] -> [E, cap, D]; with expert_slice, run only that expert range
        # (EP: each rank owns experts [r*el:(r+1)*el], dispatch buffer is [el, cap, D]).
        w1, w2, w3 = self.w1_EHD, self.w2_EHD, self.w3_EDH
        if expert_slice is not None:
            w1, w2, w3 = w1[expert_slice], w2[expert_slice], w3[expert_slice]
        h = torch.bmm(dispatch, w1.transpose(1, 2))                # [·, cap, H]
        g = torch.bmm(dispatch, w2.transpose(1, 2))                # [·, cap, H]
        silu = g * torch.sigmoid(g)                                # SiLU
        out = torch.bmm(h * silu, w3.transpose(1, 2))              # [·, cap, D]
        return self.dropout(out)

    @torch.no_grad()
    def load_from_modulelist(self, experts: nn.ModuleList):
        """Copy weights from an existing `ModuleList[Expert]` (each Expert.swiglu has
        w1,w2: Linear(D,H); w3: Linear(H,D)) so grouped == loop bit-for-bit. Used for
        parity tests and for converting a checkpoint trained on the ModuleList path."""
        assert len(experts) == self.n_experts, f"{len(experts)} != {self.n_experts}"
        for e, expert in enumerate(experts):
            sg = expert.swiglu
            # nn.Linear weight is [out, in]; w1: Linear(D->H) weight [H,D] == our [H,D]. Direct copy.
            self.w1_EHD[e].copy_(sg.w1.weight)
            self.w2_EHD[e].copy_(sg.w2.weight)
            self.w3_EDH[e].copy_(sg.w3.weight)   # Linear(H->D) weight [D,H] == our [D,H]
        return self
