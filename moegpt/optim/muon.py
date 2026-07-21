"""MuonAdamW optimizer.

Muon (Newton-Schulz / polar-express orthogonalized momentum) on 2D matrix
weights, grouped by shape; AdamW for everything else (embeddings, lm_head,
norms, biases, 1D). DDP-only — every rank holds full unsharded matrices (would
not work under FSDP sharding). bf16 internally, so the fp16 GradScaler must be
gated off when this optimizer is in use.

Structure is verbatim from the autoresearch MuonAdamW (single-GPU-per-rank
under DDP). The fused steps are torch.compiled once — the MoE's static expert
shapes keep the stacked same-shape matrix count constant so there are no
recompiles.
"""

import math

import torch
import torch._dynamo as _dynamo

# MoE has many distinct matrix shapes (7 shape-groups) -> the fused Muon/AdamW
# torch.compile graphs recompile per shape; raise the cache limit so fullgraph
# compile doesn't hit FailOnRecompileLimitHit.
_dynamo.config.cache_size_limit = 256
_dynamo.config.accumulated_cache_size_limit = 512

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@torch.compile(dynamic=False, fullgraph=True)
def _adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.add_(exp_avg / denom, alpha=-step_size)


@torch.compile(dynamic=False, fullgraph=True)
def _muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                     momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    lr = lr_t.to(g.dtype); wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Muon for 2D matrix params, AdamW for others (autoresearch structure).

    Optional update-norm capture (off by default): call ``enable_update_capture()``
    before a ``step()`` and that step measures the ACTUALLY-APPLIED update ‖Δθ‖ per
    param — the single most diagnostic training-dynamics signal, and the one grad-norm
    can't stand in for under Muon (Newton-Schulz orthogonalization deliberately
    decouples the step magnitude from the gradient magnitude). It is measured by a
    pre/post diff around the fused kernels, so it needs no change to the compiled
    step and adds a transient full-param clone ONLY on the armed step (freed right
    after) — armed at the eval/stability cadence, so normal steps keep the
    zero-overhead static-shape compile path. Populates ``self.last_update`` =
    {id(p): (update_rms, weight_rms)} and the global scalars ``last_update_rms`` /
    ``last_update_ratio`` (= ‖Δθ‖_RMS / ‖θ‖_RMS across all captured params).

    Notes: (a) ``weight_rms`` is the POST-step ‖θ‖ (update ≪ weight so the ratio is
    numerically unchanged vs pre-step). (b) The GLOBAL scalars pool AdamW-group
    (embeddings/head/norms) and Muon-group (matrices/experts) params into one RMS —
    dominated by the ~1B Muon expert elements, so it reads as an expert-update signal;
    the per-component split (stability.collect_update_metrics) is the clean view.
    (c) State is reset at the top of EVERY step(), so a read after an unarmed step
    returns empty/None, never a stale value from an earlier armed step.
    """
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        z = lambda: torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._a_step=z(); self._a_lr=z(); self._a_b1=z(); self._a_b2=z(); self._a_eps=z(); self._a_wd=z()
        self._m_mom=z(); self._m_lr=z(); self._m_wd=z(); self._m_b2=z()
        # update-norm capture (opt-in per step via enable_update_capture)
        self._capture_update = False
        self.last_update: dict = {}         # id(p) -> (update_rms, weight_rms)
        self.last_update_rms = None         # global ‖Δθ‖_RMS over captured params
        self.last_update_ratio = None       # global ‖Δθ‖_RMS / ‖θ‖_RMS

    def enable_update_capture(self):
        """Arm update-norm measurement for the NEXT step() only (auto-disarms)."""
        self._capture_update = True

    def _step_adamw(self, group):
        for p in group['params']:
            if p.grad is None: continue
            st = self.state[p]
            if not st:
                st['step']=0; st['exp_avg']=torch.zeros_like(p); st['exp_avg_sq']=torch.zeros_like(p)
            st['step'] += 1
            self._a_step.fill_(st['step']); self._a_lr.fill_(group['lr'])
            self._a_b1.fill_(group['betas'][0]); self._a_b2.fill_(group['betas'][1])
            self._a_eps.fill_(group['eps']); self._a_wd.fill_(group['weight_decay'])
            _adamw_step_fused(p, p.grad, st['exp_avg'], st['exp_avg_sq'],
                              self._a_step, self._a_lr, self._a_b1, self._a_b2, self._a_eps, self._a_wd)

    def _step_muon(self, group):
        # MoE: some expert matrices may have no grad this microbatch -> skip them.
        params = [p for p in group['params'] if p.grad is not None]
        if not params: return
        p0 = params[0]; state = self.state[p0]
        n = len(params); shape, device, dtype = p0.shape, p0.device, p0.dtype
        # buffers keyed on the (shape, count) — recreate if the live count changes
        if state.get("_n") != n:
            state["_n"] = n
            state["momentum_buffer"] = torch.zeros(n, *shape, dtype=dtype, device=device)
            # Preserve arbitrary leading (expert) dims; collapse only the reduced
            # matrix dim. For a 2D param this reproduces (n,shape[-2],1)/(n,1,shape[-1]);
            # for a 3D grouped-expert param [E,H,D] it keeps E and collapses H or D.
            _red = -1 if shape[-2] >= shape[-1] else -2
            _ss = [n, *shape]; _ss[_red] = 1; sshape = tuple(_ss)
            state["second_momentum_buffer"] = torch.zeros(sshape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)
        self._m_mom.fill_(group["momentum"]); self._m_b2.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._m_lr.fill_(group["lr"] * max(1.0, shape[-2]/shape[-1])**0.5); self._m_wd.fill_(group["weight_decay"])
        _muon_step_fused(stacked_grads, stacked_params, state["momentum_buffer"], state["second_momentum_buffer"],
                         self._m_mom, self._m_lr, self._m_wd, self._m_b2, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def _capture_group(self, group, step_fn):
        """Run one group's step_fn, measuring the applied ‖Δθ‖ per param via a pre/post
        diff. Returns a list of (dsq, wsq, numel) so step() can aggregate a global RMS +
        ratio. Only called on an armed step. Norms are batched with _foreach_norm and
        moved to the host in ONE transfer per group (not two .item() per param) — the
        default (non-grouped) expert path holds thousands of small param tensors, so a
        per-param sync loop would stall the stream badly on the eval step."""
        params = [p for p in group['params'] if p.grad is not None]
        if not params:
            return []
        before = [p.detach().clone() for p in params]
        step_fn(group)
        after = [p.detach() for p in params]
        deltas = torch._foreach_sub(after, before)          # Δθ per param
        d_norms = torch.stack(torch._foreach_norm(deltas))  # L2 ‖Δθ‖ per param, on-device
        w_norms = torch.stack(torch._foreach_norm(after))   # L2 ‖θ‖  per param (post-step)
        d_h = d_norms.double().cpu().tolist()               # single host sync
        w_h = w_norms.double().cpu().tolist()
        agg = []
        for p, dn, wn in zip(params, d_h, w_h):
            nel = p.numel()
            sq = math.sqrt(nel) if nel else 1.0
            d_rms = dn / sq; w_rms = wn / sq                # ‖·‖_2 / sqrt(numel) = ‖·‖_RMS
            self.last_update[id(p)] = (d_rms, w_rms)
            agg.append((dn * dn, wn * wn, nel))
        return agg

    @torch.no_grad()
    def step(self, closure=None):
        capture = self._capture_update
        self._capture_update = False        # auto-disarm: this step only
        # Always invalidate last-step capture state up front so a consumer can never read
        # a value from an earlier armed step as if it were current (staleness guard). Only
        # an armed step below repopulates it; an unarmed step leaves it empty/None.
        self.last_update = {}
        self.last_update_rms = None
        self.last_update_ratio = None
        agg = []
        for group in self.param_groups:
            if group['kind'] not in ('adamw', 'muon'):
                continue
            step_fn = self._step_adamw if group['kind'] == 'adamw' else self._step_muon
            if capture:
                agg.extend(self._capture_group(group, step_fn))
            else:
                step_fn(group)
        if capture:
            tot_dsq = sum(d for d, _, _ in agg); tot_wsq = sum(w for _, w, _ in agg)
            tot_n = sum(nel for _, _, nel in agg)
            if tot_n:
                self.last_update_rms = math.sqrt(tot_dsq / tot_n)
                w_rms = math.sqrt(tot_wsq / tot_n)
                self.last_update_ratio = (self.last_update_rms / w_rms) if w_rms > 0 else None
