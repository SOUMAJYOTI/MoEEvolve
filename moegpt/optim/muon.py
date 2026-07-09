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
    """Muon for 2D matrix params, AdamW for others (autoresearch structure)."""
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        z = lambda: torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._a_step=z(); self._a_lr=z(); self._a_b1=z(); self._a_b2=z(); self._a_eps=z(); self._a_wd=z()
        self._m_mom=z(); self._m_lr=z(); self._m_wd=z(); self._m_b2=z()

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
    def step(self, closure=None):
        for group in self.param_groups:
            if group['kind'] == 'adamw': self._step_adamw(group)
            elif group['kind'] == 'muon': self._step_muon(group)
