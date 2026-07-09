"""Expert-parallelism (M0 grouped experts) parity tests.

The EP path (moegpt/moe/ep.py) is additive + flag-gated: with MOEEVOLVE_GROUPED
and MOEEVOLVE_EP unset, MoEBlock uses the unchanged ModuleList loop. When
grouped is on, the python expert loop becomes one batched GEMM over
GroupedExperts. These tests prove the batched path is numerically identical to
the loop (forward + backward), that MoEBlock produces the same output either
way, and that the grouped params route into Muon correctly.

Torch-free tier: flag helpers + param tags. Torch-gated tier (GPU pod): the
numerical parity gates.
"""

from __future__ import annotations

import importlib.util

import pytest

_HAS_TORCH = importlib.util.find_spec("torch") is not None


# ep.py imports torch at module top (it defines nn.Module dispatchers), so even
# the trivial flag helpers require torch — gate these on the pod too.
@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (moegpt.moe.ep imports torch)")
def test_flags_default_off(monkeypatch):
    """With no env set, grouped/EP are off — MoEBlock keeps the ModuleList path."""
    from moegpt.moe import ep

    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    monkeypatch.delenv("MOEEVOLVE_EP", raising=False)
    assert ep.grouped_enabled() is False
    assert ep.ep_enabled() is False
    assert ep.ep_size() == 1


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (moegpt.moe.ep imports torch)")
def test_flags_read_env(monkeypatch):
    from moegpt.moe import ep

    monkeypatch.setenv("MOEEVOLVE_GROUPED", "1")
    monkeypatch.setenv("MOEEVOLVE_EP", "1")
    monkeypatch.setenv("MOEEVOLVE_EP_SIZE", "4")
    assert ep.grouped_enabled() is True
    assert ep.ep_enabled() is True
    assert ep.ep_size() == 4


class _Cfg:
    def __init__(self, d_model, dropout=0.0):
        self.d_model = d_model
        self.dropout = dropout


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_grouped_shapes_and_muon_tags():
    from moegpt.moe.ep import GroupedExperts

    E, D, H = 16, 768, 256
    g = GroupedExperts(E, D, H, dropout=0.0)
    assert g.w1_EHD.shape == (E, H, D)
    assert g.w2_EHD.shape == (E, H, D)
    assert g.w3_EDH.shape == (E, D, H)
    for p in (g.w1_EHD, g.w2_EHD, g.w3_EDH):
        assert getattr(p, "_is_grouped_expert", False), "missing _is_grouped_expert tag"


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_grouped_matches_loop_fwd_bwd():
    """GroupedExperts (bmm) == ModuleList[Expert] (loop), forward + backward, fp32."""
    import torch
    import torch.nn as nn

    from moegpt.moe.ep import GroupedExperts
    from moegpt.moe.expert import Expert

    torch.manual_seed(0)
    E, D, H, cap = 16, 768, 256, 40
    cfg = _Cfg(D, dropout=0.0)

    loop = nn.ModuleList([Expert(cfg, hidden_dim=H) for _ in range(E)]).to(torch.float32)
    grouped = GroupedExperts(E, D, H, dropout=0.0).to(torch.float32)
    grouped.load_from_modulelist(loop)

    # trailing matrix shapes match the Linear weights the loop routes to Muon
    assert loop[0].swiglu.w1.weight.shape == grouped.w1_EHD[0].shape
    assert loop[0].swiglu.w3.weight.shape == grouped.w3_EDH[0].shape

    x = torch.randn(E, cap, D, dtype=torch.float32, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)

    def _loop(experts, d):
        out = d.new_zeros(*d.shape)
        for e, expert in enumerate(experts):
            out[e] = expert(d[e])
        return out

    y_loop = _loop(loop, x)
    y_grp = grouped(x2)
    assert torch.allclose(y_loop, y_grp, atol=1e-5, rtol=1e-4), \
        f"fwd mismatch {(y_loop - y_grp).abs().max().item():.3e}"

    g = torch.randn_like(y_loop)
    y_loop.backward(g)
    y_grp.backward(g)
    assert torch.allclose(x.grad, x2.grad, atol=1e-5, rtol=1e-4)
    for e in range(E):
        for gp, ge in ((grouped.w1_EHD.grad[e], loop[e].swiglu.w1.weight.grad),
                       (grouped.w2_EHD.grad[e], loop[e].swiglu.w2.weight.grad),
                       (grouped.w3_EDH.grad[e], loop[e].swiglu.w3.weight.grad)):
            assert torch.allclose(gp, ge, atol=1e-5, rtol=1e-4), \
                f"weight-grad mismatch e={e} {(gp - ge).abs().max().item():.3e}"


def _moe_config():
    from moegpt.models import GPTConfig

    return GPTConfig(
        vocab_size=256, context_window=32, d_model=64, n_layers=2, n_heads=4,
        n_experts=8, topk=2, n_shared_experts=1, moe_expert_hidden=32,
        shared_expert_hidden=32, moe_dense_layers=0, attention_type="gated",
        rope_pos_embds=True, norm_layer_type="rmsnorm", moe_aux_loss_coeff=0.01,
    )


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_moeblock_grouped_equals_loop(monkeypatch):
    """A grouped MoEBlock produces the same output as the loop MoEBlock (same weights)."""
    import torch

    from moegpt.moe.block import MoEBlock

    torch.manual_seed(0)
    cfg = _moe_config()

    # Loop MoEBlock (flags off).
    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    monkeypatch.delenv("MOEEVOLVE_EP", raising=False)
    loop_block = MoEBlock(cfg).to(torch.float32).eval()
    assert loop_block.grouped is None

    # Grouped MoEBlock (flag on) — build then copy the loop's weights into it so
    # the two are weight-identical, isolating the compute-path difference.
    monkeypatch.setenv("MOEEVOLVE_GROUPED", "1")
    grp_block = MoEBlock(cfg).to(torch.float32).eval()
    assert grp_block.grouped is not None and grp_block.experts is None
    with torch.no_grad():
        grp_block.router.load_state_dict(loop_block.router.state_dict())
        grp_block.grouped.load_from_modulelist(loop_block.experts)
        for gs, ls in zip(grp_block.shared_experts, loop_block.shared_experts, strict=True):
            gs.load_state_dict(ls.state_dict())

    x = torch.randn(2, cfg.context_window, cfg.d_model, dtype=torch.float32)
    with torch.no_grad():
        y_loop = loop_block(x)
        y_grp = grp_block(x)
    assert torch.allclose(y_loop, y_grp, atol=1e-5, rtol=1e-4), \
        f"MoEBlock grouped vs loop mismatch {(y_loop - y_grp).abs().max().item():.3e}"


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_grouped_params_route_to_muon(monkeypatch):
    """build_muon_optimizer sends the 3D grouped-expert params into a Muon group."""

    from moegpt.models import GPTModel
    from moegpt.optim import build_muon_optimizer

    monkeypatch.setenv("MOEEVOLVE_GROUPED", "1")
    cfg = _moe_config()
    model = GPTModel(cfg)
    opt = build_muon_optimizer(model, muon_matrix_lr=0.02, adam_lr=3e-4, weight_decay=0.1)

    muon_param_ids = {id(p) for g in opt.param_groups if g["kind"] == "muon" for p in g["params"]}
    grouped_3d = [p for n, p in model.named_parameters() if getattr(p, "_is_grouped_expert", False)]
    assert grouped_3d, "no grouped-expert params found (grouped flag not honored?)"
    for p in grouped_3d:
        assert p.dim() == 3
        assert id(p) in muon_param_ids, "3D grouped-expert param did not route to Muon"

    # Each 3D grouped param must have landed in a Muon shape-group whose
    # second-momentum buffer will be sized [n, E, H, 1] or [n, E, 1, D] — verify
    # the shape-group keys the optimizer built include the 3D shapes.
    muon_shapes = {tuple(g["params"][0].shape) for g in opt.param_groups if g["kind"] == "muon"}
    for p in grouped_3d:
        assert tuple(p.shape) in muon_shapes


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_grouped_muon_step_runs_on_cuda(monkeypatch):
    """A full Muon step over the mixed 2D + 3D grouped shape-groups runs on GPU.

    The fused Newton-Schulz kernel is torch.compiled for CUDA (bf16); it is not
    a supported CPU path, so this end-to-end optimizer step is CUDA-gated.
    """
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Muon fused kernel requires CUDA")

    from moegpt.models import GPTModel
    from moegpt.optim import build_muon_optimizer

    monkeypatch.setenv("MOEEVOLVE_GROUPED", "1")
    cfg = _moe_config()
    model = GPTModel(cfg).cuda()
    opt = build_muon_optimizer(model, muon_matrix_lr=0.02, adam_lr=3e-4, weight_decay=0.1)

    x = torch.randint(0, cfg.vocab_size, (2, cfg.context_window), device="cuda")
    _, loss = model(x, x)
    loss.backward()
    opt.step()  # must not raise on the 3D grouped-expert shape-groups


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_from_scratch_grouped_init_matches_loop(monkeypatch):
    """A from-scratch grouped GPTModel inits its routed experts identically to the
    loop path: w1/w2 ~ N(0, init_std), w3 residual-scaled by 1/sqrt(2*n_layers).

    Guards the bug where GroupedExperts' raw nn.Parameters escaped
    model.apply(init_weights) and kept the kaiming default (hotter, un-scaled w3).
    """
    import torch

    from moegpt.models import GPTModel

    cfg = _moe_config()
    n_layers = cfg.n_layers
    init_std = cfg.init_std
    resid_std = init_std / (2 * n_layers) ** 0.5

    # Loop model (flags off): read a routed expert's w1 / w3 std as the reference.
    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    torch.manual_seed(0)
    loop_model = GPTModel(cfg)
    loop_moe = [m for m in loop_model.modules() if m.__class__.__name__ == "MoEBlock"][0]
    loop_w1_std = loop_moe.experts[0].swiglu.w1.weight.std().item()
    loop_w3_std = loop_moe.experts[0].swiglu.w3.weight.std().item()

    # Grouped model (flag on): the grouped params must match the same statistics.
    monkeypatch.setenv("MOEEVOLVE_GROUPED", "1")
    torch.manual_seed(0)
    grp_model = GPTModel(cfg)
    grp_moe = [m for m in grp_model.modules() if m.__class__.__name__ == "MoEBlock"][0]
    assert grp_moe.grouped is not None
    g_w1_std = grp_moe.grouped.w1_EHD.std().item()
    g_w3_std = grp_moe.grouped.w3_EDH.std().item()

    # w1: both ~ init_std; w3: both ~ init_std/sqrt(2*n_layers) (the residual scale).
    assert abs(g_w1_std - init_std) < 0.15 * init_std, f"grouped w1 std {g_w1_std:.4f} != ~{init_std}"
    assert abs(g_w3_std - resid_std) < 0.25 * resid_std, \
        f"grouped w3 std {g_w3_std:.5f} != residual-scaled ~{resid_std:.5f} (kaiming leak?)"
    # And grouped w1/w3 stats track the loop path (same intended init).
    assert abs(g_w1_std - loop_w1_std) < 0.15 * init_std
    assert abs(g_w3_std - loop_w3_std) < 0.25 * resid_std
