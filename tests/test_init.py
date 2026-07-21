"""Weight-init tests, incl. the optional zero-router-init trick.

Torch-gated tier (runs on the GPU pod): building a model and inspecting the
router-gate weights requires torch. The default path (router_init_std=None)
must leave the gate init'd like any other Linear; setting it to 0.0 must zero
the gate weight so every expert sees an identical logit at step 0.
"""

from __future__ import annotations

import importlib.util

import pytest

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _tiny_moe_config(router_init_std):
    from moegpt.models import GPTConfig

    return GPTConfig(
        vocab_size=256, context_window=32, d_model=64, n_layers=4, n_heads=4,
        norm_layer_type="rmsnorm", attention_type="gated", rope_pos_embds=True,
        n_experts=8, topk=2, n_shared_experts=1, moe_expert_hidden=32,
        shared_expert_hidden=64, moe_dense_layers=1, tie_embeddings=True,
        router_init_std=router_init_std,
    )


def _router_gates(model):
    return [m.linear for name, m in model.named_modules() if type(m).__name__ == "Router"]


def test_router_init_std_default_is_none():
    """Torch-free: the field defaults to None (behavior unchanged)."""
    from moegpt.models import GPTConfig

    c = GPTConfig(vocab_size=256, context_window=32, d_model=64, n_layers=4,
                  n_heads=4, n_experts=8, topk=2)
    assert c.router_init_std is None


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_default_router_gate_is_nonzero():
    from moegpt.models.registry import build_model

    model = build_model(_tiny_moe_config(None))
    gates = _router_gates(model)
    assert gates, "expected at least one MoE router"
    for g in gates:
        assert float(g.weight.std()) > 0.01  # standard init_std path, not zeroed


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_zero_router_init_zeroes_gate_and_gives_uniform_logits():
    import torch

    from moegpt.models.registry import build_model

    model = build_model(_tiny_moe_config(0.0))
    gates = _router_gates(model)
    assert gates, "expected at least one MoE router"
    for g in gates:
        # weight exactly zero, bias already zero-init'd -> logits identically 0
        assert torch.count_nonzero(g.weight) == 0
        assert g.bias is None or torch.count_nonzero(g.bias) == 0

    # step-0 gate logits are identical across experts for every token
    x = torch.randn(2, 8, 64)
    logits = gates[0](x)
    assert torch.allclose(logits, logits[..., :1].expand_as(logits))


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_zero_router_init_leaves_other_linears_untouched():
    """The override is scoped to the tagged router gate, not every Linear."""
    from moegpt.models.registry import build_model

    model = build_model(_tiny_moe_config(0.0))
    # a non-router 2D weight (e.g. attention out_proj / expert w1) must stay
    # normally initialized even when the router gate is zeroed.
    non_router_nonzero = False
    for name, p in model.named_parameters():
        if "router" in name or p.dim() < 2:
            continue
        if float(p.std()) > 0.0:
            non_router_nonzero = True
            break
    assert non_router_nonzero
