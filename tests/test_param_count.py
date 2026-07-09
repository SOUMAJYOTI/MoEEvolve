"""Tests for the analytic parameter counter (moegpt.moe.param_count).

Two tiers:
  * Torch-free algebra tests — the counter must satisfy its own documented
    per-component formulas and invariants (active <= total, sparsity in [0,1],
    tie_embeddings removes exactly one vocab*d block). These run anywhere.
  * A torch-gated equivalence test (skipped when torch is unavailable, i.e.
    locally; runs on the GPU pod) asserting the analytic total EXACTLY matches
    a real ``GPTModel``'s ``sum(p.numel())`` — the property the module claims.
"""

from __future__ import annotations

import importlib.util

import pytest

from moegpt.moe import param_count as pc


def test_swiglu_params_formula():
    # SwiGLU = 3 matrices d<->hidden, no bias.
    assert pc.swiglu_params(768, 256) == 3 * 768 * 256


def test_total_equals_component_sum():
    r = pc.count_params(
        d_model=768,
        n_layers=12,
        vocab_size=50304,
        n_routed_experts=192,
        topk=8,
        n_shared_experts=1,
        moe_expert_hidden=256,
        shared_expert_hidden=512,
        moe_dense_layers=1,
        tie_embeddings=True,
        attn_kind="gated_rope",
    )
    b = r["breakdown"]
    recomputed = (
        b["token_emb"]
        + b["head"]
        + b["attn"]
        + b["norms"]
        + b["dense_ffn"]
        + b["routed_experts"]
        + b["shared_experts"]
        + b["router"]
    )
    assert recomputed == r["total"]


def test_active_le_total_and_sparsity_bounds():
    r = pc.count_params(
        d_model=768,
        n_layers=12,
        n_routed_experts=192,
        topk=8,
        n_shared_experts=1,
        moe_expert_hidden=256,
        moe_dense_layers=1,
    )
    assert 0 < r["active"] <= r["total"]
    assert 0.0 <= r["sparsity"] < 1.0
    assert r["total_over_active"] >= 1.0


def test_tie_embeddings_removes_one_vocab_block():
    kw = dict(
        d_model=512,
        n_layers=8,
        vocab_size=50304,
        n_routed_experts=32,
        topk=4,
        n_shared_experts=1,
        moe_expert_hidden=256,
        moe_dense_layers=1,
    )
    tied = pc.count_params(tie_embeddings=True, **kw)
    untied = pc.count_params(tie_embeddings=False, **kw)
    assert untied["total"] - tied["total"] == 50304 * 512
    assert tied["breakdown"]["head"] == 0


def test_dense_only_has_no_routed_experts():
    # moe_dense_layers == n_layers -> every layer dense -> zero routed experts.
    r = pc.count_params(d_model=256, n_layers=4, n_routed_experts=16, topk=2, moe_dense_layers=4)
    assert r["breakdown"]["routed_experts"] == 0
    assert r["active"] == r["total"]  # nothing sparse => active == total


_HAS_TORCH = importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_analytic_matches_real_model():
    """The module's headline claim: analytic total == real nn param count."""
    from moegpt.models import GPTConfig, GPTModel

    cfg = GPTConfig(
        vocab_size=50304,
        context_window=128,
        d_model=256,
        n_layers=4,
        n_heads=4,
        n_experts=16,
        topk=2,
        n_shared_experts=1,
        moe_expert_hidden=128,
        shared_expert_hidden=128,
        moe_dense_layers=1,
        attention_type="gated",
        rope_pos_embds=True,
        norm_layer_type="rmsnorm",
        tie_embeddings=True,
    )
    model = GPTModel(cfg)
    real = sum(p.numel() for p in model.parameters())
    analytic = pc.from_config(cfg)["total"]
    assert analytic == real, f"analytic {analytic:,} != real {real:,}"
