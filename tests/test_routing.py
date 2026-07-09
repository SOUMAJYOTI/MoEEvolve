"""Routing-strategy registry + per-strategy parity/behavior tests.

Strategies are added one per commit; this file grows with them. The invariant
every strategy must satisfy: return exactly ``topk`` static int64 indices per
token, and combine weights that sum to 1 over the selected experts. The seam
must be behavior-preserving for the baseline (the default routing_type).

Torch-free tier: registry wiring. Torch-gated tier (GPU pod): the numerical
selection/gate checks.
"""

from __future__ import annotations

import importlib.util

import pytest

_HAS_TORCH = importlib.util.find_spec("torch") is not None


# The routing package imports torch (strategies are nn.Modules), so even the
# registry-wiring tests require torch — gate them on the pod too.
@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (moegpt.routing imports torch)")
def test_registry_lists_baseline():
    from moegpt.routing import list_routing

    assert "baseline" in list_routing()


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (moegpt.routing imports torch)")
def test_build_unknown_raises():
    from moegpt.routing import build_routing

    with pytest.raises(ValueError, match="unknown routing_type"):
        build_routing("does-not-exist", 8, 2, None)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (moegpt.routing imports torch)")
def test_duplicate_registration_raises():
    from moegpt.routing.base import register_routing

    with pytest.raises(ValueError, match="already registered"):
        @register_routing("baseline")
        class _Dup:
            pass


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_baseline_select_shapes_and_gate_sums_to_one():
    import torch

    from moegpt.routing import build_routing

    E, K = 8, 2
    strat = build_routing("baseline", E, K, None)
    logits = torch.randn(2, 4, E)
    gates, idx = strat.select(logits, training=True)
    assert gates.shape == (2, 4, K)
    assert idx.shape == (2, 4, K) and idx.dtype == torch.int64
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2, 4), atol=1e-5)
    assert strat.uses_batch_aux is True


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_baseline_matches_reference_topk_softmax():
    """The seam's baseline must equal the original inline top-k + softmax math."""
    import torch
    import torch.nn.functional as F

    from moegpt.routing import build_routing

    torch.manual_seed(0)
    E, K = 16, 4
    strat = build_routing("baseline", E, K, None)
    logits = torch.randn(3, 5, E)
    gates, idx = strat.select(logits, training=True)

    # reference
    ref_topk, ref_idx = torch.topk(logits, k=K, dim=-1)
    ref_gates = F.softmax(ref_topk, dim=-1)
    assert torch.equal(idx, ref_idx)
    assert torch.allclose(gates, ref_gates, atol=1e-6)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_router_delegates_to_strategy():
    """Router.forward returns (gates, indices, logits) with the strategy's selection."""
    import torch

    from moegpt.models import GPTConfig
    from moegpt.moe.router import Router

    cfg = GPTConfig(vocab_size=256, context_window=16, d_model=32, n_layers=1,
                    n_heads=4, n_experts=8, topk=2, routing_type="baseline")
    r = Router(32, 8, 2, config=cfg)
    x = torch.randn(2, 4, 32)
    gates, idx, logits = r(x)
    assert logits.shape == (2, 4, 8)
    assert gates.shape == (2, 4, 2) and idx.shape == (2, 4, 2)
    assert r.uses_batch_aux is True


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_moeblock_baseline_unchanged(monkeypatch):
    """A baseline MoEBlock still trains: forward runs, aux_loss is the Switch term."""
    import torch

    from moegpt.models import GPTConfig
    from moegpt.moe.block import MoEBlock

    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    monkeypatch.delenv("MOEEVOLVE_EP", raising=False)
    cfg = GPTConfig(vocab_size=256, context_window=16, d_model=32, n_layers=2,
                    n_heads=4, n_experts=8, topk=2, moe_aux_loss_coeff=0.01,
                    routing_type="baseline")
    block = MoEBlock(cfg)
    x = torch.randn(2, 4, 32)
    out = block(x)
    assert out.shape == (2, 4, 32)
    assert block.aux_loss.item() > 0.0  # baseline adds the batch aux loss
    assert block.tok_per_expert is not None and block.tok_per_expert.numel() == 8


# --------------------------------------------------------------------------- #
# sigmoid_auxfree (DeepSeek-V3 loss-free bias controller)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_sigmoid_auxfree_registered_and_no_batch_aux():
    from moegpt.routing import build_routing, list_routing

    assert "sigmoid_auxfree" in list_routing()
    s = build_routing("sigmoid_auxfree", 8, 2, None)
    assert s.uses_batch_aux is False


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_sigmoid_auxfree_select_shapes_and_clean_gate():
    import torch

    from moegpt.routing import build_routing

    E, K = 16, 4
    s = build_routing("sigmoid_auxfree", E, K, None)
    logits = torch.randn(2, 4, E)
    gates, idx = s.select(logits, training=True)
    assert gates.shape == (2, 4, K) and idx.shape == (2, 4, K) and idx.dtype == torch.int64
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2, 4), atol=1e-5)
    # With zero bias, selection == top-k of raw sigmoid == top-k of raw logits
    # (sigmoid is monotonic), and the gate is the renormalized clean sigmoid.
    ref_idx = torch.topk(torch.sigmoid(logits), k=K, dim=-1).indices
    assert torch.equal(idx, ref_idx)
    sc = torch.gather(torch.sigmoid(logits), -1, idx)
    ref_gates = sc / (sc.sum(dim=-1, keepdim=True) + 1e-20)
    assert torch.allclose(gates, ref_gates, atol=1e-6)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_sigmoid_auxfree_bias_controller_balances():
    """The loss-free controller must raise the bias of under-loaded experts and
    lower over-loaded ones, and keep the bias zero-mean (bias_centering)."""
    import torch

    from moegpt.models import GPTConfig
    from moegpt.routing import build_routing

    cfg = GPTConfig(vocab_size=64, context_window=8, d_model=16, n_layers=1,
                    n_heads=2, n_experts=4, topk=1, routing_type="sigmoid_auxfree",
                    moe_bias_update_rate=1e-2)
    s = build_routing("sigmoid_auxfree", 4, 1, cfg)
    assert torch.allclose(s.bias, torch.zeros(4))
    # expert 0 wildly overloaded, expert 3 starved
    counts = torch.tensor([100.0, 10.0, 10.0, 0.0])
    s.update(counts)
    # under-loaded (3) bias goes up, over-loaded (0) goes down
    assert s.bias[3] > s.bias[0]
    assert s.bias[0] < 0 and s.bias[3] > 0
    # zero-mean centering
    assert abs(float(s.bias.mean())) < 1e-6


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_sigmoid_auxfree_update_rate_zero_is_noop():
    import torch

    from moegpt.routing import build_routing

    s = build_routing("sigmoid_auxfree", 4, 1, None)  # no config -> rate 0
    s.update(torch.tensor([100.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(s.bias, torch.zeros(4))  # no controller when rate==0


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_moeblock_auxfree_no_batch_aux_and_update(monkeypatch):
    """A sigmoid_auxfree MoEBlock: aux_loss is 0 (no Switch term), update_bias
    moves the bias buffer once per step from the forward's counts."""
    import torch

    from moegpt.models import GPTConfig
    from moegpt.moe.block import MoEBlock

    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    cfg = GPTConfig(vocab_size=256, context_window=16, d_model=32, n_layers=2,
                    n_heads=4, n_experts=8, topk=2, moe_aux_loss_coeff=0.01,
                    routing_type="sigmoid_auxfree", moe_bias_update_rate=1e-2)
    block = MoEBlock(cfg)
    x = torch.randn(2, 8, 32)
    out = block(x)
    assert out.shape == (2, 8, 32)
    # aux-free keeps a LIGHT sequence-level aux floor (§6.6), not the Switch batch
    # aux — so aux_loss is > 0 but comes from the seq path.
    assert block.aux_loss.item() > 0.0
    assert block.router.strategy.uses_batch_aux is False
    assert block.router.strategy.uses_seq_aux is True
    before = block.router.strategy.bias.clone()
    block.update_bias()
    assert not torch.allclose(before, block.router.strategy.bias)  # controller moved it


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_auxfree_controller_uses_grad_accum_summed_counts(monkeypatch):
    """Under grad-accum the controller must balance on the SUMMED counts across
    micro-batches, not just the last one. Two forwards then one update_bias must
    consume the sum; update_bias resets the accumulator."""
    import torch

    from moegpt.models import GPTConfig
    from moegpt.moe.block import MoEBlock

    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    cfg = GPTConfig(vocab_size=256, context_window=16, d_model=32, n_layers=2,
                    n_heads=4, n_experts=8, topk=2, routing_type="sigmoid_auxfree",
                    moe_bias_update_rate=1e-2)
    block = MoEBlock(cfg).train()
    x1 = torch.randn(2, 8, 32)
    x2 = torch.randn(2, 8, 32)
    block(x1)
    accum_after_1 = block.tok_per_expert_accum.clone()
    block(x2)
    # accumulator summed both micro-batches; total tokens = 2 * (2*8) * topk
    assert block.tok_per_expert_accum.sum().item() == 2 * (2 * 8) * cfg.topk
    assert not torch.equal(accum_after_1, block.tok_per_expert_accum)  # grew
    block.update_bias()
    assert block.tok_per_expert_accum is None  # reset for next optimizer step


# --------------------------------------------------------------------------- #
# sinkhorn_bal (corrected OT-balanced selection)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_sinkhorn_registered_shapes_and_no_batch_aux():
    import torch

    from moegpt.routing import build_routing, list_routing

    assert "sinkhorn_bal" in list_routing()
    s = build_routing("sinkhorn_bal", 8, 2, None)
    assert s.uses_batch_aux is False
    gates, idx = s.select(torch.randn(2, 4, 8), training=True)
    assert gates.shape == (2, 4, 2) and idx.shape == (2, 4, 2) and idx.dtype == torch.int64
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2, 4), atol=1e-5)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_sinkhorn_balances_better_than_raw_topk():
    """On skewed logits (a few experts dominate), sinkhorn selection must spread
    load more evenly than raw top-k — i.e. lower max per-expert load."""
    import torch

    from moegpt.routing import build_routing

    torch.manual_seed(0)
    E, K, N = 32, 4, 2048
    # skewed: expert affinity strongly biased toward the first few experts
    bias = torch.linspace(4.0, 0.0, E)                 # experts 0.. strongly preferred
    logits = (torch.randn(1, N, E) + bias).float()

    s = build_routing("sinkhorn_bal", E, K, None)
    _, idx = s.select(logits, training=True)
    load = torch.bincount(idx.reshape(-1), minlength=E).float()

    raw_idx = torch.topk(logits, k=K, dim=-1).indices
    raw_load = torch.bincount(raw_idx.reshape(-1), minlength=E).float()

    # sinkhorn's busiest expert should carry far less than raw top-k's busiest.
    assert load.max() < raw_load.max()
    # and it should starve fewer experts (0-load experts)
    assert (load == 0).sum() <= (raw_load == 0).sum()


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_sinkhorn_moeblock_trains(monkeypatch):
    import torch

    from moegpt.models import GPTConfig
    from moegpt.moe.block import MoEBlock

    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    cfg = GPTConfig(vocab_size=256, context_window=16, d_model=32, n_layers=2,
                    n_heads=4, n_experts=16, topk=4, routing_type="sinkhorn_bal",
                    sinkhorn_iters=4, sinkhorn_eps=0.5)
    block = MoEBlock(cfg)
    out = block(torch.randn(2, 8, 32))
    assert out.shape == (2, 8, 32)
    assert float(block.aux_loss) == 0.0   # structurally balanced -> no Switch aux


# --------------------------------------------------------------------------- #
# quantile_balance (Su Jianlin loss-free, hyperparameter-free)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_qbal_registered_shapes_and_no_batch_aux():
    import torch

    from moegpt.routing import build_routing, list_routing

    assert "quantile_balance" in list_routing()
    s = build_routing("quantile_balance", 8, 2, None)
    assert s.uses_batch_aux is False
    gates, idx = s.select(torch.randn(2, 4, 8), training=True)
    assert gates.shape == (2, 4, 2) and idx.shape == (2, 4, 2) and idx.dtype == torch.int64
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2, 4), atol=1e-5)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_qbal_causal_beta_update_and_balances():
    """beta updates from the batch (train only) and, once converged, spreads load
    more evenly than raw top-k on skewed logits. eval must NOT move beta."""
    import torch

    from moegpt.routing import build_routing

    torch.manual_seed(0)
    E, K, N = 32, 4, 2048
    bias = torch.linspace(4.0, 0.0, E)
    logits = (torch.randn(1, N, E) + bias).float()

    s = build_routing("quantile_balance", E, K, None)
    assert torch.allclose(s.beta, torch.zeros(E))
    # eval must not update beta (no leakage / determinism)
    s.select(logits, training=False)
    assert torch.allclose(s.beta, torch.zeros(E))
    # a few train steps let beta converge toward the balancing bias
    for _ in range(5):
        _, idx = s.select(logits, training=True)
    assert not torch.allclose(s.beta, torch.zeros(E))
    load = torch.bincount(idx.reshape(-1), minlength=E).float()
    raw_load = torch.bincount(torch.topk(logits, K, dim=-1).indices.reshape(-1), minlength=E).float()
    assert load.max() < raw_load.max()          # busier expert carries less
    assert (load == 0).sum() <= (raw_load == 0).sum()


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_qbal_moeblock_trains(monkeypatch):
    import torch

    from moegpt.models import GPTConfig
    from moegpt.moe.block import MoEBlock

    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    cfg = GPTConfig(vocab_size=256, context_window=16, d_model=32, n_layers=2,
                    n_heads=4, n_experts=16, topk=4, routing_type="quantile_balance")
    block = MoEBlock(cfg)
    out = block(torch.randn(2, 8, 32))
    assert out.shape == (2, 8, 32)
    assert float(block.aux_loss) == 0.0


# --------------------------------------------------------------------------- #
# dynamic_top_p (nucleus routing, fixed-K static-slot reframing)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_dtopp_registered_shapes_gate_and_keeps_batch_aux():
    import torch

    from moegpt.routing import build_routing, list_routing

    assert "dynamic_top_p" in list_routing()
    s = build_routing("dynamic_top_p", 16, 4, None)
    assert s.uses_batch_aux is True   # nucleus pruning doesn't guarantee balance
    gates, idx = s.select(torch.randn(2, 4, 16), training=True)
    assert gates.shape == (2, 4, 4) and idx.shape == (2, 4, 4) and idx.dtype == torch.int64
    # surviving gates renormalize to 1 over the (>=1) kept nucleus slots
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2, 4), atol=1e-5)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_dtopp_prunes_and_effective_k_below_K():
    """The nucleus must zero some slots (effective activated count < K on average)
    yet always keep >=1 expert per token; and it's deterministic (train==eval)."""
    import torch

    torch.manual_seed(0)
    from moegpt.routing import build_routing

    E, K = 32, 8
    s = build_routing("dynamic_top_p", E, K, None)
    logits = torch.randn(1, 512, E)
    gates, idx = s.select(logits, training=True)
    active = (gates > 0).sum(dim=-1).float()      # activated experts per token
    assert (active >= 1).all()                    # slot 0 always kept
    assert active.mean() < K                       # nucleus actually prunes
    # deterministic: eval gives the same result as train (no randomness)
    gates_eval, idx_eval = s.select(logits, training=False)
    assert torch.equal(idx, idx_eval) and torch.allclose(gates, gates_eval)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_dtopp_moeblock_trains(monkeypatch):
    import torch

    from moegpt.models import GPTConfig
    from moegpt.moe.block import MoEBlock

    monkeypatch.delenv("MOEEVOLVE_GROUPED", raising=False)
    cfg = GPTConfig(vocab_size=256, context_window=16, d_model=32, n_layers=2,
                    n_heads=4, n_experts=16, topk=8, moe_aux_loss_coeff=0.01,
                    routing_type="dynamic_top_p")
    block = MoEBlock(cfg)
    out = block(torch.randn(2, 8, 32))
    assert out.shape == (2, 8, 32)
    assert block.aux_loss.item() > 0.0   # dtopp keeps the batch aux loss
