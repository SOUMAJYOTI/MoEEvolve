"""Tests for the master config registry (moegpt.configs) — torch-free.

Guards the "best HPs per (algorithm x scale)" table: every champion references a
real model scale + a real routing strategy name, the settled 1B scale matches
the canonical param count, and lookups behave (absent cell -> None, never a
guess).
"""

from __future__ import annotations

import pytest

from moegpt.configs import SCALES, best_hp, get_scale, list_champions, scales_for
from moegpt.moe import param_count as pc


def test_scales_present_and_1b_matches_canonical_count():
    assert "proxy_d512" in SCALES and "moe_1b" in SCALES
    s = get_scale("moe_1b")
    r = pc.count_params(
        d_model=s.d_model, n_layers=s.n_layers, n_routed_experts=s.n_experts,
        topk=s.topk, n_shared_experts=s.n_shared_experts,
        moe_expert_hidden=s.moe_expert_hidden, shared_expert_hidden=s.shared_expert_hidden,
        moe_dense_layers=s.moe_dense_layers, tie_embeddings=s.tie_embeddings,
    )
    # the settled 1B point. As of 2026-07-21 the shared expert is the same width as a
    # routed expert (shared_hidden 256, not the old coarse 512), so the totals dropped
    # from 1.337B/117M to 1.330B/110.5M (91.7% sparse).
    assert r["total"] == 1_330_267_968
    assert r["active"] == 110_511_936


def test_get_scale_unknown_raises():
    with pytest.raises(ValueError, match="unknown scale"):
        get_scale("does-not-exist")


def test_every_champion_references_real_scale():
    for hp in list_champions():
        assert hp.scale in SCALES, f"champion {hp.routing} references unknown scale {hp.scale}"


def test_champion_routings_are_registered_strategies():
    # The config table must only name routing strategies that actually exist in
    # the routing registry (else a champion points at a non-existent router).
    try:
        from moegpt.routing import list_routing
    except ModuleNotFoundError:
        pytest.skip("torch unavailable (moegpt.routing imports torch)")
    known = set(list_routing())
    for hp in list_champions():
        assert hp.routing in known, f"champion routing {hp.routing!r} not in {known}"


def test_best_hp_lookup_and_absent_is_none():
    # a recorded cell
    hp = best_hp("baseline", "moe_1b")
    assert hp is not None
    assert hp.lr == 5e-3 and hp.batch_size == 640 and hp.tpp == 70.0
    assert hp.val_loss == 2.579 and hp.provenance  # provenance is never empty
    # an unsearched cell -> honest None (not a guessed default)
    assert best_hp("dynamic_top_p", "moe_1b") is None


def test_sweep_env_carries_routing_and_extra():
    hp = best_hp("sigmoid_auxfree", "moe_1b")
    env = hp.sweep_env()
    assert env["PERFGPT_ROUTING"] == "sigmoid_auxfree"
    # the aux-free width-robust fix knobs are carried
    assert env["MOEEVOLVE_INPUT_NORM"] == "1"
    assert env["MOEEVOLVE_Z_LOSS_COEFF"] == "0.0"
    assert env["MOEEVOLVE_BIAS_UPDATE_RATE"] == "1e-3"


def test_scales_for_lists_searched_scales():
    assert "moe_1b" in scales_for("baseline")
    assert "proxy_d512" in scales_for("sinkhorn_bal")
    # dynamic_top_p was searched at the TPP20 proxy scales (Phase 2b + Phase 3),
    # but not at the settled 1B point.
    assert "proxy_d512_tpp20" in scales_for("dynamic_top_p")
    assert "moe_1b" not in scales_for("dynamic_top_p")


def test_all_champions_have_provenance():
    # every recorded champion must be traceable (logbook week + commit/job).
    for hp in list_champions():
        assert hp.provenance and "logbook/" in hp.provenance
