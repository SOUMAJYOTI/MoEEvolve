"""Import-graph / package-wiring tests for the timm-style moegpt layout.

The refactor's main risk is wiring: lazy ``__getattr__`` exports (PEP 562) that
name a symbol which no longer resolves, or an import cycle in the torch path.
These tests catch both cheaply.

  * Torch-free tier: every name in each package's ``__all__`` must resolve, and
    ``import moegpt`` must work without torch (only GPTConfig + param_count are
    exercised at the top level).
  * Torch-gated tier (skipped locally, runs on the GPU pod): build a tiny
    GPTModel / HyperGPTModel through the registry and run a forward, and build
    the Muon optimizer over it — the end-to-end path train.py takes.
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_TIKTOKEN = importlib.util.find_spec("tiktoken") is not None

# Packages importable (and whose __all__ resolves) without torch. Excluded:
# ``moegpt.layers`` (eagerly imports torch nn.Modules) and ``moegpt.utils``
# (eagerly imports the torch-dependent dist helpers). Both are exercised by the
# torch-gated tests below.
_TORCH_FREE_ALL = ["moegpt", "moegpt.models", "moegpt.moe", "moegpt.data"]


@pytest.mark.parametrize("modname", _TORCH_FREE_ALL)
def test_all_names_resolve(modname):
    """Every symbol listed in __all__ must be gettable (no lazy-export typos).

    Names that legitimately require torch/tiktoken raise ModuleNotFoundError on
    the underlying import — that's a satisfied lazy export, not a wiring bug, so
    we only fail on AttributeError (the name has no __getattr__ branch at all).
    """
    mod = importlib.import_module(modname)
    for name in getattr(mod, "__all__", []):
        try:
            getattr(mod, name)
        except ModuleNotFoundError:
            # torch/tiktoken absent — the lazy branch exists and fired correctly.
            pass
        except AttributeError as e:
            pytest.fail(f"{modname}.__all__ names {name!r} but it does not resolve: {e}")


def test_top_level_import_is_torch_free():
    import moegpt

    # These two must work with no torch installed.
    assert moegpt.GPTConfig.__name__ == "GPTConfig"
    r = moegpt.param_count.count_params(
        d_model=768, n_layers=12, n_routed_experts=192, topk=4,
        n_shared_experts=1, moe_expert_hidden=256, shared_expert_hidden=512,
        moe_dense_layers=1, tie_embeddings=True,
    )
    # The settled 1.34B / 117M geometry.
    assert r["total"] == 1_336_756_032
    assert r["active"] == 117_000_000


@pytest.mark.skipif(not _HAS_TIKTOKEN, reason="tiktoken unavailable")
def test_tokenizer_torch_free():
    from moegpt.data.tokenizer import GPT2Tokenizer

    tok = GPT2Tokenizer()
    assert tok.vocab_size == 50257


def _tiny_config():
    from moegpt.models import GPTConfig

    return GPTConfig(
        vocab_size=256, context_window=32, d_model=64, n_layers=3, n_heads=4,
        n_experts=8, topk=2, n_shared_experts=1, moe_expert_hidden=32,
        shared_expert_hidden=32, moe_dense_layers=1, attention_type="gated",
        rope_pos_embds=True, norm_layer_type="rmsnorm", tie_embeddings=True,
    )


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_create_model_forward_and_muon_build():
    """End-to-end wiring: registry -> model -> forward -> Muon optimizer."""
    import torch

    from moegpt.models import create_model
    from moegpt.optim import build_muon_optimizer

    cfg = _tiny_config()
    model = create_model("gpt", cfg)  # dispatches to GPTModel (hc_branches None)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context_window))
    tgt = torch.randint(0, cfg.vocab_size, (2, cfg.context_window))
    logits, loss = model(idx, tgt)
    assert logits.shape == (2, cfg.context_window, cfg.vocab_size)
    assert loss.dim() == 0 and torch.isfinite(loss)

    # The exact grouping train.py uses; must not raise on our param shapes.
    opt = build_muon_optimizer(model, muon_matrix_lr=0.02, adam_lr=3e-4, weight_decay=0.1)
    assert any(g["kind"] == "muon" for g in opt.param_groups)
    assert any(g["kind"] == "adamw" for g in opt.param_groups)


@pytest.mark.skipif(not _HAS_TORCH, reason="torch unavailable (runs on GPU pod)")
def test_hyper_model_forward():
    import torch

    from moegpt.models import GPTConfig, build_model

    cfg = GPTConfig(
        vocab_size=256, context_window=32, d_model=64, n_layers=2, n_heads=4,
        n_experts=8, topk=2, n_shared_experts=1, moe_expert_hidden=32,
        moe_dense_layers=1, attention_type="gated", rope_pos_embds=True,
        norm_layer_type="rmsnorm", hc_branches=2,
    )
    model = build_model(cfg)  # hc_branches set -> HyperGPTModel
    assert type(model).__name__ == "HyperGPTModel"
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context_window))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, cfg.context_window, cfg.vocab_size)
    assert torch.isfinite(loss)
