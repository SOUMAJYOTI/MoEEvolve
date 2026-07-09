# moegpt

A from-scratch granular Mixture-of-Experts GPT, organized timm-style: a small
set of composable namespaces with string→builder factories and registries
instead of monolithic files.

## Namespaces

| Package | Contents |
|---------|----------|
| `moegpt.models` | `GPTConfig` (the dispatch table), `GPTModel` / `HyperGPTModel`, transformer blocks, and a model registry (`create_model` / `build_model` / `@register_model`). |
| `moegpt.layers` | Reusable blocks: `RMSNorm` / `CustomLayerNorm` (`get_norm_layer`), `SwiGLU`, `custom_cross_entropy`, `HyperNetwork`, and the attention family `attention/{softmax,gated,rope,mla}.py` behind `build_attention`. |
| `moegpt.moe` | `MoEBlock` / `Router` / `Expert` + the torch-free `param_count` analytic parameter calculator. |
| `moegpt.optim` | The fused `MuonAdamW` optimizer + `build_muon_optimizer` param-grouping factory. |
| `moegpt.data` | `GPT2Tokenizer`, `MemmapTokenDataset`, `create_distributed_dataloader`. |
| `moegpt.utils` | Distributed helpers (`setup_distributed` / `is_main_process` / …) + the MoE-aware `PerfTracker`. |

## Design notes

- **Configuration is the dispatch table.** Almost every architectural choice is
  a field on `GPTConfig`; the builders (`build_attention`, `build_ff`,
  `build_model`) branch on it. Adding a variant = add a field + a branch, no new
  factory file.
- **Torch-free top level.** `import moegpt` pulls in only `GPTConfig` and the
  torch-free `param_count`, so geometry planning works without torch installed.
  Torch-dependent names (models, optim, `PerfTracker`, tokenizer) resolve lazily
  via module `__getattr__`.
- **Static-shape MoE dispatch is load-bearing.** `MoEBlock` uses a fixed
  per-expert capacity buffer so every expert is invoked every step (every weight
  gets a gradient). That keeps Muon's stacked same-shape matrix count constant
  and lets `torch.compile(fullgraph=True)` compile once. Any routing change must
  preserve static shapes + the every-expert-gradient property.

## Settled geometry (1.34B / 117M active)

d768 · L12 (layer 0 dense + 11 MoE) · 192 routed granular experts (hidden 256,
top-4) · 1 coarse shared expert (hidden 512) · gated+RoPE attention · RMSNorm ·
tied embeddings → **1,336,756,032 total / 117,000,000 active / 91.2% sparse**.
Verify with `python -m moegpt.moe.param_count` or `param_count.from_config(cfg)`.
