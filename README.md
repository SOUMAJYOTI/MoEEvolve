# MoEEvolve

Minimal, standalone **`autoresearch`-style PyTorch training repository** for sparse **Mamba-2 Hybrid Mixture-of-Experts (MoE)** language models.

The repository is intentionally self-contained—just model definitions (`moegpt/`), architecture presets (`configs/`), FineWeb-Edu data preparation (`prepare_data.py`), a single-file training entry point (`train.py`), and fast CPU smoke tests (`tests/`). There is no embedded search daemon or orchestration framework: **one invocation trains and evaluates one model**, emitting deterministic JSON/JSONL artifacts (`config.json`, `metrics.jsonl`, `DONE.json`) designed for autonomous coding-agent loops, routing/stability experiments, or scaling sweeps.

---

## Repository Layout

```text
.
├── train.py               # Single-file DDP + Expert-Parallel AdamW training & evaluation loop
├── training_math.py       # EP-aware global gradient-norm reduction and clipping
├── prepare_data.py        # Streams FineWeb-Edu (sample-10BT) -> disjoint uint16 train.bin & val.bin
├── configs/               # Width & depth geometry presets (51m-128m, q12-96m, q16-187m, d768-L12/16/24)
├── moegpt/
│   ├── layers/attention/  # 3:1 Mamba-2 SSD mixer + Gated RoPE attention (virtual sinks, QK-norm)
│   ├── layers/moe/        # Sparse MoE block, CUTLASS grouped-GEMM & padded dispatch, analytic param counter
│   ├── layers/peri_ln.py  # Scalar Peri-LN residual-branch normalization (g0 = 0.02)
│   ├── models/            # GPTConfig, TransformerBlock, GPTModel, SSM-muP weight initialization
│   ├── optim/             # AdamW parameter-group builder with muP width & fan-in scaling
│   └── routing/           # Pluggable @register_routing registry + default Sinkhorn router
└── tests/
    └── test_smoke.py      # CPU unit, numerical-stability, param-count, and end-to-end smoke tests
```

---

## Architecture & Baseline Recipe

Every preset shares a unified hybrid sparse-MoE recipe at a **4,096-token context window**:

- **3:1 Mamba-2 Hybrid Backbone (`[M, M, M, A]` by default; configurable per-block `M`/`A` schedule):**
  - Default repeating 4-layer cadence (`mamba2_full_attn_every = 4`): three **Mamba-2 State-Space Duality (SSD)** mixer blocks followed by one **Global Gated RoPE Attention** block (25% global attention).
  - **Custom Hybrid Block Schedules (`--hybrid-pattern` / `mamba2_hybrid_pattern` / `RouterStrategy.hybrid_layer_kind`):** override which blocks get Mamba-2 (`M`) vs. Full Global Attention (`A`) using either a repeating motif dividing `n_layers` (e.g. `"AMMM"`, `"MMAM"`) or an explicit length-`n_layers` string (e.g. `"MMAM-MMMM-AMMA"` at `L=12`), or programmatically via `@classmethod def hybrid_layer_kind(cls, layer_id, n_layers) -> str` on a registered `RouterStrategy`. Permuting where the `n_layers // 4` (`25%`) global-attention blocks sit preserves exact parameter, FLOP, and KV-cache parity.
  - **Mamba-2 SSD (`moegpt/layers/attention/mamba2.py`):** `expand = 2`, `head_dim = 64`, `n_groups = 8`, `d_state = 128`, causal depthwise `conv1d = 4`, `chunk_size = 128`, gated group-RMSNorm, and subtraction-free segment summation (`exp_segment_sum`) to prevent floating-point decay cancellation.
  - **Global Gated RoPE Attention (`moegpt/layers/attention/rope.py`):** post-SDPA elementwise sigmoid output gate, rotary position embeddings, QK-RMSNorm, biasless projections (`attn_bias = False`), and learnable per-head Softmax-1 virtual attention-sink logits (`attn_sink = True`).
- **Residual Stream & Normalization:**
  - Pre-RMSNorm on every sublayer plus **Scalar Peri-LN** (`moegpt/layers/peri_ln.py`) normalizing each mixer and FFN/MoE branch output with learnable scalar gains initialized to `0.02` across all blocks (including dense layer 0).
  - Learnable embedding RMSNorm (`embed_norm = True`), tied input/output token embeddings (`vocab_size = 50,304`, GPT-2 tokenizer padded to a multiple of 64), and `dropout = 0.0`.
- **Sparse MoE Feed-Forward & Pluggable Routing:**
  - Layer `0` is a dense SwiGLU FFN (`hidden = int(4 * d_model / 3)`); layers `1 .. L-1` use **`E` routed SwiGLU experts (`top-4`) + `1` shared SwiGLU expert**, with both routed and shared expert hidden widths set to `d_model / 2`.
  - GPU runs dispatch tokens through CUTLASS `grouped_gemm` (`moe_expert_path = "gmm"`).
  - **Optional LatentMoE (`--latent-moe` / `latent_moe: true`):** runs routed experts in a `d_model / 2` latent space (`token -> latent_down -> RMSNorm(d_model / 2) -> dispatch/experts/combine -> latent_up`) while doubling `moe_expert_hidden` to `d_model` so routed-expert parameter count matches baseline; the router and shared experts still read the full-width `d_model` token.
  - **Default router (`sinkhorn_bal`, `moegpt/routing/sinkhorn.py`):** 4 entropic Sinkhorn iterations (`eps = 0.5`) at both training and evaluation, softmax combine weights over the selected raw logits, and zero auxiliary loss. *(Note: Sinkhorn normalizes over each local microbatch, so changing per-GPU microbatch size changes Sinkhorn's balancing domain even at fixed global batch.)*
  - **Extending routing / residual paths (`moegpt/routing/base.py`):** Register new routers via `@register_routing(name)` subclassing `RouterStrategy` (`select`, optional `update(tok_per_expert)` called once per optimizer step with global counts, optional `extra_loss()`, and optional nested `Residual` class).
- **Optimizer, SSM-$\mu$P Scaling, & WSD Schedule:**
  - **AdamW:** `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.1` on 2D weight matrices (`0.0` on embeddings, norms, biases, 1D gains, attention sinks, and Mamba-2 `{A_log, D, dt_bias, conv1d}`), global pre-step gradient clipping at `1.0` (computed across replicated + EP-sharded parameters).
  - **SSM-$\mu$P (`mup_base_width = 512`):** hidden 2D matrices use peak LR `lr * (512 / d_model)`; Mamba-2 `out_proj` (`fan_in = 2 * d_model`) additionally divides by `2` (`lr * (512 / d_model) / 2`, including at `d_model = 512`); output logits scale by `512 / d_model`; router weights use `--router-lr` (defaulting to unscaled `lr`).
  - **Objective vs. Reported Metric:** training objective includes final-logit z-loss (`1e-4`) plus any router `extra_loss()`, while logged `train_ce` and `val_ce` report **pure token-level cross-entropy** separately from `logit_z` and `aux`.
  - **Warmup–Stable–Decay (WSD):** linear warmup from `0` over `max(2% of steps, 20)` steps, constant peak LR across the first 80% of post-warmup steps, and linear cooldown to `0` over the final 20%. Because the schedule spans `--steps` / `--tpp`, a short horizon is a complete WSD cycle rather than a prefix of a longer run.
- **Invariant Global Batch:**
  - **`32 sequences × 4,096 tokens = 131,072 tokens per optimizer step`**, with `world_size × microbatch_sequences × grad_accum = 32` enforced on every run.

---

## Geometry Presets

`--arch` selects width and default depth (all presets use `head_dim = 64`, `top-4`, `1` shared expert, and `expert_hidden = d_model / 2`):

| `--arch` | `d_model` | Default Layers (`[M,M,M,A]`) | Heads | Expert Hidden | Role |
|---|---:|---:|---:|---:|---|
| `51m-128m` | 512 | 8 (`6M + 2A`) | 8 | 256 | Base-width (`d0 = 512`) calibration scale |
| `q12-96m` | 768 | 12 (`9M + 3A`) | 12 | 384 | Primary fast iteration / autoresearch rung |
| `q16-187m` | 1024 | 16 (`12M + 4A`) | 16 | 512 | Wider / deeper confirmation rung |
| `d768-L12` / `d768-L16` / `d768-L24` | 768 | 12 / 16 / 24 | 12 | 384 | Fixed-width depth scaling ladder (`25%` global attention) |

- Preset names are historical geometry identifiers rather than exact hybrid parameter counts.
- Override depth independently with `--depth <L>` (multiples of `4` preserve the `3:1` hybrid) and routed expert count with `--experts <E>` (`E >= 4`).
- Inspect exact analytic parameter counts, sparsity, and token budgets without allocating GPU memory via `--dry-run`:
  ```bash
  python train.py --arch q12-96m --experts 128 --tpp 5 --output unused --dry-run
  ```
  At startup, `train.py` asserts exact equality between the analytic parameter counter and instantiated model parameters (including across Expert-Parallel shards).

---

## Installation

Requires Python `>= 3.10` and a CUDA environment (tested with **PyTorch 2.8 + CUDA 12.8**, C++ compiler, `nvcc`, and `ninja`):

```bash
python -m pip install -r requirements.txt
python -m pip install datasets tiktoken   # needed once for prepare_data.py
```

Build the CUTLASS `grouped_gemm` extension for GPU MoE dispatch (production runs fail fast if `grouped_gemm` is absent rather than silently falling back to slow padded dispatch; CPU `--smoke` tests use the reference `padded` path):

```bash
git clone --recursive https://github.com/tgale96/grouped_gemm /tmp/grouped_gemm
cd /tmp/grouped_gemm
GROUPED_GEMM_CUTLASS=1 MAX_JOBS=8 python -m pip install --no-build-isolation .
cd -
```

---

## Usage

### 1. Run CPU Smoke & Numerical Tests

```bash
python -m pytest tests -q
```

Covers forward/backward across depths (`4, 8`) and expert counts (`8 .. 1024`) on tiny synthetic configs, `ScalarPeriLN` invariants, analytic parameter-count parity, $\mu$P per-group learning rates, extreme-decay `exp_segment_sum` numerics, WSD schedule math, and end-to-end CPU training/evaluation/checkpoint round trips.

### 2. Prepare Tokenized FineWeb-Edu Shards

```bash
python prepare_data.py --out data/fineweb \
  --train-tokens 3e9 --val-tokens 5e6
```

Streams public `HuggingFaceFW/fineweb-edu` (`sample-10BT`) into disjoint GPT-2-tokenized `uint16` `train.bin` and `val.bin` memmaps. `train.py` records the byte sizes and SHA-256 hashes of both files in `config.json`—keep `train.bin` and `val.bin` fixed across runs you compare.

### 3. Single-GPU Training

Run a 40-step GPU preflight first to verify compilation, memory fit, and step time on a new geometry:

```bash
python train.py --arch q12-96m --experts 32 --lr 0.0018 \
  --steps 40 --eval-interval 10 --grad-accum 8 --compile \
  --data data/fineweb --output outputs/preflight-q12-e32
```

Train to a tokens-per-active-parameter budget (`--tpp`, e.g. `5` TPP) or an explicit step count (`--steps`):

```bash
python train.py --arch q12-96m --experts 128 --lr 0.0018 \
  --tpp 5 --grad-accum 8 --compile \
  --data data/fineweb --output outputs/q12-e128-tpp5-s42
```

### 4. Multi-GPU DDP & Expert Parallelism (`--expert-parallel`)

Without `--expert-parallel`, `torchrun` runs standard DDP. With `--expert-parallel`, routed experts are sharded evenly across ranks (`E` must be divisible by `WORLD_SIZE`), expert gradients bypass DDP all-reduce, and global gradient clipping combines replicated and sharded norms:

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --arch d768-L24 --experts 512 --expert-parallel \
  --lr 0.0018 --steps 6000 --grad-accum 16 --compile \
  --activation-checkpointing --val-sequences-per-rank 64 \
  --data data/fineweb --output outputs/d768-L24-e512-ep2
```

> **Validation subset note:** `--val-sequences-per-rank` is per rank (and must be a multiple of the per-GPU microbatch `32 // (world_size * grad_accum)`). Use `128` on 1 GPU, `64` on 2 GPUs, or `32` on 4 GPUs to evaluate a constant `128` global held-out sequences (`524,288` tokens).

---

## Outputs & Autoresearch Loop Interface

Each run requires a fresh `--output` directory and writes:

- **`config.json`** — resolved `GPTConfig`, exact total/active parameter breakdown, peak per-group learning rates, batch/accumulation geometry, RNG seeds (`--seed`, `--data-seed`), `train.bin`/`val.bin` SHA-256 hashes, GPU model, and PyTorch version.
- **`metrics.jsonl`** — one JSON object per optimizer step (`step`, `tokens`, `train_ce`, `train_logit_z`, `train_aux`, `grad_norm`, `group_lrs_used`, `step_seconds`, `elapsed_seconds`), augmented at every `--eval-interval` and final step with held-out `val_ce`, `val_logit_z`, and `val_aux`.
- **`DONE.json`** — written only after final validation (and checkpoint save, if `--save-final` is set) succeeds: `{"steps": ..., "final_val_ce": ..., "elapsed_seconds": ...}`.
- **`final-rank{r}.pt`** *(when `--save-final` is passed)* — final model and optimizer state (per-rank expert shards when `--expert-parallel` is enabled).

Optional Weights & Biases logging can be enabled with `--wandb-project <PROJECT>` (honoring standard `WANDB_*` environment variables, including `WANDB_MODE=offline`).
