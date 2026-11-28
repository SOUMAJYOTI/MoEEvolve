# MoEEvolve: standalone Mamba-2 MoE training

One invocation trains one model. This checkout contains model code, AdamW, data preparation, a training entry point, and smoke tests. It has no search controller, agent instructions, research reports, or experiment-selection policy.

## Fixed training recipe

- Mamba-2 / global gated RoPE attention in a repeating `[M, M, M, A]` pattern.
- Scalar Peri-LN gains initialized to 0.02 on both residual branches, including dense layer 0. This is attached explicitly to Sinkhorn routing in this export; the plain Sinkhorn strategy in the source repository did not supply this residual class.
- Biasless attention, virtual attention sinks, query/key RMS normalization, embedding normalization, tied embeddings; dropout 0.
- Mamba expansion 2, head dimension 64, 8 groups, state size 128, convolution 4, chunk 128. Subtraction-free segment sums.
- Layer 0 dense; remaining layers have E routed SwiGLU experts, top-4, plus one shared expert. Routed/shared expert hidden size is width/2.
- Sinkhorn selection: 4 iterations, epsilon 0.5, at both training and evaluation. Combine weights are softmax over the original selected logits. No routing auxiliary loss.
- AdamW: betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay 0.1 on eligible matrices, global gradient clipping 1.0. Final-logit z-loss weight `1e-4`; logged CE excludes it.
- muP base width 512; hidden matrices use `base_lr * 512 / width`. Mamba output projections additionally divide by 2, **including at width 512**. Router LR defaults to the supplied base LR; `--router-lr` can vary it explicitly. Biases, gains and embeddings retain the source optimizer grouping.
- Global batch **32 sequences × 4096 tokens = 131,072 tokens per optimizer step**. `world_size × microbatch × grad_accum = 32`.
- Warmup–stable–decay schedule: `max(2% of steps, 20)` warmup steps, clipped for tiny tests; linear cooldown over the last 20% of the post-warmup interval. The scheduler starts at zero LR, as in the source trainer.

`--arch` selects width/depth together:

| Architecture | Width | Layers | Heads |
|---|---:|---:|---:|
| `51m-128m` | 512 | 8 | 8 |
| `q12-96m` | 768 | 12 | 12 |
| `q16-187m` | 1024 | 16 | 16 |
| `d768-L12` / `d768-L16` / `d768-L24` | 768 | 12 / 16 / 24 | 12 |

Names are geometry identifiers, not exact parameter counts for this hybrid. `--depth` overrides depth alone; use multiples of four to retain 25% global attention. `--experts` overrides E. `--dry-run` prints exact analytic counts and the token budget without allocating a model; training verifies the count against allocated parameters.

Only **Sinkhorn** is packaged in this first handoff. `--seed` changes model initialization; `--data-seed` separately controls training data order. No evolved routing candidates are included.

## Install

Use a CUDA development environment with PyTorch **2.8.0 + CUDA 12.8**, a C++ compiler, `nvcc` and Ninja for GPU runs. Install PyTorch for the machine separately; the requirements file does not replace a preinstalled CUDA stack.

```bash
python -m pip install -r requirements.txt
```

Production uses the grouped-GEMM expert path. Build its CUDA extension in the same environment (the build requires the CUDA toolkit):

```bash
git clone --recursive https://github.com/tgale96/grouped_gemm /tmp/grouped_gemm
cd /tmp/grouped_gemm
GROUPED_GEMM_CUTLASS=1 MAX_JOBS=8 python -m pip install --no-build-isolation .
cd -
```

Record that dependency's Git commit and your CUDA/PyTorch versions for the campaign. Production training fails if the grouped-GEMM extension is missing, rather than silently changing expert dispatch. CPU tests use the padded reference path. The trainer fixes Mamba to the PyTorch SSD implementation; `--compile` enables its compilation and per-block compilation. The optional fused `mamba_ssm` path is not enabled.

## Prepare data once

```bash
python prepare_data.py --out data/fineweb \
  --train-tokens 3e9 --val-tokens 5e6
```

This streams public FineWeb-Edu (`sample-10BT`) and creates GPT-2-tokenized `uint16` `train.bin` and `val.bin` files from disjoint portions of the stream. The vocabulary is padded to 50,304. Preparation overwrites the selected output files: use a new directory. Keep the **same files and lengths** across compared runs. Training records both SHA256 hashes. Dataset length affects the sampler permutation; increasing it midway changes the experiment. The trainer cycles the training stream if the requested horizon exceeds it; the chosen horizon and dataset size are recorded.

## Run an LR trial

```bash
python train.py --arch q12-96m --experts 32 --lr 0.0018 \
  --tpp 5 --grad-accum 8 --compile \
  --data data/fineweb --output outputs/q12-E32-lr0018-s42
```

Set `--steps N` instead of `--tpp` to use an exact horizon. The horizon defines the entire learning-rate schedule: a completed short run is not equivalent to a prefix of a longer scheduled run. At a fixed geometry, hold horizon, data, initialization seeds, microbatch, optimizer settings and hardware fixed while comparing LRs. Use repeated initialization seeds to check close results. Do not compare losses from different widths/depths or training budgets as if they were LR trials of the same model.

```bash
python train.py --arch d768-L24 --depth 24 --experts 128 --lr 0.0009 \
  --steps 6000 --grad-accum 16 --compile \
  --data data/fineweb --output outputs/d768-L24-E128-lr0009-s42
```

**Sinkhorn sees each local microbatch, not the whole accumulated optimizer batch.** Changing accumulation or GPU count can change its assignments even at the same global batch. Fix microbatch and GPU configuration within every LR comparison. Record these settings when moving to a larger E or depth. The trainer prints and saves them.

## Multiple GPUs

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --arch d768-L24 --experts 512 --expert-parallel \
  --lr 0.0018 --steps 6000 --grad-accum 16 --compile \
  --val-sequences-per-rank 64 \
  --data data/fineweb --output outputs/d768-L24-E512-ep2
```

Without `--expert-parallel`, DDP replicates the full model. With it, routed experts are sharded, E must divide by world size, expert gradients are excluded from DDP reduction, and clipping uses the global replicated-plus-sharded gradient norm. Every rank participates in evaluation. These commands describe valid batch geometry; they are not GPU memory-fit guarantees.

Validation uses a fixed sampler order, independent of training step and model seed. Its size is specified **per rank**: use 128 on one rank, 64 on two, or 32 on four to keep 128 global sequences. Also keep evaluation microbatch fixed because Sinkhorn is batch-dependent. `val_ce` is token-average held-out cross-entropy; auxiliary and z-loss values are separate. No statistical error bar is inferred from a single training seed.

## Outputs and tracking

A new output directory is required for each invocation:

- `config.json`: resolved model, parameter counts, optimizer peak group rates, seeds, data hashes, batch geometry and runtime version.
- `metrics.jsonl`: every optimizer step, training CE, separate auxiliary/z-loss, pre-clip gradient norm, actual group LRs used, step time; held-out CE at each evaluation and the final step.
- `DONE.json`: written only after successful final evaluation (and checkpoint writes if requested).
- `--save-final`: final model/optimizer checkpoint per rank. With expert parallelism these are **shards**, and all rank files are needed. This trainer does not implement checkpoint resumption.

Optional W&B: add `--wandb-project YOUR_PROJECT`; use your own account credentials and `WANDB_MODE=offline` if desired. No source-project credentials or W&B run history are included.

## Smoke tests before a campaign

```bash
python -m pytest tests -q
```

Tests cover forward/backward with depths 4/8 and expert counts through 1024 on tiny models, scalar residuals, parameter-count parity, base/wider-width optimizer rates, extreme segment-sum numerics, and two complete eight-step training/evaluation/checkpoint round trips. These use synthetic data and cannot establish language-model quality or CUDA performance.

Before launching a long GPU trial, run its actual geometry for 40 steps with a fresh output directory and inspect exit status, finite loss/gradient, validation, parameter groups and time/memory. Example:

```bash
python train.py --arch q12-96m --experts 32 --lr 0.0018 \
  --steps 40 --eval-interval 10 --grad-accum 8 --compile \
  --data data/fineweb --output outputs/gpu-preflight
```

The standalone entry point adapts training, evaluation and logging around the source model and optimizer. It is not a byte-for-byte copy of the larger source trainer. `SOURCE_MANIFEST.json` records the runtime extraction; source comments/docstrings describing research history were removed, and no source Git ancestry was imported.
