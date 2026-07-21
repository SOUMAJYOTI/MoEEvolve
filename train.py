"""
Train a small GPT model on FineWeb-Edu with DDP support.

Profiling
---------
Pass ``--profile`` to capture forward/backward kernel-level timing.
Three modes (``--profile-tool``):

  torch  : Use ``torch.profiler`` + tensorboard handler. No extra system
           tools needed; emits a Chrome trace under ``--profile-output``.
  nsys   : Emit NVTX ranges and ``cudaProfilerStart/Stop`` markers so
           Nsight Systems captures only the requested steps. Run as:
             nsys profile -o prof -c cudaProfilerApi --capture-range-end stop \\
               ./venv/bin/python train.py --profile --profile-tool nsys
  ncu    : Same NVTX instrumentation, but you wrap with Nsight Compute:
             sudo ncu --target-processes all --nvtx \\
                 --nvtx-include "step/" -o prof \\
               ./venv/bin/python train.py --profile --profile-tool ncu
           ncu requires GPU performance counters; on AMIs where the
           nvidia kernel module sets RmProfilingAdminOnly=1, ncu will
           fail with ERR_NVGPUCTRPERM unless run as root.

The script exits after ``--profile-warmup + --profile-steps`` optimizer
steps when profiling is on, so the trace stays small. Use the wrapper
``profile_train.sh`` to drive any of the three tools.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from contextlib import nullcontext

# A10G instances lack PCIe P2P support between GPUs; NCCL hangs without this.
# On NVLink hosts (B200/H100/etc.) it's harmful — leave the user to opt in if needed.
if os.environ.get("PERFORMANT_GPT_DISABLE_NCCL_P2P", "0") == "1":
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")

# Disable quack's on-disk kernel cache when quack is enabled. Reason:
# Dao-AILab/quack#105 — cached .o files load through a stale torch dispatch
# thread-local context on the second run, which corrupts CUDA driver init
# and surfaces as cudaErrorInvalidDeviceFunction at kernel launch time. The
# first run JIT-compiles fresh and works; every subsequent run dies. The
# cheap, correct fix until upstream lands the threadpool patch is to (a)
# disable the cache and (b) point QUACK_CACHE_DIR at a fresh dir per
# process — even with caching off, quack still loads any stale .o files
# already present in the configured cache dir, which reproduces the bug.
# Tradeoff: ~10-30s extra startup per shape on first call.
if os.environ.get("PERFORMANT_GPT_USE_QUACK", "0") == "1":
    os.environ.setdefault("QUACK_CACHE_ENABLED", "0")
    if "QUACK_CACHE_DIR" not in os.environ:
        import tempfile
        os.environ["QUACK_CACHE_DIR"] = tempfile.mkdtemp(prefix="quack_cache_")

import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moegpt.data import GPT2Tokenizer, create_distributed_dataloader
from moegpt.models import (
    GPTConfig,
    GPTModel,
    HyperGPTModel,
    configure_optimizer_param_groups,
)
from moegpt.moe.block import MoEBlock
from moegpt.optim import build_muon_optimizer
from moegpt.utils import (
    PerfTracker,
    cleanup_distributed,
    format_parameter_count,
    is_main_process,
    setup_distributed,
)

# =============================================================================
# Hyperparameters
# =============================================================================
# Hparams live as module-level UPPERCASE constants in labeled blocks. This
# follows the convention from karpathy/autoresearch — an autonomous research
# agent edits this file to hill-climb on val loss, so the hparam surface
# needs to be (a) discoverable without parsing the training loop and (b)
# self-contained so a search loop can swap one value at a time.
#
# Edit the constants below to change a run. Do NOT add CLI flags for them
# — the agent reads/writes the file directly. The only CLI surface is
# --profile* (kept because nsys/ncu invocations need them).
#
# Three blocks an autoresearch agent is expected to sweep:
#   - MoE BLOCK    : routing, expert count, aux loss
#   - OPTIMIZER    : LRs, betas, weight decay, clip, schedule
#   - INIT BLOCK   : weight init scales (linear, embedding)
# Architecture and training hparams are also exposed for completeness
# (they're easy to break in subtle ways, but an agent that wants to try
# d_model=768 should not need to dig through main()).
# =============================================================================

# --- Architecture --------------------------------------------------------
# Granular routed + COARSE shared MoE, 1.34B total / 117M active (91.2% sparse).
# d768 x L12 (heads/layer = 1.0), tied embeddings. Geometry solved for >90%
# param-sparsity with topk=4 and active MLP expansion = 2.0. See Quip MoE-Evolve.
D_MODEL = 768
N_LAYERS = 12                    # divisible by 4; layer 0 dense + 11 MoE layers
N_HEADS = 12                     # heads/layer = 1.0 (attention is 5*d^2, head count is free)
DROPOUT = 0.1
NORM_LAYER_TYPE = "rmsnorm"     # "rmsnorm" | "layernorm"
ATTENTION_TYPE = "gated"        # "softmax" | "gated" | "gated_mla"
ROPE_POS_EMBDS = True
HC_BRANCHES = None               # hyper-connections off for clean MoE accounting
DYNAMIC_HYPER = False
USE_KV_REUSE = False
KV_REUSE_LAYER = 4               # only used if USE_KV_REUSE
D_MLA = 64                       # only used if ATTENTION_TYPE == "gated_mla"
USE_ACTIVATION_CHECKPOINTING = True

# --- MoE (granular ROUTED + COARSE shared, DeepSeek-style) ---------------
# 48 coarse experts split into granularity 4 => 192 routed granular experts,
# select top 4 per token. One always-on shared expert per MoE layer to carry
# common computation so the routed experts can specialize. As of 2026-07-21 the
# shared expert is the SAME width as a routed expert (SHARED_EXPERT_HIDDEN ==
# MOE_EXPERT_HIDDEN); it is no longer deliberately wider. MoE in every layer
# EXCEPT layer 0 (dense).
# The MoE geometry / load knobs are env-overridable (defaults = the settled 1B
# point) so an autoresearch genome (moegpt.evolve -> MOEEVOLVE_* env) or an HPO
# cell can sweep them without editing this file. Unset -> the constant default.
N_EXPERTS = 192                  # ROUTED granular experts (48 coarse x 4 granularity)
TOPK = int(os.environ.get("MOEEVOLVE_TOPK", "4"))                      # routes top-k of N_EXPERTS per token
N_SHARED_EXPERTS = int(os.environ.get("MOEEVOLVE_N_SHARED", "1"))      # always-on shared experts per MoE layer
MOE_EXPERT_HIDDEN = int(os.environ.get("MOEEVOLVE_EXPERT_HIDDEN", "256"))  # SwiGLU hidden per GRANULAR routed expert
SHARED_EXPERT_HIDDEN = int(os.environ.get("MOEEVOLVE_SHARED_HIDDEN", "256"))  # SwiGLU hidden for the shared
                                 # expert; default == MOE_EXPERT_HIDDEN (same width as routed). Env-overridable
                                 # so per-family autoresearch can climb it as an HP.
MOE_DENSE_LAYERS = 1             # first k layers stay dense (no routing)
MOE_CAPACITY_FACTOR = float(os.environ.get("MOEEVOLVE_CAP_FACTOR", "4.0"))  # GShard capacity factor: each expert
                                 # handles ceil(cf*topk*N/E) tokens/step (fixed shape; Muon-safe)
MOE_AUX_LOSS_COEFF = float(os.environ.get("MOEEVOLVE_AUX_COEFF", "0.01"))   # Switch-Transformer load-balancing weight
# Routing algorithm (moegpt.routing registry). "baseline" = Switch top-k+softmax.
# Selectable per-run via PERFGPT_ROUTING so a launch YAML can pick a router
# without editing this file. Others: sigmoid_auxfree | sinkhorn_bal |
# quantile_balance | dynamic_top_p. The loss-free bias controller (aux-free)
# updates once/optimizer-step at MOE_BIAS_UPDATE_RATE (0 disables).
ROUTING_TYPE = os.environ.get("PERFGPT_ROUTING", "baseline")
MOE_BIAS_UPDATE_RATE = float(os.environ.get("MOEEVOLVE_BIAS_UPDATE_RATE", "0.0"))
SINKHORN_ITERS = int(os.environ.get("MOEEVOLVE_SINKHORN_ITERS", "4"))
SINKHORN_EPS = float(os.environ.get("MOEEVOLVE_SINKHORN_EPS", "0.5"))

# --- Init ----------------------------------------------------------------
INIT_STD = 0.02                  # std for nn.Linear weights (GPT-2 default)
INIT_EMBED_STD = 0.02            # std for nn.Embedding weights
# Zero-router-init (18B TS-run trick): set MOEEVOLVE_ROUTER_INIT_STD=0 to init
# the MoE gate at std 0, so every expert sees an identical logit at step 0
# (maximally uniform routing before specialization; the aux-loss / aux-free bias
# breaks the symmetry from step 1). Unset -> None -> gate uses INIT_STD (default,
# unchanged behavior). Useful for muP and beyond.
_router_init_std_env = os.environ.get("MOEEVOLVE_ROUTER_INIT_STD")
ROUTER_INIT_STD = float(_router_init_std_env) if _router_init_std_env is not None else None
TIE_EMBEDDINGS = True            # share lm_head.weight with token_emb.weight (frees vocab*d from total & active)
# Note: residual projections (attention out_proj, SwiGLU w3) are
# auto-scaled by 1/sqrt(2*N_LAYERS) on top of INIT_STD inside the model.

# --- Optimizer -----------------------------------------------------------
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1               # applied only to 2D weights, not norms/biases/pos_emb
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.95
ADAM_EPS = 1e-8
GRAD_CLIP_NORM = 1.0             # 0.0 or None disables grad clipping
WARMUP_RATIO = 0.02              # fraction of total_steps for linear LR warmup
LR_SCHEDULE = "cosine"           # "cosine" only for now; placeholder for agent

# --- Optimizer choice (adamw | muon) -------------------------------------
# MUON: autoresearch-style MuonAdamW. Newton-Schulz (polar-express) orthogonalized
# momentum on 2D matrix weights; AdamW for embeddings / lm_head / norms / 1D.
# The HPO --lr drives the MUON MATRIX LR (the params Muon owns); the AdamW group
# gets a fixed MUON_ADAM_LR. Works under DDP (full unsharded params per rank).
OPTIMIZER = os.environ.get("PERFGPT_OPTIMIZER", "adamw")   # "adamw" | "muon"
# UPDATE-NORM capture: log the actually-applied ‖Δθ‖ (and ‖Δθ‖/‖θ‖) at each eval.
# The single most diagnostic stability signal, and the one grad-norm can't stand in
# for under Muon (Newton-Schulz decouples step magnitude from gradient magnitude).
# Only measured on eval-boundary steps (clone+diff around the fused step, no compile
# change), so cost is negligible. Requires the MuonAdamW optimizer. Default on.
TRACK_UPDATE_NORM = os.environ.get("MOEEVOLVE_UPDATE_NORM", "1") == "1"
MUON_ADAM_LR = 3e-4          # fixed AdamW LR for embeddings/head/norms when OPTIMIZER=muon
MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5
MUON_BETA2 = 0.95

# --- Training schedule ---------------------------------------------------
CONTEXT_WINDOW = 512
GLOBAL_BATCH_SIZE = 128           # split across DDP ranks
GRAD_ACCUM_STEPS = int(os.environ.get("PERFGPT_GRAD_ACCUM", "1"))  # micro-batches per optimizer step;
                                 # splits the per-rank batch to cut activation memory (TPP budget unchanged)
NUM_EPOCHS = 1   # MOEEVOLVE_TPP: single pass; training is capped by token budget, not epochs
EVAL_INTERVAL = 5                 # optimizer steps between eval/print
VAL_BATCHES_PER_GPU = 32
USE_AMP = True

# --- Token budget (tokens-per-parameter) ---------------------------------
# MOEEVOLVE_TPP: when TPP is set (or --tpp passed), total training tokens are
# fixed at active_params * TPP regardless of batch size, and the LR schedule
# anneals over exactly that many optimizer steps. EPOCH stays 1; the loop
# hard-stops at the budget. TPP=None falls back to epoch-based training.
TPP = None

# --- Reproducibility -----------------------------------------------------
SEED = 42

# =============================================================================
# End of hyperparameters
# =============================================================================

# Data (MemmapTokenDataset + create_distributed_dataloader) and the distributed
# helpers (setup/cleanup_distributed, is_main_process, format_parameter_count)
# now live in the moegpt package (moegpt.data / moegpt.utils) and are imported
# at the top of this file.


@torch.no_grad()
def evaluate_loss(model, dataloader, sampler, device, max_batches=100, epoch_seed=0):
    """Evaluate the model on a dataloader with limited batches.

    Works for both train and val loaders.  ``epoch_seed`` is forwarded
    to ``sampler.set_epoch`` so that different batches are sampled on
    each call (requires the sampler to have ``shuffle=True``).
    """
    model.eval()
    sampler.set_epoch(epoch_seed)
    total_loss = 0.0
    num_batches = 0
    
    for x, y in dataloader:
        if num_batches >= max_batches:
            break
            
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    
    # Average across all processes
    if dist.is_initialized():
        loss_tensor = torch.tensor(avg_loss, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
        avg_loss = loss_tensor.item()
    
    model.train()
    return avg_loss


def plot_losses(steps, train_losses, val_losses, grad_norms):
    """Plot and update the training and validation losses."""
    try:
        plt.clf()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
        
        # Loss plot
        ax1.plot(steps, train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(steps, val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Training Step')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gradient norm plot
        ax2.plot(steps, grad_norms, 'g-', label='Gradient Norm', linewidth=2)
        ax2.set_xlabel('Training Step')
        ax2.set_ylabel('Gradient Norm')
        ax2.set_title('Gradient Norm Over Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("training_loss.png", dpi=300, bbox_inches='tight')
        plt.close()  # Close figure to prevent memory issues
    except Exception as e:
        print(f"Warning: Could not save plot: {e}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--profile", action="store_true",
                   help="Capture forward/backward profile and exit early.")
    p.add_argument("--profile-tool", choices=["torch", "nsys", "ncu"], default="torch",
                   help="torch.profiler (Chrome trace) | nsys NVTX | ncu NVTX.")
    p.add_argument("--profile-warmup", type=int, default=2,
                   help="Optimizer steps to skip before recording (warmup).")
    p.add_argument("--profile-steps", type=int, default=3,
                   help="Optimizer steps to record after warmup.")
    p.add_argument("--profile-output", type=str, default="profile_trace",
                   help="Output prefix for torch profiler trace dir.")
    p.add_argument("--profile-batch", type=int, default=16,
                   help="Override global batch size for profiling. Default 16 fits "
                        "the full hc_branches=4 + MoE config on a single A10G (22GB).")
    # PERFGPT_SWEEP_ARGS: LR / batch-size overrides for hparam sweeps. When
    # given, they take precedence over the module-level LEARNING_RATE /
    # GLOBAL_BATCH_SIZE constants so a launcher can fan out many jobs against
    # one shared train.py without editing the file per-job.
    p.add_argument("--lr", type=float, default=None,
                   help="Override LEARNING_RATE for this run.")
    p.add_argument("--global-batch-size", type=int, default=None,
                   help="Override GLOBAL_BATCH_SIZE for this run.")
    p.add_argument("--tpp", type=float, default=None,
                   help="Tokens-per-parameter budget: total tokens = active_params*tpp.")
    # --max-steps: hard-stop after this many optimizer steps AND fold the LR
    # schedule (warmup + cosine) over exactly this many steps. Primary use is a
    # fast smoke run ("train 50 steps, confirm loss decreasing, kill") without
    # the env-hack PERFGPT_SMOKE path, which stops early but leaves the schedule
    # sized for the full budget. Takes precedence over --tpp when both are set.
    p.add_argument("--max-steps", type=int, default=None,
                   help="Cap optimizer steps and size the LR schedule to this. "
                        "Overrides --tpp. Use for smoke runs.")
    # --weight-decay: override the WEIGHT_DECAY constant (applied to 2D weights
    # only). Completes the lr/bs/wd sweep surface the HPO grid drives.
    p.add_argument("--weight-decay", type=float, default=None,
                   help="Override WEIGHT_DECAY (decoupled decay on 2D weights).")
    # parse_known_args: torchrun may inject its own args; ignore unknowns
    args, _ = p.parse_known_args()
    return args


class _NullProfiler:
    """No-op profiler so the training loop can stay branchless."""
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
    def step(self):
        pass
    def range_push(self, name: str):
        pass
    def range_pop(self):
        pass


class TrainProfiler:
    """Thin wrapper that drives torch.profiler / nsys / ncu off one set of
    hook points in the training loop.

    - ``begin_step(step)`` / ``end_step()``     wrap the full optimizer step.
    - ``range_push(name)`` / ``range_pop()``    emit NVTX ranges for sub-phases
      (``forward``, ``backward``, ``optimizer``). NVTX ranges are visible to
      both nsys and ncu (so the same code path serves both tools).
    - ``step()``                                advance torch.profiler's schedule.

    Tool-specific behavior:
      torch : owns a ``torch.profiler.profile`` instance and writes a trace.
      nsys  : we call ``torch.cuda.cudart().cudaProfilerStart/Stop()`` to scope
              capture exactly to ``[warmup, warmup + active)``. Run nsys with
              ``-c cudaProfilerApi --capture-range-end stop``.
      ncu   : NVTX-only; you scope with ``ncu --nvtx --nvtx-include 'step/'``.
              Programmatic start/stop is NOT used (ncu's range filter is more
              precise than the cudaProfiler hook).
    """

    def __init__(self, tool: str, warmup: int, active: int, output: str, enabled: bool):
        self.tool = tool
        self.warmup = warmup
        self.active = active
        self.output = output
        self.enabled = enabled
        self.total = warmup + active
        self._prof = None       # torch.profiler.profile, or None
        self._step_idx = 0
        self._capture_started = False  # for nsys

    @property
    def should_stop(self) -> bool:
        """True once we've recorded enough steps. Caller exits the loop."""
        return self.enabled and self._step_idx >= self.total

    def __enter__(self):
        if not self.enabled:
            return self
        if self.tool == "torch":
            schedule = torch.profiler.schedule(
                wait=0, warmup=self.warmup, active=self.active, repeat=1,
            )
            self._prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=schedule,
                on_trace_ready=torch.profiler.tensorboard_trace_handler(self.output),
                record_shapes=True,
                with_stack=False,
                with_flops=True,
            )
            self._prof.__enter__()
        return self

    def __exit__(self, *exc):
        if not self.enabled:
            return False
        if self.tool == "nsys" and self._capture_started:
            torch.cuda.cudart().cudaProfilerStop()
            self._capture_started = False
        if self._prof is not None:
            self._prof.__exit__(*exc)
            self._prof = None
        return False

    @property
    def _in_active(self) -> bool:
        """True once we've passed warmup. Gates NVTX emission so warmup
        kernels aren't profiled by ncu's NVTX-filtered runs.
        """
        return self.enabled and self._step_idx >= self.warmup

    def begin_step(self, global_step: int):
        if not self.enabled:
            return
        # nsys: start capture only once, exactly at the post-warmup boundary.
        if (self.tool == "nsys"
                and not self._capture_started
                and self._step_idx == self.warmup):
            torch.cuda.cudart().cudaProfilerStart()
            self._capture_started = True
        # Two nested NVTX ranges: outer "step" (filterable via ncu's
        # `--nvtx-include "step/"`), inner f"{N}" (so the per-step number
        # is still visible in the nsys timeline). Suppress entirely during
        # warmup so the ncu filter excludes warmup kernels.
        if self._in_active:
            torch.cuda.nvtx.range_push("step")
            torch.cuda.nvtx.range_push(str(global_step))

    def end_step(self):
        if not self.enabled:
            return
        if self._in_active:
            torch.cuda.nvtx.range_pop()  # inner step number
            torch.cuda.nvtx.range_pop()  # outer "step"
        if self._prof is not None:
            self._prof.step()
        self._step_idx += 1

    # NVTX sub-range helpers — visible to both nsys and ncu.
    # Gated to active window so ncu's `--nvtx-include` filters skip warmup.
    def range_push(self, name: str):
        if self._in_active:
            torch.cuda.nvtx.range_push(name)

    def range_pop(self):
        if self._in_active:
            torch.cuda.nvtx.range_pop()



# ===========================================================================
# The MuonAdamW optimizer (fused Newton-Schulz kernels + MuonAdamW class) and
# its param-grouping factory build_muon_optimizer now live in moegpt.optim and
# are imported at the top of this file. The dynamo cache-size config and the
# torch.compile of the fused steps happen at import of moegpt.optim.muon.
# ===========================================================================

def main() -> None:
    args = parse_args()

    # Check if we're running in distributed mode
    distributed = "LOCAL_RANK" in os.environ
    
    if distributed:
        rank, world_size, local_rank = setup_distributed()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Global seed for reproducibility
    torch.manual_seed(SEED)

    # Load memmap-backed tokenized data. The dataset lives as two flat uint16
    # .bin token streams (train.bin / val.bin) under PERFGPT_DATA_DIR. We do
    # NOT torch.load() them into RAM: np.memmap maps the files read-only so the
    # 40GB stream is shared across all DDP ranks via the OS page cache.
    data_dir = os.environ.get(
        "PERFGPT_DATA_DIR", "/path/to/data/fineweb_edu_20b"
    )
    train_path = os.path.join(data_dir, "train.bin")
    val_path = os.path.join(data_dir, "val.bin")

    for p in (train_path, val_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"Tokenized .bin not found at {p}. Set PERFGPT_DATA_DIR to a "
                f"directory containing train.bin and val.bin (uint16 token streams)."
            )

    if is_main_process():
        print(f"Loading memmap tokenized data from {data_dir}")

    tokenizer = GPT2Tokenizer()

    _train_tokens = os.path.getsize(train_path) // 2
    _val_tokens = os.path.getsize(val_path) // 2
    if is_main_process():
        print(f"Vocabulary size: {tokenizer.vocab_size}")
        print(f"Train tokens: {_train_tokens:,}")
        print(f"Val tokens: {_val_tokens:,}")

    # Snapshot module-level hparams into local names so the training loop
    # below can keep its existing variables. The module-level constants
    # remain the single source of truth — an autoresearch agent edits the
    # constants at the top of the file, not these locals.
    context_window = CONTEXT_WINDOW
    global_batch_size = GLOBAL_BATCH_SIZE
    num_epochs = NUM_EPOCHS
    eval_interval = EVAL_INTERVAL
    learning_rate = LEARNING_RATE
    val_batches_per_gpu = VAL_BATCHES_PER_GPU
    use_kv_reuse = USE_KV_REUSE
    use_amp = USE_AMP
    import os as _os_amp
    _amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
        _os_amp.environ.get("MOEEVOLVE_AMP_DTYPE", "bf16"), torch.bfloat16)
    if is_main_process():
        print(f"[amp] autocast dtype = {_amp_dtype} (bf16 default; fp16 overflows under muon w/o scaler)", flush=True)
    use_activation_checkpointing = USE_ACTIVATION_CHECKPOINTING
    grad_accum_steps = GRAD_ACCUM_STEPS

    # Sweep overrides from CLI (take precedence over the constants above).
    weight_decay = WEIGHT_DECAY
    if getattr(args, "lr", None) is not None:
        learning_rate = args.lr
    if getattr(args, "global_batch_size", None) is not None:
        global_batch_size = args.global_batch_size
    if getattr(args, "weight_decay", None) is not None:
        weight_decay = args.weight_decay
    tpp = args.tpp if getattr(args, "tpp", None) is not None else TPP

    if is_main_process():
        print(f"[sweep] resolved learning_rate={learning_rate} global_batch_size={global_batch_size} "
              f"weight_decay={weight_decay} tpp={tpp}", flush=True)

    # Profiling overrides — single-GPU profiling has to fit the full batch on
    # one device, so we shrink batch + disable accumulation. The trace shape
    # of forward/backward is unaffected; only kernel sizes change.
    if args.profile:
        global_batch_size = args.profile_batch
        grad_accum_steps = 1

    # Pad vocab to a multiple of 64 (50257 -> 50304). Two reasons:
    #   1) Tensor-core matmul throughput is sensitive to the inner dim;
    #      multiples of 64 hit the optimal MMA tile.
    #   2) quack.cross_entropy's bf16 vec-load requires vocab % 8 == 0;
    #      50257 trips the kernel's IR verifier.
    # Targets are in [0, 50256], so the extra logit rows are never trained
    # against — their gradient is exactly zero.
    _vocab_size = ((tokenizer.vocab_size + 63) // 64) * 64

    # Model config — every architectural choice flows from the module-level
    # constants above. Add a new GPTConfig field & a matching constant when
    # adding a new architectural hparam.
    config = GPTConfig(
        vocab_size=_vocab_size,
        context_window=context_window,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        dropout=DROPOUT,
        kv_reuse_layer=KV_REUSE_LAYER if use_kv_reuse else None,
        norm_layer_type=NORM_LAYER_TYPE,
        use_checkpoint=use_activation_checkpointing,
        d_mla=D_MLA,
        attention_type=ATTENTION_TYPE,
        rope_pos_embds=ROPE_POS_EMBDS,
        hc_branches=HC_BRANCHES,
        dynamic_hyper=DYNAMIC_HYPER,
        topk=TOPK,
        n_experts=N_EXPERTS,
        n_shared_experts=N_SHARED_EXPERTS,
        moe_expert_hidden=MOE_EXPERT_HIDDEN,
        shared_expert_hidden=SHARED_EXPERT_HIDDEN,
        moe_dense_layers=MOE_DENSE_LAYERS,
        moe_capacity_factor=MOE_CAPACITY_FACTOR,
        moe_aux_loss_coeff=MOE_AUX_LOSS_COEFF,
        routing_type=ROUTING_TYPE,
        moe_bias_update_rate=MOE_BIAS_UPDATE_RATE,
        sinkhorn_iters=SINKHORN_ITERS,
        sinkhorn_eps=SINKHORN_EPS,
        init_std=INIT_STD,
        init_embed_std=INIT_EMBED_STD,
        router_init_std=ROUTER_INIT_STD,
        tie_embeddings=TIE_EMBEDDINGS,
    )
    # Grad-accum divisibility guard: per-rank batch must split evenly into
    # micro-batches, else the effective global batch (and TPP budget) drifts.
    _lbs = global_batch_size // world_size
    if _lbs % grad_accum_steps != 0:
        raise ValueError(
            f"grad_accum_steps={grad_accum_steps} must divide per-rank batch "
            f"(global_batch_size//world_size = {global_batch_size}//{world_size} = {_lbs}). "
            f"Pick a divisor of {_lbs}."
        )
    if is_main_process() and grad_accum_steps > 1:
        print(f"[grad-accum] {grad_accum_steps} micro-batches/step; micro_batch_per_gpu="
              f"{_lbs // grad_accum_steps} (local_batch={_lbs}); global batch & TPP budget unchanged", flush=True)
    # Create distributed dataloaders over the memmap .bin files
    train_loader, train_sampler = create_distributed_dataloader(
        train_path, context_window, global_batch_size, world_size, rank,
        grad_accum_steps=grad_accum_steps
    )
    val_loader, val_sampler = create_distributed_dataloader(
        val_path, context_window, global_batch_size, world_size, rank,
        grad_accum_steps=grad_accum_steps
    )

    if is_main_process():
        print(f"Train dataset size: {len(train_loader.dataset):,}")
        print(f"Val dataset size: {len(val_loader.dataset):,}")
    
    local_batch_size = global_batch_size // world_size
    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch

    if is_main_process():
        print(f"World size: {world_size}")
        print(f"Global batch size: {global_batch_size}")
        print(f"Local batch size per GPU: {local_batch_size}")
        print(f"Val batches per GPU: {val_batches_per_gpu}")
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Total steps: {total_steps}")

    if config.hc_branches is not None:
        model = HyperGPTModel(config)
    else:
        model = GPTModel(config)
    model.to(device)

    if distributed:
        dist.barrier()  # ensure all ranks finish model.to(device) before DDP allgather
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=(use_kv_reuse or config.n_experts > 1))

    # Initialize performance tracker on the underlying model (unwrap DDP)
    base_model = model.module if distributed else model
    # Per-device peak FLOPS for MFU calc. Default to A10G FP32 peak; override
    # via PERFORMANT_GPT_PEAK_FLOPS env var (e.g. 2.25e15 for B200 dense bf16,
    # ~990e12 for H100 dense bf16). Multiplied by world_size for global peak.
    _peak_per_device = float(os.environ.get("PERFORMANT_GPT_PEAK_FLOPS", "31.2e12"))
    perf_tracker = PerfTracker(base_model, device, world_size=world_size, peak_flops=_peak_per_device * world_size)
    
    total_params = sum(p.numel() for p in model.parameters())
    active_params = perf_tracker.active_params

    # METRICS_JSONL: structured, append-only metrics log for later plotting.
    # One JSON object per line. Append mode (not truncate) so a job restart
    # (maxRestarts) keeps prior rows instead of overwriting them. Rank-0 only.
    # File: metrics/<JOB_NAME or run_name>.jsonl next to the text logs.
    _metrics_fh = None
    if is_main_process():
        import json as _json
        _mdir = os.environ.get("PERFGPT_METRICS_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics")
        os.makedirs(_mdir, exist_ok=True)
        _run_id = os.environ.get("JOB_NAME") or f"run-{int(time.time())}"
        _metrics_path = os.path.join(_mdir, f"{_run_id}.jsonl")
        _metrics_fh = open(_metrics_path, "a", buffering=1)  # line-buffered
        def _log_metrics(rec):
            rec = {"t": time.time(), **rec}
            _metrics_fh.write(_json.dumps(rec) + "\n")
            _metrics_fh.flush()
        # header row: full run config so each file is self-describing
        _log_metrics({"event": "config", "job_name": _run_id,
                      "lr": learning_rate, "global_batch_size": global_batch_size,
                      "grad_accum_steps": grad_accum_steps, "context_window": context_window,
                      "tpp": tpp, "active_params": int(active_params), "total_params": int(total_params),
                      "world_size": world_size, "d_model": config.d_model, "n_layers": config.n_layers,
                      "n_experts": config.n_experts, "topk": config.topk,
                      "n_shared_experts": getattr(config, "n_shared_experts", 0),
                      "data_dir": data_dir})
    else:
        def _log_metrics(rec):
            pass

    # MOEEVOLVE_TPP: fix the total token budget at active_params * tpp. One
    # optimizer step consumes global_batch_size*context_window tokens (grad
    # accum is 1), so max_steps = budget // tokens_per_step. We override
    # total_steps so warmup + cosine anneal over exactly the budget, and the
    # training loop hard-stops at max_steps. With tpp<=70 and a 20B corpus the
    # budget (<=7B) is always < one epoch, so a single pass suffices.
    max_steps = None
    if tpp is not None:
        _tokens_per_step = global_batch_size * context_window
        budget_tokens = int(active_params * tpp)
        max_steps = max(1, budget_tokens // _tokens_per_step)
        total_steps = max_steps
        if is_main_process():
            print(f"[tpp] active_params={active_params:,} tpp={tpp} budget_tokens={budget_tokens:,} "
                  f"tokens_per_step={_tokens_per_step:,} max_steps={max_steps:,}", flush=True)
    # --max-steps overrides the TPP budget: cap steps AND size the LR schedule to
    # match, so warmup + cosine complete over the smoke window rather than a
    # full-budget horizon. This makes a 50-step run a faithful (if short) slice
    # of a real run's early dynamics — the right signal for a smoke check.
    if getattr(args, "max_steps", None) is not None:
        max_steps = max(1, int(args.max_steps))
        total_steps = max_steps
        if is_main_process():
            print(f"[max-steps] hard cap at {max_steps} steps; LR schedule sized to match "
                  f"(overrides tpp).", flush=True)
    if is_main_process():
        print(f"Total parameters:  {format_parameter_count(total_params)}")
        print(f"Active parameters: {format_parameter_count(active_params)}")
        print(f"Device: {device}")
        print(f"KV reuse: {'Enabled (layer 4)' if use_kv_reuse else 'Disabled'}")
        run_hash = format(int(time.time()) % 0xFFFFF, '05x')
        pos_tag = "rope" if config.rope_pos_embds else "abspos"
        run_name = (
            f"{config.attention_type}"
            f"-{pos_tag}"
            f"-d{config.d_model}"
            f"-l{config.n_layers}"
            f"-h{config.n_heads}"
            f"-{config.norm_layer_type}"
            f"hc-{config.hc_branches}"
            f"-bs{global_batch_size}"
            f"-acc{grad_accum_steps}"
            f"-lr{learning_rate}"
            f"-{run_hash}"
        )
        # Emit the descriptive run name so the log is self-identifying (the
        # metrics jsonl is keyed by JOB_NAME; this is the human-readable config tag).
        print(f"Run: {run_name}", flush=True)

    # Split params: weight decay on 2-D weights, 0 on biases / norm gammas / pos_emb.
    # Matches nanoGPT's configure_optimizers — applying decay to 1-D params drags
    # RMSNorm/LayerNorm gammas toward 0 and warps the normalization.
    if OPTIMIZER == "muon":
        # --lr drives the Muon matrix LR; AdamW group uses fixed MUON_ADAM_LR.
        # Pass the autoresearch-tunable Muon/Adam constants explicitly so editing
        # them in this file's hparam block still takes effect (the factory in
        # moegpt.optim only supplies defaults).
        optimizer = build_muon_optimizer(
            model, muon_matrix_lr=learning_rate, adam_lr=MUON_ADAM_LR,
            weight_decay=weight_decay, adam_betas=(ADAM_BETA1, ADAM_BETA2),
            muon_momentum=MUON_MOMENTUM, muon_ns_steps=MUON_NS_STEPS, muon_beta2=MUON_BETA2,
        )
    else:
        optim_groups = configure_optimizer_param_groups(model, weight_decay)
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(ADAM_BETA1, ADAM_BETA2), eps=ADAM_EPS,
        )
    if is_main_process():
        print(f"[opt] optimizer={OPTIMIZER}", flush=True)

    # AMP scaler
    _use_scaler = (use_amp and torch.cuda.is_available() and OPTIMIZER == 'adamw')
    scaler = torch.cuda.amp.GradScaler(enabled=_use_scaler)

    warmup_steps = int(WARMUP_RATIO * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        if LR_SCHEDULE == "cosine":
            return 0.5 * (1 + math.cos(math.pi * progress))
        # Fallback: constant after warmup. Add new LR_SCHEDULE branches here
        # rather than reaching into the loop.
        return 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_losses = []
    val_losses = []
    grad_norms = []
    eval_steps = []
    
    if is_main_process():
        # Only setup matplotlib on main process
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        print("\nStarting training...")
        print("=" * 70)

    # Profiler — only rank 0 records; other ranks see no-op so ranks stay in lock-step.
    # When profiling is on we exit after warmup+active optimizer steps regardless
    # of num_epochs, so the trace stays small.
    prof_enabled = args.profile and is_main_process()
    profiler = TrainProfiler(
        tool=args.profile_tool,
        warmup=args.profile_warmup,
        active=args.profile_steps,
        output=args.profile_output,
        enabled=prof_enabled,
    )
    if args.profile and is_main_process():
        print(
            f"\nProfiling ON | tool={args.profile_tool} | warmup={args.profile_warmup} | "
            f"active={args.profile_steps} | output={args.profile_output}"
        )

    model.train()
    global_step = 0
    tokens_per_step = global_batch_size * context_window
    tokens_consumed = 0
    ema_loss = None                # EMA of training loss
    # We update EMA only at eval points (every eval_interval steps),
    # so span = how many eval points fit in 100 steps = 100/eval_interval.
    ema_span = max(100 // eval_interval, 1)  # 100/20 = 5 eval points
    ema_alpha = 2.0 / (ema_span + 1)         # α ≈ 0.333
    t0 = time.time()

    profiler.__enter__()
    profile_done = False

    for epoch in range(num_epochs):
        if profile_done:
            break
        # IMPORTANT: Set epoch on sampler so shuffling differs each epoch
        train_sampler.set_epoch(epoch)
        
        if is_main_process():
            print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
        
        # Accumulation-aware training loop: accumulate `grad_accum_steps`
        accum_counter = 0
        accum_batch_time = 0.0

        for _batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device)
            y = y.to(device)

            batch_start = time.time()

            # Mark a profiler "step" boundary at the start of each accumulation cycle.
            # We wrap the entire micro-batch group so forward/backward of all
            # accumulation steps land inside one profiler step.
            if accum_counter == 0:
                profiler.begin_step(global_step)

            # Zero gradients at the start of every accumulation cycle
            if accum_counter == 0:
                optimizer.zero_grad()

            # Forward pass (with AMP autocast when enabled)
            # Skip DDP gradient sync on non-final accumulation steps for efficiency
            sync_context = model.no_sync() if (distributed and (accum_counter + 1) < grad_accum_steps) else nullcontext()
            profiler.range_push("forward")
            with sync_context, torch.amp.autocast(device_type='cuda', dtype=_amp_dtype, enabled=(use_amp and torch.cuda.is_available())):
                logits, loss = model(x, y)
            profiler.range_pop()

            # Normalize loss to account for gradient accumulation
            if grad_accum_steps > 1:
                loss = loss / float(grad_accum_steps)

            # Backward pass (scale when using AMP)
            profiler.range_push("backward")
            if _use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            profiler.range_pop()

            batch_time = time.time() - batch_start
            accum_batch_time += batch_time
            accum_counter += 1

            # Only step optimizer once we've accumulated enough micro-batches
            if accum_counter >= grad_accum_steps:
                profiler.range_push("optimizer")
                # Unscale before gradient clipping when using AMP
                if _use_scaler:
                    scaler.unscale_(optimizer)

                if GRAD_CLIP_NORM and GRAD_CLIP_NORM > 0:
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                else:
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))

                # Arm update-norm capture ONLY on the step that lands on an eval
                # boundary (global_step is incremented just below, so the completing
                # step is global_step+1). Measures ‖Δθ‖ via a clone+diff inside the
                # optimizer; no-op unless the optimizer supports it (MuonAdamW). Never
                # under --profile: the clone + host syncs would pollute the trace (and
                # profile mode skips eval anyway, so the captured value is never logged).
                _capture_update = (TRACK_UPDATE_NORM and not args.profile
                                   and hasattr(optimizer, "enable_update_capture")
                                   and (global_step + 1) % eval_interval == 0)
                if _capture_update:
                    optimizer.enable_update_capture()

                if _use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                # Loss-free routing controllers (e.g. sigmoid_auxfree bias) update
                # once per OPTIMIZER step from the last forward's per-expert counts.
                # No-op for strategies without a controller (base update()).
                for _moe in base_model.modules():
                    if isinstance(_moe, MoEBlock):
                        _moe.update_bias()

                scheduler.step()
                profiler.range_pop()

                # update bookkeeping only on optimizer step (i.e. effective step)
                global_step += 1
                tokens_consumed += tokens_per_step
                if max_steps is not None and global_step >= max_steps:
                    if is_main_process():
                        print(f"[tpp] reached token budget at step {global_step} (max_steps={max_steps}). Stopping.", flush=True)
                    profile_done = True
                    break

                # Smoke-test hook (default off): when PERFGPT_SMOKE is set, print
                # the per-step loss and stop after PERFGPT_SMOKE_STEPS optimizer
                # steps. Used only to validate the memmap data path; no effect on
                # a normal run because the env var is unset in production.
                if os.environ.get("PERFGPT_SMOKE"):
                    _smoke_loss = loss.item() * (float(grad_accum_steps) if grad_accum_steps > 1 else 1.0)
                    if is_main_process():
                        print(f"[smoke] step {global_step} loss={_smoke_loss:.4f}", flush=True)
                    if global_step >= int(os.environ.get("PERFGPT_SMOKE_STEPS", "5")):
                        if is_main_process():
                            print("[smoke] reached PERFGPT_SMOKE_STEPS, stopping early.", flush=True)
                        profile_done = True
                        break

                # record the effective batch_time (sum of micro-batches)
                batch_time = accum_batch_time

                # reset accumulation counters
                accum_counter = 0
                accum_batch_time = 0.0

                profiler.end_step()
                if profiler.should_stop:
                    profile_done = True
                    if is_main_process():
                        print(
                            f"\nProfiling complete after {global_step} optimizer step(s). "
                            f"Stopping early (profile mode)."
                        )
                    break

            # In profile mode we skip eval entirely — eval batches would pollute
            # the trace and we exit before running enough steps to need it.
            if args.profile:
                continue

            # continue to eval/printing only when we've completed a real optimizer step
            if global_step % eval_interval == 0 and accum_counter == 0:
                elapsed = time.time() - t0
                
                # Evaluate train and val loss the same way: post-update,
                # model.eval(), over max_batches from each loader.
                # This ensures both numbers are directly comparable.
                train_loss = evaluate_loss(
                    model, train_loader, train_sampler, device,
                    max_batches=val_batches_per_gpu,
                    epoch_seed=global_step,
                )
                val_loss = evaluate_loss(
                    model, val_loader, val_sampler, device,
                    max_batches=val_batches_per_gpu,
                    epoch_seed=global_step,
                )
                
                if is_main_process():
                    # Update EMA with the properly-measured train loss
                    ema_loss = train_loss if ema_loss is None else ema_alpha * train_loss + (1 - ema_alpha) * ema_loss

                    eval_steps.append(global_step)
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    grad_norms.append(total_norm.item() if torch.is_tensor(total_norm) else total_norm)

                    # Record performance metrics FIRST
                    try:
                        perf_tracker.record(global_step, local_batch_size * world_size, context_window, batch_time, training=True)
                    except Exception as e:
                        print(f"Warning: perf tracking failed: {e}")

                    # Get MFU for the current step (last entry in perf_tracker.flop_utils)
                    mfu = perf_tracker.flop_utils[-1] if perf_tracker.flop_utils and perf_tracker.flop_utils[-1] is not None else 0.0
                    step_in_epoch = global_step - epoch * steps_per_epoch
                    print(
                        f"Step {global_step:4d}/{total_steps} | "
                        f"Epoch {epoch + 1} step {step_in_epoch}/{steps_per_epoch} | "
                        f"Tokens: {tokens_consumed:,} | "
                        f"Train loss: {train_loss:.4f} | EMA₁₀₀: {ema_loss:.4f} | "
                        f"Val loss: {val_loss:.4f} | "
                        f"Grad norm: {total_norm:.4f} | "
                        f"MFU: {mfu:.2f}% | "
                        f"Time: {elapsed:.2f}s"
                    )
                    # Starved-experts metric: per MoE layer, # experts that got
                    # <5% of uniform load on the most recent forward. Recorded
                    # per layer + total for later starved-vs-steps plots.
                    _moe_blocks = [m for m in base_model.modules() if isinstance(m, MoEBlock)]
                    _starved_per_layer = [int(m.starved_count) for m in _moe_blocks]
                    _starved_total = int(sum(_starved_per_layer))
                    _eval_rec = {"event": "eval", "step": int(global_step),
                                 "tokens": int(tokens_consumed),
                                 "train_loss": float(train_loss), "val_loss": float(val_loss),
                                 "ema_loss": float(ema_loss),
                                 "grad_norm": float(total_norm.item() if torch.is_tensor(total_norm) else total_norm),
                                 "mfu_pct": float(mfu), "lr_now": float(scheduler.get_last_lr()[0]),
                                 "max_steps": int(max_steps) if max_steps is not None else None,
                                 "starved_experts_total": _starved_total,
                                 "starved_experts_per_layer": _starved_per_layer,
                                 "n_moe_layers": len(_moe_blocks)}
                    # Update norm ‖Δθ‖ from the just-completed (armed) optimizer step.
                    # update_ratio = ‖Δθ‖_RMS/‖θ‖_RMS is the width/LR-invariant form to
                    # track (muP holds it ~constant); grad-norm cannot proxy it under Muon.
                    _u_rms = getattr(optimizer, "last_update_rms", None)
                    _u_ratio = getattr(optimizer, "last_update_ratio", None)
                    if _u_rms is not None:
                        _eval_rec["update_rms"] = float(_u_rms)
                    if _u_ratio is not None:
                        _eval_rec["update_ratio"] = float(_u_ratio)
                    _log_metrics(_eval_rec)
                    plot_losses(eval_steps, train_losses, val_losses, grad_norms)
                    perf_tracker.plot()
                
                t0 = time.time()

    # Close the profiler context so torch.profiler flushes the trace.
    profiler.__exit__(None, None, None)

    # Skip generation in profile mode — same reason as eval.
    if args.profile:
        if is_main_process() and args.profile_tool == "torch":
            print(f"torch.profiler trace written under {args.profile_output}/")
        if distributed:
            cleanup_distributed()
        return

    # Generation only on main process
    if is_main_process():
        gen_model = model.module if distributed else model
        gen_model.eval()
        
        seed = "The most important thing about education is "
        input_ids = torch.tensor([tokenizer.encode(seed)], dtype=torch.long).to(device)
        output_ids = gen_model.generate(input_ids, max_new_tokens=200)
        generated = tokenizer.decode(output_ids[0].tolist())
        print("\nGenerated sample:\n")
        print(generated)
    
    if distributed:
        cleanup_distributed()


if __name__ == "__main__":
    main()
