"""Performance tracking utilities.

Provides a lightweight `PerfTracker` to record and plot FLOPS (estimated),
memory usage and throughput (samples/sec) over training steps.

Two param counts drive it: total_params (all) and active_params (non-expert +
(topk/n_experts)·routed_expert_params). active_params drives both MFU and the
TPP token budget — keep it correct. Pass the hardware peak (B200 ≈ 2.25e15 per
GPU × world) so MFU is meaningful.
"""
from __future__ import annotations

import subprocess
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import torch


def _format_bytes(x: int) -> float:
    return float(x) / (1024 ** 2)  # MB


class PerfTracker:
    """Track and plot performance metrics.

    Usage:
      tracker = PerfTracker(model, device, world_size=world_size, peak_flops=None)
      tracker.record(step, global_batch_size, seq_len, step_time_seconds)
      tracker.plot(steps)
    """

    def __init__(self, model: torch.nn.Module, device: torch.device, *, world_size: int = 1, peak_flops: Optional[float] = None):
        self.device = device
        self.world_size = world_size
        # Peak FLOPS (global) may be provided by the caller. If omitted, fall
        # back to a per-device estimate from device properties × world_size.
        self.peak_flops = peak_flops
        if self.peak_flops is None:
            est_peak = None
            if torch.cuda.is_available():
                try:
                    props = torch.cuda.get_device_properties(device)
                    sm_count = getattr(props, "multi_processor_count", None)
                    clock_mhz = getattr(props, "clock_rate", None) or 1500
                    per_sm_flops_per_cycle = 64 * 2
                    if sm_count is not None:
                        est_peak = float(sm_count) * per_sm_flops_per_cycle * (float(clock_mhz) * 1e6)
                except Exception:
                    est_peak = None

            if est_peak is not None:
                self.peak_flops = est_peak * float(self.world_size)
            else:
                self.peak_flops = None

        # parameter counts: for MoE, only topk/n_experts fraction of expert
        # params are active per token, so we compute active params separately.
        self.total_params = sum(p.numel() for p in model.parameters())
        self.active_params = self._compute_active_params(model)

        # time-series
        self.steps: List[int] = []
        self.throughputs: List[float] = []  # samples/sec (global)
        self.estimated_flops: List[float] = []  # FLOPS achieved
        self.flop_utils: List[Optional[float]] = []  # fraction of peak if peak provided
        self.mem_mb: List[float] = []

    @staticmethod
    def _compute_active_params(model: torch.nn.Module) -> int:
        """Compute active parameters per forward pass, accounting for MoE sparsity.

        For MoE layers, only topk out of n_experts are active per token, so
        expert params are scaled by (topk / n_experts). Non-expert params
        (router, attention, embeddings, norms) are always active.
        """
        from ..moe.block import MoEBlock

        moe_expert_param_ids: set = set()
        moe_correction = 0  # params to subtract (inactive expert fraction)

        for m in model.modules():
            if isinstance(m, MoEBlock):
                # With grouped experts (MOEEVOLVE_GROUPED=1), m.experts is None and the
                # [E,H,D] weights live in m.grouped — enumerate those instead. Same param
                # total, so active_params (hence MFU and the TPP budget) is unchanged A/B.
                if getattr(m, "grouped", None) is not None:
                    _eparams = list(m.grouped.parameters())
                else:
                    _eparams = [p for expert in m.experts for p in expert.parameters()]
                expert_params = sum(p.numel() for p in _eparams)
                inactive_fraction = 1.0 - (m.topk / m.n_experts)
                moe_correction += int(expert_params * inactive_fraction)

                for p in _eparams:
                    moe_expert_param_ids.add(id(p))

        total = sum(p.numel() for p in model.parameters())
        return total - moe_correction

    def estimate_flops_per_step(self, seq_len: int, training: bool = True) -> float:
        """Estimate FLOPs per sample-step: ~2·params·seq_len fwd, ~6·params·seq_len train."""
        factor = 6.0 if training else 2.0
        return factor * float(self.active_params) * float(seq_len)

    def record(self, step: int, global_batch_size: int, seq_len: int, step_time: float, training: bool = True):
        """Record a measurement.

        Args:
          step: global step index
          global_batch_size: total samples processed across all GPUs in the step
          seq_len: sequence length per sample
          step_time: elapsed seconds for that step (wall-clock)
        """
        if step_time <= 0:
            return

        achieved_throughput = float(global_batch_size) / float(step_time)
        flops_per_step = self.estimate_flops_per_step(seq_len, training=training) * float(global_batch_size)
        achieved_flops = flops_per_step / float(step_time)

        mem_alloc = 0
        try:
            if torch.cuda.is_available():
                mem_alloc = torch.cuda.max_memory_allocated(self.device)
        except Exception:
            mem_alloc = 0

        self.steps.append(step)
        self.throughputs.append(achieved_throughput)
        self.estimated_flops.append(achieved_flops)
        self.flop_utils.append((achieved_flops / self.peak_flops) * 100.0 if self.peak_flops else None)
        self.mem_mb.append(_format_bytes(mem_alloc))

    def get_gpu_stats(self, gpu_id: int = 0) -> Dict[str, float]:
        """Query nvidia-smi for GPU utilization and memory usage."""
        stats = {"utilization_pct": 0.0, "memory_used_mb": 0.0, "memory_total_mb": 0.0}
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits", f"--id={gpu_id}"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                stats["utilization_pct"] = float(parts[0])
                stats["memory_used_mb"] = float(parts[1])
                stats["memory_total_mb"] = float(parts[2])
        except Exception:
            pass
        return stats

    def plot(self, out_path: str = "perf_metrics.png"):
        """Plot tracked metrics to `out_path` (throughput, MFU/TFLOPS, memory)."""
        if not self.steps:
            return

        try:
            plt.clf()
            rows = 3
            fig, axes = plt.subplots(rows, 1, figsize=(10, 12))

            axes[0].plot(self.steps, self.throughputs, 'b-', label='Samples/sec (global)')
            axes[0].set_xlabel('Training Step')
            axes[0].set_ylabel('Samples/sec')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            if any(u is not None for u in self.flop_utils):
                util_vals = [u if u is not None else 0.0 for u in self.flop_utils]
                axes[1].plot(self.steps, util_vals, 'r-', label='MFU (%)')
                axes[1].set_ylabel('MFU (%)')
                try:
                    ymax = max(100.0, max(util_vals) * 1.1)
                except Exception:
                    ymax = 100.0
                axes[1].set_ylim(0.0, ymax)
                axes[1].legend(loc='upper left')
            else:
                axes[1].plot(self.steps, [f / 1e12 for f in self.estimated_flops], 'm-', label='Achieved TFLOPS')
                axes[1].set_ylabel('TFLOPS')
                axes[1].legend(loc='upper left')

            axes[1].set_xlabel('Training Step')
            axes[1].grid(True, alpha=0.3)

            axes[2].plot(self.steps, self.mem_mb, 'g-', label='GPU mem (MB)')
            axes[2].set_xlabel('Training Step')
            axes[2].set_ylabel('Memory (MB)')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(out_path, dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Warning: could not save perf plot: {e}")
