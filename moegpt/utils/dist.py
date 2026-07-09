"""Distributed training helpers (DDP setup/teardown, rank predicates)."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def setup_distributed():
    """Initialize the NCCL process group; return (rank, world_size, local_rank)."""
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_distributed():
    """Destroy the process group."""
    dist.destroy_process_group()


def is_main_process():
    """True on rank 0 (or when distributed is not initialized)."""
    return not dist.is_initialized() or dist.get_rank() == 0


def format_parameter_count(total_params):
    """Format a parameter count with K/M/B scale."""
    if total_params >= 1e9:
        return f"{total_params:,} ({total_params/1e9:.2f}B)"
    elif total_params >= 1e6:
        return f"{total_params:,} ({total_params/1e6:.2f}M)"
    elif total_params >= 1e3:
        return f"{total_params:,} ({total_params/1e3:.2f}K)"
    else:
        return f"{total_params:,}"
