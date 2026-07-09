"""Distributed dataloader over a memmap .bin token stream."""

from __future__ import annotations

from torch.utils.data import DataLoader, DistributedSampler

from .dataset import MemmapTokenDataset


def create_distributed_dataloader(
    bin_path: str,
    context_window: int,
    global_batch_size: int,
    world_size: int,
    rank: int,
    num_workers: int = 0,
    grad_accum_steps: int = 1,
):
    """Create a DataLoader with DistributedSampler over a memmap .bin file.

    With grad_accum_steps>1 the loader serves MICRO-batches of size
    (global_batch_size//world_size)//grad_accum_steps. Accumulating
    grad_accum_steps of them reconstructs the full per-rank local batch, so the
    effective global batch (and thus the TPP token budget) is UNCHANGED — only
    peak activation memory drops ~grad_accum_steps-fold. grad_accum_steps=1 is
    identical to the original single-microbatch behavior.
    """
    dataset = MemmapTokenDataset(bin_path, context_window)

    local_batch_size = global_batch_size // world_size
    micro_batch_size = local_batch_size // grad_accum_steps

    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=42,
        drop_last=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=micro_batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    return dataloader, sampler
