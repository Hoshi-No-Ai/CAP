"""Utilities for multi-GPU distributed training.

Provides packed gradient all-reduce (single NCCL call) and KL-based
adaptive learning rate synchronization across GPUs.
"""

import torch
import torch.distributed as dist


def reduce_packed_gradients(params):
    """Pack all gradients into one flat tensor, all-reduce once, then write back.

    This is significantly faster than per-parameter all_reduce because it issues
    a single NCCL collective instead of hundreds of small ones.

    Args:
        params: iterable of parameters (must be a list, not a generator).
    """
    if not dist.is_initialized():
        return

    world_size = dist.get_world_size()

    # Collect gradients from all parameters
    grads = [p.grad.view(-1) for p in params if p.grad is not None]
    if not grads:
        return

    all_grads = torch.cat(grads)

    # Single all-reduce call
    dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
    all_grads /= world_size

    # Write back
    offset = 0
    for p in params:
        if p.grad is not None:
            numel = p.numel()
            p.grad.data.copy_(all_grads[offset:offset + numel].view_as(p.grad.data))
            offset += numel


def sync_adaptive_lr(kl_mean, learning_rate, desired_kl, device,
                     lr_min=1e-5, lr_max=1e-2, scale=1.5):
    """Synchronize KL divergence across GPUs, adjust LR on rank 0, and broadcast.

    Args:
        kl_mean: local KL divergence mean (scalar tensor).
        learning_rate: current learning rate (float).
        desired_kl: target KL divergence.
        device: torch device for tensors.
        lr_min: minimum allowed learning rate.
        lr_max: maximum allowed learning rate.
        scale: multiplicative factor for LR adjustment.

    Returns:
        Updated learning rate (float), consistent across all GPUs.
    """
    if dist.is_initialized():
        # Average KL across all GPUs
        kl_tensor = kl_mean.clone().detach()
        dist.all_reduce(kl_tensor, op=dist.ReduceOp.SUM)
        kl_tensor /= dist.get_world_size()
        kl_mean = kl_tensor

    # Adjust learning rate based on KL
    if kl_mean > desired_kl * 2.0:
        learning_rate = max(lr_min, learning_rate / scale)
    elif kl_mean < desired_kl / 2.0 and kl_mean > 0.0:
        learning_rate = min(lr_max, learning_rate * scale)

    if dist.is_initialized():
        # Broadcast learning rate from rank 0 to ensure consistency
        lr_tensor = torch.tensor(learning_rate, device=device)
        dist.broadcast(lr_tensor, src=0)
        learning_rate = lr_tensor.item()

    return learning_rate
