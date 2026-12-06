"""Overlap and filter DeepSpeed ZeRO-1/2 post-step parameter all-gathers.

Two composable optimizations share this single ZeRO-1/2 hook:
1. ``async_allgather`` (``training.overlap_param_allgather``): launches each active
   group's ``dist.all_gather_into_tensor(..., async_op=True)`` so the next step's
   frozen VAE/text encode runs while updated bf16 shards are still in flight.
2. Inactive modality group skip (when bound to :class:`ModalityAwareAdamW`): groups
   whose parameters were not updated in the just-finished step already have identical
   bf16 shards on every rank, so their all-gather is skipped completely.
"""

from __future__ import annotations

import logging

import torch.distributed as dist

logger = logging.getLogger(__name__)

_pending: list = []
_original = None
_async_allgather: bool = True
_bound_optimizer = None


def _all_gather_dp_groups_hook(
    groups_flat, partitioned_param_groups, dp_process_group, start_alignment_factor, allgather_bucket_size
):
    active_flags = None
    if _bound_optimizer is not None and hasattr(_bound_optimizer, "consume_last_step_active_groups"):
        flags = _bound_optimizer.consume_last_step_active_groups()
        if flags is not None and len(flags) == len(groups_flat):
            active_flags = flags

    if not _async_allgather:
        if active_flags is None:
            return _original(
                groups_flat, partitioned_param_groups, dp_process_group, start_alignment_factor, allgather_bucket_size
            )
        active_indices = [i for i, active in enumerate(active_flags) if active]
        if not active_indices:
            return None
        return _original(
            [groups_flat[i] for i in active_indices],
            [partitioned_param_groups[i] for i in active_indices],
            [dp_process_group[i] for i in active_indices],
            start_alignment_factor,
            allgather_bucket_size,
        )

    for idx, (group_flat, partitioned_params, group) in enumerate(
        zip(groups_flat, partitioned_param_groups, dp_process_group)
    ):
        if active_flags is not None and not active_flags[idx]:
            continue
        if dist.get_world_size(group=group) == 1:
            continue
        rank = dist.get_rank(group=group)
        _pending.append(dist.all_gather_into_tensor(group_flat, partitioned_params[rank], group=group, async_op=True))


def install(*, async_allgather: bool = True, optimizer=None) -> None:
    """Install the ZeRO-1/2 post-step all-gather hook (idempotent)."""
    global _original, _async_allgather, _bound_optimizer
    from deepspeed.runtime.zero import stage_1_and_2

    _async_allgather = bool(async_allgather)
    _bound_optimizer = optimizer
    if _original is None:
        _original = stage_1_and_2.all_gather_dp_groups
        stage_1_and_2.all_gather_dp_groups = _all_gather_dp_groups_hook
    logger.info(
        "ZeRO-1/2 parameter all-gather: async=%s, skip_inactive_groups=%s",
        _async_allgather,
        _bound_optimizer is not None,
    )


def uninstall() -> None:
    global _original, _async_allgather, _bound_optimizer
    wait()
    if _original is not None:
        from deepspeed.runtime.zero import stage_1_and_2

        stage_1_and_2.all_gather_dp_groups = _original
        _original = None
    _async_allgather = True
    _bound_optimizer = None


def wait() -> None:
    """Make the current stream wait for every in-flight parameter all-gather."""
    while _pending:
        _pending.pop(0).wait()


__all__ = ["install", "uninstall", "wait"]
