"""Host-to-device copies without a host sync (training.pinned_input_h2d).

A plain .to(device) of a CPU tensor waits for the GPU queue to drain, so the host
cannot queue the next work while the GPU runs. With the switch on, CPU tensors go
through a reusable, CUDA-event-guarded pinned host buffer pool with a non-blocking
copy — eliminating both stream stalls and per-step cudaHostAlloc overhead.
"""

from __future__ import annotations

import collections
import contextlib
import threading
from typing import Optional

import torch

_enabled = False
_MAX_SINGLE_PINNED_BYTES = 128 << 20  # 128 MiB cap per pooled buffer
_MAX_POOL_BYTES = 512 << 20           # 512 MiB cap per process


class _PinnedBufferPool:
    """Per-device power-of-2 pinned byte-buffer pool guarded by CUDA stream events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[tuple[int, int], collections.deque] = collections.defaultdict(collections.deque)
        self._total_bytes = 0

    @staticmethod
    def _bucket_size(nbytes: int) -> int:
        if nbytes <= 256:
            return 256
        return 1 << (nbytes - 1).bit_length()

    def acquire(self, nbytes: int, device_index: int) -> Optional[torch.Tensor]:
        if nbytes <= 0 or nbytes > _MAX_SINGLE_PINNED_BYTES:
            return None
        bucket = self._bucket_size(nbytes)
        key = (device_index, bucket)
        with self._lock:
            q = self._buckets[key]
            if q:
                buf, ev = q[0]
                if ev is None or ev.query():
                    q.popleft()
                    return buf
            if self._total_bytes + bucket > _MAX_POOL_BYTES:
                # Reclaim any ready buffer from other buckets before giving up.
                for other_key, other_q in list(self._buckets.items()):
                    while other_q and (other_q[0][1] is None or other_q[0][1].query()):
                        _, _ = other_q.popleft()
                        self._total_bytes -= other_key[1]
                        if self._total_bytes + bucket <= _MAX_POOL_BYTES:
                            break
                    if self._total_bytes + bucket <= _MAX_POOL_BYTES:
                        break
                if self._total_bytes + bucket > _MAX_POOL_BYTES:
                    return None
            self._total_bytes += bucket
        # Allocate outside lock to avoid blocking other threads on cudaHostAlloc.
        try:
            return torch.empty(bucket, dtype=torch.uint8, pin_memory=True)
        except Exception:
            with self._lock:
                self._total_bytes -= bucket
            return None

    def release(self, buf: torch.Tensor, device_index: int, event: Optional[torch.cuda.Event]) -> None:
        bucket = int(buf.numel())
        key = (device_index, bucket)
        with self._lock:
            self._buckets[key].append((buf, event))

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._total_bytes = 0


_POOL = _PinnedBufferPool()


def clear_pinned_pool() -> None:
    """Release cached pinned host buffers (useful in tests or shutdown)."""
    _POOL.clear()


def set_pinned_input_h2d(enabled: bool) -> None:
    global _enabled
    _enabled = bool(enabled)


def pinned_input_h2d() -> bool:
    return _enabled


@contextlib.contextmanager
def staged_pinned_tensor(shape, dtype: torch.dtype, device):
    """Yield a writable pinned CPU tensor of (shape, dtype) backed by the pool.

    On exit, records a CUDA event on the current stream of device so the buffer
    is only recycled once any queued non-blocking H2D copy from it has finished.
    """
    device = torch.device(device)
    if device.type != "cuda":
        yield torch.empty(shape, dtype=dtype)
        return
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel == 0:
        yield torch.empty(shape, dtype=dtype)
        return
    elem_size = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * elem_size
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    raw = _POOL.acquire(nbytes, dev_idx)
    if raw is None:
        yield torch.empty(shape, dtype=dtype, pin_memory=True)
        return
    view = raw[:nbytes].view(dtype).view(shape)
    try:
        yield view
    finally:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(device))
        _POOL.release(raw, dev_idx, ev)


def h2d_pinned(t: torch.Tensor, device, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Always copy CPU t to CUDA device via the pooled pinned buffer (non-blocking)."""
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    device = torch.device(device)
    if t.device.type != "cpu" or device.type != "cuda":
        return t.to(device=device)
    if t.numel() == 0:
        return torch.empty(t.shape, dtype=t.dtype, device=device)
    if t.is_pinned():
        return t.to(device=device, non_blocking=True)
    with staged_pinned_tensor(t.shape, t.dtype, device) as host_buf:
        host_buf.copy_(t)
        return host_buf.to(device=device, non_blocking=True)


def h2d(t: torch.Tensor, device, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """t.to(dtype=dtype, device=device), through pooled pinned memory when enabled."""
    if not _enabled:
        return t.to(dtype=dtype, device=device) if dtype is not None else t.to(device=device)
    return h2d_pinned(t, device, dtype=dtype)


def sample_tensor(t: torch.Tensor, device, dtype: torch.dtype) -> torch.Tensor:
    """One sample's tensor before stacking: stays on the host when enabled, so the batch uploads once."""
    return t.to(dtype=dtype) if _enabled else t.to(dtype=dtype, device=device)
