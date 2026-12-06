"""Opt-in runtime settings that change scheduling only, never what is computed.

- ``training.numa_bind``: run each rank, and the DataLoader workers it forks, on the
  CPU cores of its GPU's NUMA node, so its host work and pinned buffers stay local to
  the GPU's socket. Uses ``nvidia-smi`` and the kernel's sysfs topology; does nothing if
  either is unavailable. From official TouchWAM main.
- ``training.gc_every_steps``: no automatic Python GC in the training process. After
  the first steps the long-lived objects (torch.compile, DeepSpeed, the data pipeline)
  move to the permanent generation, generation 1 runs every N steps, and a full
  collection every ``training.gc_full_every_steps``, so cycles reaching generation 2 are
  still freed on long runs. All at the same step on every rank.
- ``training.dataloader_worker_nice``: each DataLoader worker raises its own niceness,
  so on a busy host the scheduler serves the training process (which launches the
  kernels and is on the step's critical path) before the workers. The workers decode
  the same samples; they only yield the CPU first when both want it.
"""

from __future__ import annotations

import gc
import logging
import os
import subprocess
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_GC_FREEZE_STEPS = (1, 2, 4)


def python_gc_kind(steps_done: int, every: int, full_every: Optional[int]) -> Optional[str]:
    """Which collection is due after ``steps_done`` steps of this process, if any."""
    if steps_done in _GC_FREEZE_STEPS:
        return "freeze"
    if full_every and steps_done % full_every == 0:
        return "full"
    if steps_done % every == 0:
        return "young"
    return None


def run_python_gc(kind: str) -> int:
    """Run a collection of ``python_gc_kind``; returns the unreachable objects it found."""
    if kind == "young":
        return gc.collect(1)
    found = gc.collect()
    if kind == "freeze":
        gc.freeze()
    return found


def niced_worker_init(nice: int, inner: Optional[Callable[[int], None]], worker_id: int) -> None:
    """``worker_init_fn`` for ``training.dataloader_worker_nice``; then runs ``inner``."""
    os.nice(nice)
    if inner is not None:
        inner(worker_id)


def _parse_cpulist(spec: str) -> set[int]:
    cpus = set()
    for part in spec.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def _gpu_numa_cpus():
    local = int(os.environ.get("LOCAL_RANK", "0"))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    phys = visible.split(",")[local].strip() if visible else str(local)
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    bus = None
    for line in out.splitlines():
        idx, uuid, pci = [x.strip() for x in line.split(",")]
        if phys in (idx, uuid):
            bus = pci
    if bus is None:
        return None
    dom, rest = bus.split(":", 1)
    sysname = f"{dom[-4:]}:{rest}".lower()  # nvidia-smi: 00000000:1B:00.0, sysfs: 0000:1b:00.0
    with open(f"/sys/bus/pci/devices/{sysname}/numa_node") as f:
        node = int(f.read().strip())
    if node < 0:
        return None
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        return node, _parse_cpulist(f.read())


def bind_to_gpu_numa_node() -> None:
    """Restrict this process (and the processes it forks later) to its GPU's NUMA node."""
    if not hasattr(os, "sched_setaffinity"):
        return
    try:
        res = _gpu_numa_cpus()
        if not res:
            return
        node, cpus = res
        allowed = os.sched_getaffinity(0) & cpus
        if allowed:
            os.sched_setaffinity(0, allowed)
            logger.info("rank %s bound to NUMA node %d (%d CPUs)", os.environ.get("LOCAL_RANK"), node, len(allowed))
    except Exception as exc:  # best effort
        logger.warning("NUMA binding skipped: %s", exc)
