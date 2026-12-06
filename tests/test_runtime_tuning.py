"""training.numa_bind, training.gc_every_steps and training.dataloader_worker_nice helpers."""

import functools
import gc
import multiprocessing as mp
import os

import pytest

from touchwam.training.utils import runtime_tuning as rt


def test_parse_cpulist():
    assert rt._parse_cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}


@pytest.mark.parametrize(
    "step,kind",
    [(1, "freeze"), (2, "freeze"), (3, None), (4, "freeze"), (49, None), (50, "young"), (999, None), (1000, "full")],
)
def test_python_gc_schedule(step, kind):
    assert rt.python_gc_kind(step, 50, 1000) == kind


def test_full_collection_can_be_turned_off():
    assert rt.python_gc_kind(1000, 50, None) == "young"


def test_full_collection_frees_cycles_that_generation_one_leaves():
    class Node:
        pass

    gc.disable()
    try:
        gc.collect()
        keep = [Node() for _ in range(3)]
        for node in keep:
            node.me = node
        gc.collect()  # the cycles are alive here, so they move to the oldest generation
        del keep, node
        assert rt.run_python_gc("young") == 0
        assert rt.run_python_gc("full") >= 3
    finally:
        gc.enable()


def test_freeze_moves_survivors_out_of_collection():
    gc.collect()
    keep = [[] for _ in range(100)]
    try:
        rt.run_python_gc("freeze")
        assert gc.get_freeze_count() > 0
        assert keep
    finally:
        gc.unfreeze()


def test_binding_does_nothing_without_a_topology(monkeypatch):
    monkeypatch.setattr(rt, "_gpu_numa_cpus", lambda: None)
    rt.bind_to_gpu_numa_node()


def test_binding_failure_is_not_fatal(monkeypatch):
    def fail():
        raise OSError("no sysfs")

    monkeypatch.setattr(rt, "_gpu_numa_cpus", fail)
    rt.bind_to_gpu_numa_node()


def test_niced_worker_init_raises_niceness_then_runs_the_inner_init():
    def child(q):
        before = os.nice(0)
        seen = []
        functools.partial(rt.niced_worker_init, 5, seen.append)(3)
        q.put((os.nice(0) - before, seen))

    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=child, args=(q,))
    p.start()
    delta, seen = q.get(timeout=30)
    p.join()
    assert delta == 5 and seen == [3]


def test_niced_worker_init_without_inner():
    ctx = mp.get_context("fork")
    p = ctx.Process(target=rt.niced_worker_init, args=(2, None, 0))
    p.start()
    p.join()
    assert p.exitcode == 0
