"""CUDA-graph replay of one TouchWAM denoising step (deploy-only, opt-in).

Inference of a regional TouchWAM checkpoint is launch-bound on a 24 GB card: one
request runs 10 denoising steps whose few hundred tokens leave the GPU waiting on
Python to issue thousands of small kernels. Every request of a task has the same
shapes, so one step can be captured once and replayed with the same kernels.

``TOUCHWAM_CUDA_GRAPH=1`` enables it. ``TOUCHWAM_CUDA_GRAPH_CHECK=1`` additionally runs
the eager step next to every replay of the first few requests and logs the largest
difference. A capture failure disables the graph for the process and falls back to
the eager step, so an evaluation never stops because of it.

Static inputs: every tensor argument is copied into the graph's own input buffer before
each replay, except objects exposing ``graph_signature()`` (the serving ``StepContext``):
their tensors are persistent buffers the graph reads in place, refreshed by their owner
before the replay; their addresses are part of the signature. RTC passes
``rtc=(action_prefix, prefix_mask)`` as further static inputs. With a serving runtime
attached (``model._serving_runtime``), its ``graph_key()`` (profile, calibration hash,
RoPE precision) is part of the signature too, so a profile change always recaptures.
"""

from __future__ import annotations

import logging
import os

import torch

LOG = logging.getLogger(__name__)


class _NotCapturable(RuntimeError):
    pass


def enabled() -> bool:
    return os.environ.get("TOUCHWAM_CUDA_GRAPH", "1") == "1" and torch.cuda.is_available()


def _flatten(obj, tensors, path="r"):
    """Structure signature of a nested dict/tuple/list; tensors are collected in order.

    Objects with ``graph_signature()`` are persistent inputs: not collected (never cloned or
    copied), identified by their signature, passed to the step as they are."""
    graph_signature = getattr(obj, "graph_signature", None)
    if callable(graph_signature) and not isinstance(obj, torch.Tensor):
        return ("P", type(obj).__name__, graph_signature())
    if isinstance(obj, torch.Tensor):
        tensors.append(obj)
        return ("T", tuple(obj.shape), str(obj.dtype), str(obj.device))
    if isinstance(obj, dict):
        return ("D", tuple((k, _flatten(obj[k], tensors, f"{path}.{k}")) for k in obj))
    if isinstance(obj, (tuple, list)):
        return ("L" if isinstance(obj, list) else "U", tuple(_flatten(v, tensors, f"{path}[{i}]") for i, v in enumerate(obj)))
    try:
        hash(obj)
        return ("V", obj)
    except TypeError:
        return ("R", repr(obj))


def _rebuild(obj, it):
    if isinstance(obj, torch.Tensor):
        return next(it)
    if isinstance(obj, dict):
        return {k: _rebuild(v, it) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_rebuild(v, it) for v in obj)
    if isinstance(obj, list):
        return [_rebuild(v, it) for v in obj]
    return obj


def runtime_key(model):
    """Signature part of an attached serving runtime (None without one)."""
    runtime = None if model is None else model.__dict__.get("_serving_runtime")
    return None if runtime is None else runtime.graph_key()


def _cuda_device_context(tensors):
    """Context manager selecting the CUDA device of ``tensors`` (supports non-zero GPU indices)."""
    import contextlib

    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            return torch.cuda.device(t.device)
    return contextlib.nullcontext()


class GraphedStep:
    """Callable with the signature of ``step(actions, at, touch, shared, vt, tt[, rtc])``."""

    def __init__(self, step_fn, check_requests: int | None = None, model=None, max_graphs: int = 2):
        from collections import OrderedDict

        self.step_fn = step_fn
        self.model = model
        self.max_graphs = max(1, int(max_graphs))
        # The DiT RoPE table is cached on the GPU only with pinned uploads on (same values);
        # without the cache every step uploads it from the host, which a graph cannot hold.
        from touchwam.models.h2d import set_pinned_input_h2d
        set_pinned_input_h2d(True)
        self.graph = None
        self.signature = None
        self.static_in = None
        self.static_out = None
        self._graphs: OrderedDict = OrderedDict()
        self._active_runtime_key = None
        self._graph_pool = None
        self.disabled = False
        self.captures = 0
        self.replays = 0
        if check_requests is None:
            check_requests = int(os.environ.get("TOUCHWAM_CUDA_GRAPH_CHECK_REQUESTS", "3")) \
                if os.environ.get("TOUCHWAM_CUDA_GRAPH_CHECK", "0") == "1" else 0
        self.check_left = check_requests
        self.max_abs_diff = 0.0

    def _capture(self, args, signature):
        statics = [t.clone() for t in self._tensors]
        static_args = _rebuild(args, iter(statics))
        # One plain step fills one-time caches (RoPE tables, masks) that copy to the GPU and
        # runs the input validation once for this request's shapes.
        with _cuda_device_context(statics):
            self.step_fn(*static_args)
            torch.cuda.synchronize()
            with self._unvalidated():
                self._check_and_capture(static_args, statics, signature)

    def _unvalidated(self):
        """Skip the per-step host-side input checks (isfinite of the noise) while recording; the
        eager step above has just run them on the same request."""
        import contextlib
        modules = [m for m in (self.model.modules() if self.model is not None else ())
                   if "_validate_inputs" in type(m).__dict__ or "_validate_inputs" in m.__dict__]

        @contextlib.contextmanager
        def scope():
            saved = [(m, m.__dict__.get("_validate_inputs", None)) for m in modules]
            for m in modules:
                m._validate_inputs = False
            try:
                yield
            finally:
                for m, value in saved:
                    if value is None:
                        m.__dict__.pop("_validate_inputs", None)
                    else:
                        m._validate_inputs = value
        return scope()

    def _check_and_capture(self, static_args, statics, signature):
        # A host synchronisation left inside the step would break the capture (and leave the
        # allocator mid-capture); list every one in eager mode first.
        import traceback
        import warnings
        previous = torch.cuda.get_sync_debug_mode()
        sites = {}
        original_showwarning = warnings.showwarning
        torch.cuda.set_sync_debug_mode("warn")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.showwarning = lambda *a, **k: sites.setdefault(
                    "".join(traceback.format_stack(limit=6)[:-2]), None)
                self.step_fn(*static_args)
        finally:
            warnings.showwarning = original_showwarning
            torch.cuda.set_sync_debug_mode(previous)
        if sites:
            LOG.warning("Denoising step synchronises with the host at %d site(s), cannot capture:\n%s",
                        len(sites), "\n----\n".join(sites))
            raise _NotCapturable(f"{len(sites)} synchronising site(s)")
        # The simulator shares this 24 GB card: hand cached blocks back before the graph
        # gets its own memory pool, and warm up once on a side stream (library workspaces).
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.step_fn(*static_args)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free_before = torch.cuda.mem_get_info()[0]
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            out = self.step_fn(*static_args)
        self.graph, self.signature, self.static_in, self.static_out = graph, signature, statics, out
        self._graphs[signature] = (graph, statics, out)
        while len(self._graphs) > self.max_graphs:
            self._graphs.popitem(last=False)
        self.captures += 1
        LOG.info("CUDA graph captured for a TouchWAM denoising step (%d input tensors, capture #%d, "
                 "graph pool %.0f MiB)", len(statics), self.captures,
                 (free_before - torch.cuda.mem_get_info()[0]) / 2**20)

    def __call__(self, actions, at, touch, shared, vt, tt, *, rtc=None, new_request=False):
        args = (actions, at, touch, shared, vt, tt) + (() if rtc is None else (rtc,))
        if self.disabled:
            return self.step_fn(*args)
        tensors = []
        rkey = runtime_key(self.model)
        signature = (rkey, _flatten(args, tensors))
        self._tensors = tensors
        try:
            if rkey != self._active_runtime_key:
                self._graphs.clear()
                self._graph_pool = None
                self.graph = self.signature = self.static_in = self.static_out = None
                self._active_runtime_key = rkey
            cached = self._graphs.get(signature)
            if cached is not None:
                self._graphs.move_to_end(signature)
                self.graph, self.static_in, self.static_out = cached
                self.signature = signature
            else:
                self.graph = None
                self._capture(args, signature)
            with _cuda_device_context(self.static_in):
                for dst, src in zip(self.static_in, tensors):
                    if dst.data_ptr() != src.data_ptr():
                        dst.copy_(src)
                self.graph.replay()
            self.replays += 1
        except _NotCapturable as error:
            LOG.warning("CUDA graph disabled, eager denoising from now on: %s", error)
            self.disabled, self.graph, self.static_in, self.static_out = True, None, None, None
            self._graphs.clear()
            return self.step_fn(*args)
        except Exception as error:  # noqa: BLE001 - fall back to the eager step for the whole process
            LOG.warning("CUDA graph disabled, eager denoising from now on: %s", error)
            self.disabled, self.graph, self.static_in, self.static_out = True, None, None, None
            self._graphs.clear()
            try:
                torch.cuda.synchronize()
            finally:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            return self.step_fn(*args)
        out = tuple(None if o is None else o.clone() for o in self.static_out)
        if self.check_left > 0:
            eager = self.step_fn(*args)
            diff = max((float((a.float() - b.float()).abs().max()) for a, b in zip(out, eager) if a is not None),
                       default=0.0)
            self.max_abs_diff = max(self.max_abs_diff, diff)
            LOG.info("CUDA graph check: max |graph - eager| = %.3e (running max %.3e)", diff, self.max_abs_diff)
            if new_request:
                self.check_left -= 1
        return out
