"""Static FP8 activation-scale calibration.

Calibration runs eager: a CUDA graph captured while scales are being collected would
freeze the collecting branch (and a graph captured before would replay the uncalibrated
one). So the denoising graph is dropped and suspended for the calibration requests, the
per-projection maxima are validated and locked, and a hash of the locked scales becomes
part of the graph signature: the next request captures a fresh graph of the static path.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping

import torch
from torch import nn

from .fp8 import Fp8Linear


def drop_cuda_graph(model: nn.Module) -> None:
    """Release a captured denoising graph (and its memory pool); the next request recaptures."""
    if model.__dict__.get("_cuda_graph_step") is not None:
        model._cuda_graph_step = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def static_fp8_modules(model: nn.Module) -> list[tuple[str, Fp8Linear]]:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, Fp8Linear) and m.static]


def calibration_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, module in static_fp8_modules(model):
        digest.update(name.encode())
        digest.update(module.act_scale.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


def _runner(model, requests) -> tuple[Callable[[int], object], int | None]:
    if callable(requests):
        return requests, None
    if isinstance(requests, Mapping):
        requests = [requests]
    cases = list(requests)
    if not cases or not all(isinstance(c, Mapping) for c in cases):
        raise ValueError("Calibration needs a callable(i) or a nonempty list of generate() kwargs")

    def run(i):
        return model.generate(**cases[i % len(cases)])

    return run, len(cases)


@torch.no_grad()
def calibrate_static_fp8(
    model: nn.Module,
    requests: Callable[[int], object] | Iterable[Mapping] | Mapping,
    *,
    calibration_requests: int | None = None,
) -> str:
    """Collect the max activation scale of every static ``Fp8Linear`` over representative requests.

    ``requests`` is ``callable(i)`` running request ``i`` end to end, or ``generate()`` kwargs
    (cycled). Returns the calibration hash, also stored as ``model._serving_calibration_hash``.
    """
    modules = static_fp8_modules(model)
    if not modules:
        raise ValueError("No static Fp8Linear modules; quantize with static=True first")
    run, available = _runner(model, requests)
    count = calibration_requests if calibration_requests is not None else (available or 3)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("calibration_requests must be a positive integer")
    suspended = model.__dict__.get("_serving_graph_suspended", False)
    drop_cuda_graph(model)
    model._serving_graph_suspended = True
    model._serving_calibration_hash = None
    for _, module in modules:
        module.act_scale.zero_()
        module.scale_locked = False
        module.collecting_scales = True
    try:
        for i in range(count):
            run(i)
    finally:
        for _, module in modules:
            module.collecting_scales = False
        model._serving_graph_suspended = suspended
    scales = torch.stack([m.act_scale.detach().float() for _, m in modules]).cpu()
    bad = [name for (name, _), s in zip(modules, scales.tolist()) if not (s > 0 and s < float("inf"))]
    if bad:
        raise RuntimeError(f"Static FP8 calibration produced invalid scales for {len(bad)} projection(s), "
                           f"e.g. {bad[:3]}; were the calibration requests run through the quantized model?")
    for _, module in modules:
        module.scale_locked = True
    digest = calibration_hash(model)
    model._serving_calibration_hash = digest
    drop_cuda_graph(model)
    return digest


__all__ = ["calibrate_static_fp8", "calibration_hash", "drop_cuda_graph", "static_fp8_modules"]
