"""Paired serving-profile benchmark: latency, VRAM and action + tactile error against ``bf16``.

Every profile runs the same requests (same seeds, so the same initial noise) through
``generate(..., unnormalize=False)``; the ``bf16`` profile (StepContext + folded caps +
GraphedStep) is the reference. Errors are in the model's normalized action space and in
the decoded tactile maps, reported overall and per dimension (action dimension / tactile
region) as MAE, p99 and max |error|, with pass/fail thresholds.

Programmatic::

    report = benchmark(Workload(model, evaluation=requests, calibration=calib), ["fp8_dynamic", "fp8_static"])
    print(format_report(report))

CLI (the factory returns a :class:`Workload`)::

    python -m touchwam.serving.runtime.bench my_module:make_workload --profiles fp8_dynamic fp8_static \\
        --out bench.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from .profiles import PROFILES, attach_serving_runtime

BASELINE = "bf16"
GIB = 2**30


@dataclass
class Thresholds:
    """Pass/fail limits on the errors against the bf16 reference (``None`` disables a check)."""

    action_mae: Optional[float] = 0.015
    action_max_abs: Optional[float] = 0.10
    tactile_mae: Optional[float] = 0.015
    tactile_max_abs: Optional[float] = None


@dataclass
class Workload:
    """A loaded eval-mode model and representative ``generate()`` requests (each with its seed)."""

    model: nn.Module
    evaluation: Sequence[Mapping]
    calibration: Sequence[Mapping] = ()
    max_text_len: Optional[int] = 512
    rope_impl: Optional[str] = None
    offload_bf16: bool = True
    thresholds: Thresholds = field(default_factory=Thresholds)


def _quantile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[math.ceil(position)] - ordered[lower]) * (position - lower)


def _run(model, case: Mapping):
    result = model.generate(**{**case, "unnormalize": False})
    actions = result.get("actions")
    tactile = result.get("future_tactile_maps")
    snapshot = (None if actions is None else np.asarray(actions, dtype=np.float64),
                None if tactile is None else np.asarray(tactile, dtype=np.float64))
    for value in snapshot:
        if value is not None and not np.isfinite(value).all():
            raise ValueError("Non-finite generate() output")
    return snapshot


def _dimension_matrix(error: np.ndarray, kind: str) -> np.ndarray:
    if kind == "tactile" and error.ndim == 5:  # [F, region, C, h, w]: one column per region
        return np.moveaxis(error, 1, -1).reshape(-1, error.shape[1])
    return error.reshape(-1, error.shape[-1])


def error_stats(reference: Sequence[np.ndarray], prediction: Sequence[np.ndarray], kind: str) -> Optional[dict]:
    pairs = [(r, p) for r, p in zip(reference, prediction, strict=True) if r is not None]
    if not pairs:
        return None
    columns = []
    for expected, actual in pairs:
        if expected.shape != actual.shape:
            raise ValueError(f"{kind} output shape changed from {expected.shape} to {actual.shape}")
        columns.append(_dimension_matrix(np.abs(actual - expected), kind))
    matrix = np.concatenate(columns, axis=0)
    return dict(
        mae=float(matrix.mean()),
        p99=float(np.quantile(matrix, 0.99)),
        max_abs=float(matrix.max()),
        dimension_axis="action_dim" if kind == "action" else "region",
        mae_by_dimension=matrix.mean(0).tolist(),
        p99_by_dimension=np.quantile(matrix, 0.99, axis=0).tolist(),
        max_abs_by_dimension=matrix.max(0).tolist(),
        elements=int(matrix.size),
    )


def _checks(errors: dict, thresholds: Thresholds) -> dict:
    checks = {}
    for kind in ("action", "tactile"):
        stats = errors.get(kind)
        for metric in ("mae", "max_abs"):
            limit = getattr(thresholds, f"{kind}_{metric}")
            if limit is not None and stats is not None:
                checks[f"{kind}_{metric}<={limit}"] = stats[metric] <= limit
    return checks


def benchmark(workload: Workload, profiles: Sequence[str] = ("fp8_dynamic", "fp8_static"), *,
              repeats: int = 3, warmup: int = 1) -> dict:
    """Run ``bf16`` and each profile; returns a JSON-serializable report."""
    if not len(workload.evaluation) or repeats < 1 or warmup < 0:
        raise ValueError("Supply evaluation requests, repeats >= 1 and warmup >= 0")
    profiles = [p for p in profiles if p != BASELINE]
    unknown = [p for p in profiles if p not in PROFILES]
    if unknown or len(set(profiles)) != len(profiles):
        raise ValueError(f"Profiles must be distinct names from {sorted(PROFILES)}, got {list(profiles)}")
    model = workload.model
    device = model.device
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    report = dict(
        torch=str(torch.__version__),
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if cuda else None,
        repeats=repeats,
        warmup=warmup,
        evaluation_requests=len(workload.evaluation),
        calibration_requests=len(workload.calibration),
        thresholds=asdict(workload.thresholds),
        reference=BASELINE,
        profiles={},
    )
    reference = None
    for profile in [BASELINE, *profiles]:
        sync()
        start = time.perf_counter()
        options = dict(max_text_len=workload.max_text_len, rope_impl=workload.rope_impl,
                       offload_bf16=workload.offload_bf16)
        if PROFILES[profile].fp8 == "static":
            if not len(workload.calibration):
                raise ValueError("fp8_static needs calibration requests")
            options.update(calibration_fn=list(workload.calibration),
                           calibration_requests=len(workload.calibration))
        with attach_serving_runtime(model, profile, **options) as runtime:
            sync()
            attach_ms = (time.perf_counter() - start) * 1000
            resident = torch.cuda.memory_allocated(device) if cuda else None
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            _run(model, workload.evaluation[0])
            sync()
            first_ms = (time.perf_counter() - start) * 1000
            for i in range(warmup):
                _run(model, workload.evaluation[i % len(workload.evaluation)])
            outputs = [_run(model, case) for case in workload.evaluation]
            samples = []
            for _ in range(repeats):
                for case in workload.evaluation:
                    sync()
                    start = time.perf_counter()
                    _run(model, case)
                    sync()
                    samples.append((time.perf_counter() - start) * 1000)
            graphed = model.__dict__.get("_cuda_graph_step")
            entry = dict(
                description=PROFILES[profile].description,
                calibration_hash=runtime.calibration_hash,
                attach_ms=attach_ms,
                first_call_ms=first_ms,
                latency_ms=dict(p50=_quantile(samples, 0.5), p90=_quantile(samples, 0.9),
                                mean=float(np.mean(samples)), samples=len(samples)),
                resident_vram_gib=None if resident is None else resident / GIB,
                peak_vram_gib=torch.cuda.max_memory_allocated(device) / GIB if cuda else None,
                cuda_graph=None if graphed is None else dict(
                    captures=graphed.captures, replays=graphed.replays, disabled=graphed.disabled),
            )
        if reference is None:
            reference = outputs
        errors = dict(
            action=error_stats([r[0] for r in reference], [o[0] for o in outputs], "action"),
            tactile=error_stats([r[1] for r in reference], [o[1] for o in outputs], "tactile"),
        )
        checks = _checks(errors, workload.thresholds)
        entry.update(errors=errors, checks=checks, passed=all(checks.values()))
        base = report["profiles"].get(BASELINE)
        if base is not None:
            entry["speedup_p50"] = base["latency_ms"]["p50"] / entry["latency_ms"]["p50"]
        report["profiles"][profile] = entry
    report["passed"] = all(p["passed"] for p in report["profiles"].values())
    return report


def format_report(report: dict) -> str:
    lines = [f"{report.get('gpu') or report['device']} | torch {report['torch']} | "
             f"{report['evaluation_requests']} requests x {report['repeats']} repeats (reference: {report['reference']})",
             f"{'profile':<12} {'p50 ms':>8} {'p90 ms':>8} {'mean ms':>8} {'speedup':>8} {'resident':>9} {'peak':>7} "
             f"{'act MAE':>9} {'act p99':>9} {'act max':>9} {'tac MAE':>9} {'tac max':>9}  pass"]
    for name, p in report["profiles"].items():
        a, t = p["errors"]["action"] or {}, p["errors"]["tactile"] or {}
        lat = p["latency_ms"]

        def num(v, fmt):
            return format(v, fmt) if v is not None else "-"

        lines.append(
            f"{name:<12} {lat['p50']:>8.2f} {lat['p90']:>8.2f} {lat['mean']:>8.2f} {num(p.get('speedup_p50'), '>8.2f')} "
            f"{num(p['resident_vram_gib'], '>8.2f')}G {num(p['peak_vram_gib'], '>6.2f')}G "
            f"{num(a.get('mae'), '>9.2e')} {num(a.get('p99'), '>9.2e')} {num(a.get('max_abs'), '>9.2e')} "
            f"{num(t.get('mae'), '>9.2e')} {num(t.get('max_abs'), '>9.2e')}  {'PASS' if p['passed'] else 'FAIL'}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("factory", help="Importable module:function returning a Workload")
    parser.add_argument("--profiles", nargs="+", default=["fp8_dynamic", "fp8_static"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)
    module, sep, factory = args.factory.partition(":")
    if not sep or not module or not factory:
        parser.error("Expected module:function")
    workload = getattr(importlib.import_module(module), factory)()
    report = benchmark(workload, args.profiles, repeats=args.repeats, warmup=args.warmup)
    print(format_report(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as tmp:
            try:
                json.dump(report, tmp, indent=2, allow_nan=False)
                tmp.write("\n")
                tmp.close()
                os.replace(tmp.name, args.out)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
