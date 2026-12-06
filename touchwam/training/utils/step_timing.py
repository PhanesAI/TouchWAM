"""Per-step stage timing for the training loop (``training.step_timing``).

Each stage records CPU wall time and, on CUDA, the current-stream elapsed time
between two events (includes GPU idle inside the stage; not kernel-only time).
Events are read in :meth:`StepTimer.end_step`, which the loop calls after the
step's metrics reduction has already synchronized the stream, so timing adds no
extra sync. Stages nest (``prepare_inputs`` inside ``compute_loss``) and are not
additive; ``step`` is the wall time from receiving the batch to the end of the
step and ``iteration`` the time between consecutive step starts. ``data_wait``
runs from the end of the previous loop iteration (:meth:`finish_iteration`) to the
batch arriving. Stages recorded after :meth:`end_step` (logging, checkpointing) are
reported with the following step.

Every ``summary_every`` steps all ranks exchange their window medians and rank 0
prints ``STEP_TIMING {...}`` and appends it to ``<output>/step_timing.jsonl``
(per-stage median of the rank medians and the rank max, plus samples/s).

MFU (``step_timing.mfu``): the FLOPs of each distinct batch modality / tactile
shape signature are counted once (on first encounter) with
``torch.utils.flop_counter.FlopCounterMode`` around:
- ``model``: trainable model forward (video + action + tactile expert streams);
  multiplied by ``3 x`` for forward + backward (activation recompute is not
  counted, so this is MFU, not HFU).
- ``encoder``: frozen video/text input encoders inside ``prepare_inputs`` (1x fwd).
- ``tactile_encoder``: frozen tactile observation encoder (e.g. ``UnifiedTactileEncoder``)
  invoked inside ``compute_loss`` (1x fwd only; subtracted from enclosing ``model``
  so frozen tactile forward FLOPs are never mis-multiplied by 3x).

``mfu`` divides trainable ``3 * model`` FLOPs by the step time and the GPU's dense
bf16 peak; ``mfu_incl_encoders`` adds ``encoder + tactile_encoder`` forward FLOPs.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import statistics
import time
from collections import defaultdict
from typing import Optional

import torch

# Dense bf16 tensor-core peak per GPU (TFLOP/s, no sparsity), matched against the
# CUDA device name. Override with training.step_timing.peak_tflops.
PEAK_BF16_TFLOPS = (
    ("H20", 148.0),
    ("H800", 989.0),
    ("H100", 989.0),
    ("H200", 989.0),
    ("A800", 312.0),
    ("A100", 312.0),
    ("L40S", 362.0),
    ("L20", 119.5),
    ("RTX 4090", 165.2),
)


def detect_peak_tflops(device_name: Optional[str] = None) -> Optional[float]:
    if device_name is None:
        if not torch.cuda.is_available():
            return None
        device_name = torch.cuda.get_device_name()
    for key, tflops in PEAK_BF16_TFLOPS:
        if key in device_name:
            return tflops
    return None


def batch_flop_signature(batch) -> str:
    """Cheap CPU-only signature identifying a microbatch's modality and tactile shape.

    Distinct signatures (e.g. ``video_only``, ``video_action``,
    ``video_action_tactile:tactile_intensity_v1:n5:224x224``) have different FLOP
    counts and are measured once each by :class:`StepTimer`.
    """
    samples = batch if isinstance(batch, (list, tuple)) else [batch]
    if not samples or not isinstance(samples[0], dict):
        return "default"
    modality = str(samples[0].get("training_modality", "video_action"))
    if "tactile" not in modality:
        return modality
    codec = str(samples[0].get("tactile_codec", "tactile_intensity_v1"))
    regions = {r for s in samples for r in (s.get("tactile_region_names") or ())}
    obs_sig = ""
    for s in samples:
        obs = s.get("tactile_observation_maps")
        if obs is not None:
            if torch.is_tensor(obs) and obs.ndim >= 3:
                obs_sig = f":{int(obs.shape[-3])}x{int(obs.shape[-2])}x{int(obs.shape[-1])}"
                break
            if isinstance(obs, (list, tuple)) and obs:
                first = obs[0]
                if torch.is_tensor(first) and first.ndim >= 3:
                    obs_sig = f":{int(first.shape[-3])}x{int(first.shape[-2])}x{int(first.shape[-1])}"
                    break
        enc = s.get("tactile_encoder_names")
        if enc:
            obs_sig = ":" + ",".join(sorted(set(enc)))
            break
    return f"{modality}:{codec}:n{len(regions)}{obs_sig}"


class StepTimer:
    def __init__(
        self,
        *,
        enabled: bool,
        summary_every: int = 50,
        samples_per_step: int = 0,
        output_path: Optional[str] = None,
        is_main: bool = True,
        mfu: bool = False,
        peak_tflops: Optional[float] = None,
        record_steps: int = 0,
        peak_per_step: bool = False,
        max_flop_keys: int = 32,
    ):
        self.enabled = bool(enabled)
        self.summary_every = int(summary_every)
        self.samples_per_step = int(samples_per_step)
        self.output_path = output_path
        self.is_main = is_main
        self.record_steps = int(record_steps)
        # Reset the allocator high-water mark each step, so peaks are per modality/step.
        self.peak_per_step = bool(peak_per_step)
        self.max_flop_keys = int(max_flop_keys)
        self._records = []
        self.mfu = self.enabled and bool(mfu)
        self.peak_tflops = float(peak_tflops) if peak_tflops else (detect_peak_tflops() if self.mfu else None)
        # Forward FLOPs per counted scope ("model", "encoder", "tactile_encoder") keyed by
        # modality/shape signature. ``forward_flops`` always mirrors the active/latest key.
        self.forward_flops: dict = {}
        self._flops_by_key: dict[str, dict[str, int]] = {}
        self._active_flop_key: str = "default"
        self._current_step_flops: dict[str, int] = {}
        self._pending_subtract: dict[str, int] = defaultdict(int)
        self._counting_done = False
        self._cuda = torch.cuda.is_available()
        self._pending: list = []
        self._window: dict = defaultdict(list)
        self._window_flop_samples: list[tuple[str, float, float, float, float]] = []
        self._step_t0 = None
        self._prev_step_t0 = None
        self._loop_end = None
        self._data_wait = 0.0
        self.last: dict = {}
        # Set by the trainer under training.torch_profile: stages emit stage/<name> ranges.
        self.annotate = False
        # Python GC pauses inside the step, whichever thread runs the collection (it holds the GIL).
        self._gc_t0 = None
        self._gc_pause = 0.0
        self._gc_gen2 = 0
        if self.enabled:
            gc.callbacks.append(self._on_gc)

    @classmethod
    def from_cfg(cls, cfg, **kw) -> "StepTimer":
        cfg = cfg or {}
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            summary_every=int(cfg.get("summary_every", 50)),
            mfu=bool(cfg.get("mfu", False)),
            peak_tflops=cfg.get("peak_tflops"),
            record_steps=int(cfg.get("record_steps", 0)),
            peak_per_step=bool(cfg.get("peak_per_step", False)),
            **kw,
        )

    # ------------------------------------------------------------------ FLOPs

    def set_step_flop_key(self, key: str) -> None:
        """Select the modality/shape FLOP cache bucket for the current step."""
        self._active_flop_key = str(key) if key else "default"

    @property
    def counting_flops(self) -> bool:
        """True during a step whose signature has not yet been FLOP-measured."""
        if not self.mfu:
            return False
        if self._active_flop_key in self._flops_by_key:
            return False
        if len(self._flops_by_key) >= self.max_flop_keys:
            return False
        return True

    @contextlib.contextmanager
    def count_flops(self, scope: str, *, subtract_from: Optional[str] = None):
        """Count FLOPs of the wrapped code once per signature under ``scope``.

        When nested inside an outer :meth:`count_flops` scope (e.g. a frozen tactile
        encoder executing inside ``model``), pass ``subtract_from="model"`` so the
        inner forward FLOPs are accounted once under ``scope`` and not multiplied
        by ``3 x`` inside ``model``.
        """
        if not self.counting_flops:
            yield
            return
        from torch.utils.flop_counter import FlopCounterMode

        counter = FlopCounterMode(display=False)
        with counter:
            yield
        raw = counter.get_total_flops()
        deducted = self._pending_subtract.pop(scope, 0)
        net = max(0, raw - deducted)
        self._current_step_flops[scope] = self._current_step_flops.get(scope, 0) + net
        if subtract_from is not None:
            self._pending_subtract[subtract_from] += raw

    def _flops_fields_for(self, flops: dict, iteration_s: Optional[float]) -> dict:
        model = flops.get("model")
        if model is None:
            return {}
        model_step = 3 * model  # forward + backward (2x forward)
        out = {"model_tflop_per_step": model_step / 1e12}
        encoder = flops.get("encoder")
        tactile_encoder = flops.get("tactile_encoder")
        total_enc = (encoder or 0) + (tactile_encoder or 0)
        if encoder is not None:
            out["encoder_tflop_per_step"] = encoder / 1e12
        if tactile_encoder is not None:
            out["tactile_encoder_tflop_per_step"] = tactile_encoder / 1e12
        if iteration_s and self.peak_tflops:
            out["model_tflops_per_sec"] = model_step / iteration_s / 1e12
            out["mfu"] = model_step / (iteration_s * self.peak_tflops * 1e12)
            if encoder is not None or tactile_encoder is not None:
                out["mfu_incl_encoders"] = (model_step + total_enc) / (iteration_s * self.peak_tflops * 1e12)
        return out

    def _flops_fields(self, iteration_s: Optional[float]) -> dict:
        if not self._window_flop_samples:
            return self._flops_fields_for(self.forward_flops, iteration_s)
        keys = {row[0] for row in self._window_flop_samples}
        if len(keys) == 1:
            key = next(iter(keys))
            return self._flops_fields_for(self._flops_by_key.get(key, self.forward_flops), iteration_s)
        # Mixed-modality window: compute exact step-weighted MFU across all steps in window.
        total_model = sum(r[1] for r in self._window_flop_samples)
        total_enc = sum(r[2] for r in self._window_flop_samples)
        total_tac = sum(r[3] for r in self._window_flop_samples)
        total_time = sum(r[4] for r in self._window_flop_samples)
        n = len(self._window_flop_samples)
        out = {"model_tflop_per_step": (total_model / n) / 1e12}
        if total_enc > 0:
            out["encoder_tflop_per_step"] = (total_enc / n) / 1e12
        if total_tac > 0:
            out["tactile_encoder_tflop_per_step"] = (total_tac / n) / 1e12
        if total_time > 0 and self.peak_tflops:
            out["model_tflops_per_sec"] = total_model / total_time / 1e12
            out["mfu"] = total_model / (total_time * self.peak_tflops * 1e12)
            if total_enc > 0 or total_tac > 0:
                out["mfu_incl_encoders"] = (total_model + total_enc + total_tac) / (total_time * self.peak_tflops * 1e12)
        return out

    def _mfu_by_key(self) -> dict:
        if not self._window_flop_samples or not self.peak_tflops:
            return {}
        grouped = defaultdict(list)
        for key, m_f, e_f, t_f, dt in self._window_flop_samples:
            if dt > 0:
                grouped[key].append((m_f, e_f, t_f, dt))
        out = {}
        for key, rows in sorted(grouped.items()):
            tot_m = sum(r[0] for r in rows)
            tot_e = sum(r[1] for r in rows)
            tot_t = sum(r[2] for r in rows)
            tot_dt = sum(r[3] for r in rows)
            n = len(rows)
            entry = {
                "steps": n,
                "mean_step_s": tot_dt / n,
                "model_tflop": (tot_m / n) / 1e12,
                "mfu": tot_m / (tot_dt * self.peak_tflops * 1e12),
                "mfu_incl_encoders": (tot_m + tot_e + tot_t) / (tot_dt * self.peak_tflops * 1e12),
            }
            if tot_e > 0:
                entry["encoder_tflop"] = (tot_e / n) / 1e12
            if tot_t > 0:
                entry["tactile_encoder_tflop"] = (tot_t / n) / 1e12
            out[key] = entry
        return out

    # ------------------------------------------------------------------ recording

    @contextlib.contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        start = end = None
        if self._cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        t0 = time.perf_counter()
        try:
            if self.annotate:
                with torch.profiler.record_function(f"stage/{name}"):
                    yield
            else:
                yield
        finally:
            t1 = time.perf_counter()
            if end is not None:
                end.record()
            self._pending.append((name, t1 - t0, start, end))

    def wrap(self, obj, method: str, name: str) -> None:
        """Time every call of ``obj.<method>`` as stage ``name`` (instance-level patch)."""
        if not self.enabled:
            return
        fn = getattr(obj, method)

        def timed(*args, **kwargs):
            with self.stage(name):
                return fn(*args, **kwargs)

        setattr(obj, method, timed)

    def _on_gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t0 = time.perf_counter()
        elif self._gc_t0 is not None:
            self._gc_pause += time.perf_counter() - self._gc_t0
            self._gc_gen2 += info["generation"] == 2
            self._gc_t0 = None

    def begin_step(self) -> None:
        if not self.enabled:
            return
        self._gc_pause, self._gc_gen2 = 0.0, 0
        self._current_step_flops.clear()
        self._pending_subtract.clear()
        if self.peak_per_step and self._cuda:
            torch.cuda.reset_peak_memory_stats()
        now = time.perf_counter()
        self._data_wait = 0.0 if self._loop_end is None else now - self._loop_end
        self._prev_step_t0, self._step_t0 = self._step_t0, now

    def end_step(self) -> dict:
        """Resolve this step's stages into ``{name_cpu_s, name_gpu_s}`` (summed per name)."""
        if not self.enabled:
            return {}
        out = {"data_wait_cpu_s": self._data_wait, "step_cpu_s": time.perf_counter() - self._step_t0,
               "gc_pause_cpu_s": self._gc_pause, "gc_gen2_count": self._gc_gen2}
        if self._prev_step_t0 is not None:
            out["iteration_cpu_s"] = self._step_t0 - self._prev_step_t0
        if self._pending and self._pending[-1][3] is not None:
            self._pending[-1][3].synchronize()
        for name, cpu_s, start, end in self._pending:
            out[f"{name}_cpu_s"] = out.get(f"{name}_cpu_s", 0.0) + cpu_s
            if start is not None:
                out[f"{name}_gpu_s"] = out.get(f"{name}_gpu_s", 0.0) + start.elapsed_time(end) / 1000.0
        self._pending.clear()
        if self._cuda:
            # Allocator high-water mark since start (GiB); a running max unless peak_per_step.
            out["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / (1 << 30)
            out["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / (1 << 30)
        if self._current_step_flops:
            self._flops_by_key[self._active_flop_key] = dict(self._current_step_flops)
            self.forward_flops = self._flops_by_key[self._active_flop_key]
            self._current_step_flops.clear()
            self._pending_subtract.clear()
            self._counting_done = True
        flops = self._flops_by_key.get(self._active_flop_key)
        if flops and "model" in flops:
            step_dt = out.get("iteration_cpu_s") or out["step_cpu_s"]
            m_step = 3 * flops["model"]
            e_fwd = flops.get("encoder", 0)
            t_fwd = flops.get("tactile_encoder", 0)
            self._window_flop_samples.append((self._active_flop_key, m_step, e_fwd, t_fwd, step_dt))
            if self.peak_tflops and step_dt > 0:
                out["step_mfu"] = m_step / (step_dt * self.peak_tflops * 1e12)
                out["step_mfu_incl_encoders"] = (m_step + e_fwd + t_fwd) / (step_dt * self.peak_tflops * 1e12)
                out["step_model_tflop"] = m_step / 1e12
                if t_fwd > 0:
                    out["step_tactile_encoder_tflop"] = t_fwd / 1e12
        for k, v in out.items():
            if isinstance(v, (int, float)):
                self._window[k].append(v)
        if flops:
            out["flop_key"] = self._active_flop_key
        self.last = out
        return out

    def finish_iteration(self) -> None:
        if self.enabled:
            self._loop_end = time.perf_counter()

    def record_step(self, step: int, metrics: dict) -> None:
        """Bounded local traces retain loader tails without another collective."""
        if not self.enabled or not self.output_path or not 0 < step <= self.record_steps:
            return
        self._records.append({"step": step, **self.last, "samples": {
            key: value for key, value in metrics.items() if key.startswith("samples_") and value}})
        if step % max(self.summary_every, 1) == 0 or step == self.record_steps:
            rank = int(os.environ.get("RANK", "0"))
            path = os.path.join(self.output_path, f"step_trace_rank{rank}.jsonl")
            with open(path, "a") as handle:
                handle.writelines(json.dumps(row) + "\n" for row in self._records)
            self._records.clear()

    # ------------------------------------------------------------------ summary

    def maybe_summarize(self, global_step: int) -> Optional[dict]:
        """Collective on all ranks every ``summary_every`` steps; rank 0 logs the result."""
        if not self.enabled or self.summary_every <= 0 or global_step % self.summary_every != 0:
            return None
        local = {k: statistics.median(v) for k, v in self._window.items() if v}
        local.update(self._flops_fields(local.get("iteration_cpu_s")))
        mfu_by_key = self._mfu_by_key()
        n = len(self._window.get("step_cpu_s", []))
        self._window.clear()
        self._window_flop_samples.clear()
        gathered = [local]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, local)
        keys = sorted(set().union(*gathered))
        stages = {
            k: {
                "median_of_ranks": statistics.median([g[k] for g in gathered if k in g]),
                "rank_max": max(g[k] for g in gathered if k in g),
            }
            for k in keys
        }
        summary = {"step": global_step, "window_steps": n, "ranks": len(gathered), "stages": stages}
        it = stages.get("iteration_cpu_s")
        if it and self.samples_per_step:
            summary["samples_per_sec"] = self.samples_per_step / it["median_of_ranks"]
        if "mfu" in stages:
            summary["mfu"] = stages["mfu"]["median_of_ranks"]
            summary["peak_tflops"] = self.peak_tflops
        if "mfu_incl_encoders" in stages:
            summary["mfu_incl_encoders"] = stages["mfu_incl_encoders"]["median_of_ranks"]
        if mfu_by_key:
            summary["mfu_by_key"] = mfu_by_key
        if self.is_main:
            line = json.dumps(summary)
            print("STEP_TIMING " + line, flush=True)
            if self.output_path:
                with open(os.path.join(self.output_path, "step_timing.jsonl"), "a") as f:
                    f.write(line + "\n")
        return summary
