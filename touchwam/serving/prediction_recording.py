"""Bounded asynchronous capture of exact regional TouchWAM predictions.

One HDF5 file per episode/attempt. No video decoder or second model sample
runs in the control loop. A failed writer is an error, never a silent gap.
"""
from __future__ import annotations

import io
import json
import math
import queue
import re
import threading
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

SCHEMA = "touchwam-regional-predictions-v1"


def pack_latents(value):
    import torch

    value = value.detach().cpu().contiguous()
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite generated video latents")
    if value.dtype == torch.bfloat16:
        return value.view(torch.uint16).numpy().copy(), "bfloat16"
    if value.dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Unsupported latent dtype {value.dtype}")
    return value.numpy().copy(), str(value.dtype).removeprefix("torch.")


def unpack_latents(array, dtype):
    import torch

    tensor = torch.from_numpy(np.array(array, copy=True))
    if dtype == "bfloat16":
        if tensor.dtype != torch.uint16:
            raise ValueError("BF16 latent storage must contain uint16 bit patterns")
        return tensor.view(torch.bfloat16)
    if dtype not in ("float16", "float32") or str(tensor.dtype) != "torch." + dtype:
        raise ValueError("Latent dtype does not match storage")
    return tensor


class PredictionRecorder:
    def __init__(self, root, *, checkpoint, region_names, fps=20, video_stride=4,
                 inference_horizon=16, observation_stride=2, queue_size=8):
        if (not math.isfinite(fps) or fps <= 0 or video_stride <= 0
                or inference_horizon <= 0 or type(observation_stride) is not int
                or observation_stride < 1 or queue_size < 1):
            raise ValueError("Expected a positive capture rate, horizon, observation stride and queue size")
        self.root = Path(root).expanduser().resolve()
        self.metadata = dict(schema=SCHEMA, checkpoint=checkpoint, region_names=list(region_names),
                             control_fps=float(fps), video_stride=int(video_stride),
                             inference_horizon=int(inference_horizon), observation_stride=observation_stride,
                             tactile_codec="tactile_intensity_v1",
                             tactile_units="normalized simulated intensity [0,1]; not force or contact probability",
                             observation_rgb_encoding="JPEG quality 90 for display only; policy pixels unchanged",
                             video_decode="offline_from_exact_generated_latents",
                             reference="actual closed-loop observations; after execution horizon the policy replans")
        self.stride = observation_stride
        self.queue = queue.Queue(maxsize=queue_size)
        self.error = None
        self.closed = False
        self.stats = dict(observations=0, predictions=0, enqueue_wait_seconds=0., writer_seconds=0.)
        self.thread = threading.Thread(target=self._worker, name="prediction-writer", daemon=True)
        self.thread.start()

    def context(self, observation):
        context = observation.get("prediction_context")
        if context is None:
            return None
        if not isinstance(context, dict):
            raise ValueError("prediction_context must be a mapping")
        for field in ("group", "task", "attempt"):
            value = context.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
                raise ValueError(f"Invalid prediction context {field}")
        for field in ("episode", "control_step"):
            value = context.get(field)
            if type(value) is not int or value < (1 if field == "episode" else 0):
                raise ValueError(f"Invalid prediction context {field}")
        timestamp = context.get("timestamp_s")
        if (not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp)
                or not math.isclose(timestamp, context["control_step"] / self.metadata["control_fps"], abs_tol=1e-6)):
            raise ValueError("Prediction timestamps must match the control step")
        return dict(context)

    def _check(self):
        if self.error is not None:
            raise RuntimeError(f"Prediction writer failed: {self.error}") from self.error
        if self.closed:
            raise RuntimeError("Prediction recorder is closed")

    def _put(self, event):
        self._check()
        start = time.perf_counter()
        while True:
            try:
                self.queue.put(event, timeout=.1)
                break
            except queue.Full:
                self._check()
        self.stats["enqueue_wait_seconds"] += time.perf_counter() - start
        self._check()

    @staticmethod
    def _array(value, dtype=None, *, allow_nan=False):
        value = np.array(value, dtype=dtype, copy=True)
        if np.issubdtype(value.dtype, np.floating):
            # A contract marks a slot without a valid anchor (an arm the robot lacks) as NaN; infinities
            # are always a fault.
            bad = np.isinf(value) if allow_nan else ~np.isfinite(value)
            if bad.any():
                raise ValueError("Nonfinite prediction recording values")
        return value

    def observe(self, observation):
        context = self.context(observation)
        if context is None:
            return
        self._check()
        if context["control_step"] % self.stride:
            return
        if observation.get("tactile_codec") != "tactile_intensity_v1":
            raise ValueError("This recorder requires regional intensity tactile inputs")
        arrays = dict(image=self._array(observation["image"], np.uint8),
                      tactile_maps=self._array(observation["tactile_maps"][-1], np.float32),
                      tactile_valid=self._array(observation["tactile_valid"][-1], bool),
                      tactile_region_ids=self._array(observation["tactile_region_ids"], np.int64))
        self._put(("observation", context, arrays, observation.get("prompt", "")))

    def prediction(self, observation, result):
        context = self.context(observation)
        if context is None:
            return
        if result.get("tactile_prediction_kind") != "generated" or result.get("tactile_codec") != "tactile_intensity_v1":
            raise ValueError("Expected generated regional intensity predictions")
        latents, dtype = pack_latents(result["video_latents"])
        arrays = dict(video_latents=latents,
                      video_offsets=np.arange(result["video_num_frames"], dtype=np.int64) * self.metadata["video_stride"])
        contract_sha = result.get("contract_sha")
        arrays["actions"] = self._array(result["actions"], allow_nan=contract_sha is not None)
        for key in ("future_tactile_maps", "future_tactile_valid", "future_tactile_offsets",
                    "tactile_region_ids", "tactile_spatial_valid", "tactile_history_available"):
            arrays[key] = self._array(result[key])
        # Action-contract provenance: the chunk in the model's representation, its composed absolute
        # actions and the anchor state they were composed against (once, at chunk creation).
        for key in ("actions_model", "actions_abs", "anchor_raw", "actions_normalized"):
            if result.get(key) is not None:
                arrays[key] = self._array(result[key], np.float64 if key != "actions_normalized" else None,
                                          allow_nan=True)
        if arrays["future_tactile_maps"].ndim != 5 or arrays["future_tactile_maps"].shape[2:] != (1, 32, 32):
            raise ValueError("Expected [future, region, 1, 32, 32] intensity predictions")
        if np.any(arrays["future_tactile_offsets"] % self.stride):
            raise ValueError("Future tactile offsets must align with captured observations")
        self._put(("prediction", context, arrays, dict(latent_dtype=dtype, contract_sha=contract_sha,
                   region_names=list(result["tactile_region_names"]))))

    def flush(self):
        event = threading.Event()
        self._put(("flush", event))
        while not event.wait(.1):
            self._check()
        self._check()
        return dict(self.stats, decode="deferred_offline")

    def close(self):
        if self.closed:
            return
        try:
            self.flush()
            self._put(("stop",))
            self.thread.join(timeout=30)
            if self.thread.is_alive():
                raise RuntimeError("Prediction writer did not stop")
        finally:
            self.closed = True

    def _worker(self):
        handle = None
        active = None
        partial = final = None

        def seal():
            nonlocal handle, active
            if handle is not None:
                handle.attrs["sealed"] = True
                handle.flush()
                handle.close()
                handle = None
                partial.replace(final)
                active = None

        try:
            while True:
                item = self.queue.get()
                start = time.perf_counter()
                try:
                    kind = item[0]
                    if kind == "stop":
                        seal()
                        return
                    if kind == "flush":
                        seal()
                        item[1].set()
                        continue
                    _, context, arrays, extra = item
                    identity = tuple(context[k] for k in ("group", "task", "episode", "attempt"))
                    if identity != active:
                        seal()
                        group, task, episode, attempt = identity
                        directory = self.root / group / task / f"episode_{episode:04d}" / attempt
                        directory.mkdir(parents=True, exist_ok=True)
                        final, partial = directory / "records.h5", directory / "records.partial.h5"
                        if final.exists() or partial.exists():
                            raise FileExistsError(f"Refusing to overwrite prediction records: {directory}")
                        handle = h5py.File(partial, "x")
                        meta = dict(self.metadata, group=group, task=task, episode=episode, attempt=attempt)
                        handle.attrs["metadata"] = json.dumps(meta)
                        handle.attrs["sealed"] = False
                        active = identity
                    subgroup = "observations" if kind == "observation" else "predictions"
                    target = handle.create_group(f"{subgroup}/{context['control_step']:06d}")
                    target.attrs["timestamp_s"] = context["timestamp_s"]
                    if kind == "observation":
                        buffer = io.BytesIO()
                        Image.fromarray(arrays.pop("image")).save(buffer, format="JPEG", quality=90)
                        target.create_dataset("image_jpeg", data=np.frombuffer(buffer.getvalue(), dtype=np.uint8))
                        handle.attrs["prompt"] = extra
                    else:
                        target.attrs["latent_dtype"] = extra["latent_dtype"]
                        target.attrs["region_names"] = json.dumps(extra["region_names"])
                        if extra.get("contract_sha") is not None:
                            target.attrs["contract_sha"] = extra["contract_sha"]
                    for name, array in arrays.items():
                        target.create_dataset(name, data=array, compression="gzip", compression_opts=1, shuffle=True)
                    self.stats["observations" if kind == "observation" else "predictions"] += 1
                finally:
                    self.stats["writer_seconds"] += time.perf_counter() - start
                    self.queue.task_done()
        except BaseException as exc:
            self.error = exc
        finally:
            if handle is not None:
                handle.close()  # Keep a partial file distinguishable from sealed capture.
