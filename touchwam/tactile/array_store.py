"""Tactile windows from the encoder-format arrays of ``scripts/data/export_tactile.py``.

Two forms (the unified tactile encoder's inputs, ``touchwam/tactile_encoder``):

``tactile_pressure_arrays_v1``  pads of taxels; every region is a ``rows x columns`` pad placed in the
    top-left corner of the 16 x 16 pressure canvas, its spatial ROI marking the taxels.  One channel
    (normal response; raw readings become v / (v + scale), or are already in [0, 1]) -> codec
    ``tactile_intensity_v1``; three channels (normal, tangential along rows / columns stored as
    0.5 + v / 2) -> codec ``tactile_contact3_v1``.
``tactile_point_arrays_v1``  one force per region, the encoder's six element channels (normal in
    [0, 1], the rest signed in [-1, 1]) -> codec ``tactile_points_v1``, observation ``[T, N, 6, 1, 1]``.

A shard holds the rows of one raw bucket in episode order (``episodes`` lists the raw episode of
every block) on the dataset row clock; the shard is bound to the bucket's ``meta/info.json``
sha256.  History is causal (the latest row at or before each offset), the future is the nearest
row, both inside the legal segment; rows marked unmeasured stay invalid (never a measured zero).
The 32 px ``tactile_maps`` are the normal channel at the map size (raw-map targets).
"""
from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .intensity_store import FUTURE_TIMES, HISTORY_TIMES, INTENSITY_CODEC, _time_grid, context_times
from .registry import REGION_NAMES

CANVAS = 16
from .regions import CONTACT3_CODEC, POINT_CHANNELS, POINTS_CODEC  # noqa: E402
NO_SHEAR = 0.5


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@functools.lru_cache(maxsize=8)
def _manifest(path: str):
    return json.loads(Path(path).read_text())


class ArrayTactileStore:
    def __init__(self, root, bucket, raw_bucket, *, size=32, history_times=HISTORY_TIMES, future_times=FUTURE_TIMES,
                 encoder_name=None, future_observations=False, future_context=False):
        self.root = Path(root)
        self.path = self.root / "manifest.json"
        self.meta = _manifest(str(self.path))
        self.digest = _sha256(self.path)
        self.schema = self.meta["schema"]
        if self.schema not in ("tactile_pressure_arrays_v1", "tactile_point_arrays_v1"):
            raise ValueError(f"{self.path}: unknown tactile array schema {self.schema!r}")
        shard = [s for s in self.meta["shards"] if s["bucket"] == str(bucket)]
        if len(shard) != 1:
            raise ValueError(f"{self.path}: {len(shard)} shards for bucket {bucket}")
        self.shard = shard[0]
        if self.shard["info_sha256"] != _sha256(Path(raw_bucket) / "meta/info.json"):
            raise ValueError(f"{self.path}: shard {bucket} was exported from another meta/info.json than {raw_bucket}")
        self.fps = float(self.shard["fps"])
        ends = np.load(self.root / self.shard["ends"], allow_pickle=False)
        starts = np.concatenate([[0], ends[:-1]])
        self.episodes = {str(int(e)): (int(s), int(t)) for e, s, t in zip(self.shard["episodes"], starts, ends)}
        self.history_times = _time_grid(history_times, future=False)
        self.future_times = _time_grid(future_times, future=True)
        self.size = int(size)
        self.future_observations = bool(future_observations)
        # future_context: see intensity_store.context_times (streaming targets of latent prediction).
        self.future_context = bool(future_context)
        if self.future_context and not self.future_observations:
            raise ValueError("future_context requires future_observations")
        self.sensor = self.meta["sensor"]
        self.encoder_name = encoder_name or self.sensor
        if self.schema == "tactile_pressure_arrays_v1":
            self.channels = int(self.meta.get("channels", 1))
            self.scale = self.meta.get("scale")
            self.layout = []
            offset = 0
            for pad in self.meta["pads"]:
                h, w = pad["shape"]
                if h > CANVAS or w > CANVAS:
                    raise ValueError(f"{pad['region']}: {h}x{w} pad exceeds the {CANVAS}x{CANVAS} canvas")
                self.layout.append((pad["region"], h, w, offset))
                offset += h * w
            self.elements = offset
            self.names = [r for r, *_ in self.layout]
            self.codec = INTENSITY_CODEC if self.channels == 1 else CONTACT3_CODEC
            self.observation_hw = (CANVAS, CANVAS)
            self.spatial = np.zeros((len(self.layout), 1, CANVAS, CANVAS), dtype=bool)
            for i, (_, h, w, _) in enumerate(self.layout):
                self.spatial[i, 0, :h, :w] = True
        else:
            self.names = list(self.meta["regions"])
            self.measured = np.asarray(self.meta["measured"], dtype=bool)
            # The model declares measured channels per sensor (configs/model: points sensors), so every
            # region of a point store has to measure the same channels, the normal among them.
            if self.measured.shape != (len(self.names), POINT_CHANNELS) or not (self.measured == self.measured[:1]).all() \
                    or not self.measured[0, 0]:
                raise ValueError(f"{self.path}: point regions must share one measured row of {POINT_CHANNELS} channels, normal first")
            self.codec = POINTS_CODEC
            self.observation_hw = (1, 1)
            self.spatial = np.ones((len(self.names), 1, 1, 1), dtype=bool)
        if set(self.names) - set(REGION_NAMES) or len(set(self.names)) != len(self.names):
            raise ValueError(f"{self.path}: regions must be unique registry names")
        self.observation_shape = self.observation_hw
        self._values = self._valid = None

    def _arrays(self):
        if self._values is None:  # opened lazily: one memory map per worker
            self._values = np.load(self.root / self.shard["values"], mmap_mode="r", allow_pickle=False)
            self._valid = np.load(self.root / self.shard["valid"], mmap_mode="r", allow_pickle=False)
        return self._values, self._valid

    def _maps(self, rows, enabled):
        """Observation maps [T,N,C,H,W] (float32) and per-region validity [T,N] of the given rows."""
        values, valid = self._arrays()
        n = len(self.names)
        x = np.asarray(values[rows], dtype=np.float32)
        ok = np.asarray(valid[rows], dtype=bool) & enabled[:, None]
        if self.codec == POINTS_CODEC:
            good = ok & np.isfinite(x).all(-1)
            x = np.where(good[..., None], x, 0.0)
            return x[:, :, :, None, None], good
        maps = np.zeros((len(rows), n, self.channels, CANVAS, CANVAS), np.float32)
        if self.channels == 3:
            maps[:, :, 1:] = NO_SHEAR
        good = np.zeros((len(rows), n), bool)
        for i, (_, h, w, off) in enumerate(self.layout):
            pad = x[:, off:off + h * w]
            g = ok[:, i] & np.isfinite(pad.reshape(len(rows), -1)).all(-1)
            if self.channels == 3:
                pad = np.where(g[:, None, None], pad, 0).reshape(-1, h, w, 3).transpose(0, 3, 1, 2)
                maps[:, i, 0, :h, :w] = pad[:, 0].clip(0, 1)
                maps[:, i, 1:, :h, :w] = NO_SHEAR + pad[:, 1:].clip(-1, 1) / 2
            else:
                v = np.maximum(np.where(g[:, None], pad, 0), 0)
                v = v / (v + self.scale) if self.scale else v.clip(max=1)
                maps[:, i, 0, :h, :w] = v.reshape(-1, h, w)
            good[:, i] = g
        return maps, good

    def window(self, episode, reference_time, *, segment_start_s=None, segment_end_s=None):
        first, last = self.episodes[str(int(episode))]
        length = last - first
        start = 0.0 if segment_start_s is None else max(0.0, segment_start_s)
        end = (length - 1) / self.fps if segment_end_s is None else min((length - 1) / self.fps, segment_end_s)
        if not np.isfinite(reference_time) or not start - 1e-7 <= reference_time <= end + 1e-7:
            raise ValueError("Tactile reference outside the episode segment")

        def gather(offsets, future):
            target = reference_time + offsets
            pos = np.rint(target * self.fps) if future else np.floor(target * self.fps + 1e-6)
            pos = pos.astype(np.int64)
            enabled = (pos >= round(start * self.fps)) & (pos <= round(end * self.fps)) & (pos >= 0) & (pos < length)
            if future:
                enabled &= pos / self.fps > reference_time + 1e-8
            rows = first + pos.clip(0, length - 1)
            maps, good = self._maps(rows, enabled)
            times = np.where(good, (pos / self.fps - reference_time)[:, None], np.nan)
            return torch.from_numpy(maps), torch.from_numpy(good), torch.from_numpy(times)

        history, hv, ht = gather(self.history_times, False)
        future, fv, ft = gather(self.future_times, True)
        n = len(self.names)
        spatial = torch.from_numpy(self.spatial.copy())
        if self.codec == POINTS_CODEC:
            def targets(x):
                return x[:, :, :1].expand(-1, -1, 1, self.size, self.size).contiguous()
            map_roi = torch.ones((n, 1, self.size, self.size), dtype=torch.bool)
        else:
            support = F.interpolate(spatial.float(), (self.size, self.size), mode="area")

            def targets(x):
                y = F.interpolate(x[:, :, :1].flatten(0, 1), (self.size, self.size), mode="area")
                y = y.reshape(len(x), n, 1, self.size, self.size)
                return torch.where(support > 0, y / support.clamp_min(1e-12), 0)
            map_roi = support > 0
        extra = dict(future_tactile_observation_maps=future) if self.future_observations else {}
        if self.future_context:
            clips, cv, _ = gather(context_times(self.future_times, self.history_times), False)
            fv = fv & cv.reshape(len(self.future_times), -1, n)[:, -1]
            extra = dict(future_tactile_observation_maps=clips, future_tactile_context_valid=cv)
        return dict(**extra, tactile_maps=targets(history), tactile_valid=hv, future_tactile_maps=targets(future),
                    future_tactile_valid=fv, tactile_observation_maps=history, tactile_observation_shape=self.observation_hw,
                    tactile_observation_spatial_valid=spatial, tactile_spatial_valid=map_roi,
                    tactile_region_names=list(self.names), tactile_sensor_names=[self.sensor] * n,
                    tactile_encoder_names=[self.encoder_name] * n, tactile_layout_present=torch.ones(n, dtype=torch.bool),
                    tactile_query_mask=torch.ones((len(self.future_times), n), dtype=torch.bool),
                    tactile_codec=self.codec, tactile_history_times_s=torch.tensor(self.history_times, dtype=torch.float32),
                    future_tactile_times_s=torch.tensor(self.future_times, dtype=torch.float32),
                    tactile_history_source_times_s=ht, future_tactile_source_times_s=ft, tactile_native_fps=self.fps)
