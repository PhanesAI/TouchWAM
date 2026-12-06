"""Inline (zero-preprocessing) tactile stores reading directly from published LeRobot buckets.

These stores match the exact sample contract of :class:`touchwam.tactile.intensity_store.IntensityStore`
(for Sharpa 2x5 deform videos) and :class:`touchwam.tactile.array_store.ArrayTactileStore` (for Wuji
3-axis fingertip point arrays), without requiring offline sidecar generation.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from touchwam.tactile.array_store import POINT_CHANNELS, POINTS_CODEC
from touchwam.tactile.intensity_store import (
    FUTURE_TIMES,
    HISTORY_TIMES,
    INTENSITY_CODEC,
    context_times,
)
from touchwam.tactile.sharpa_extract import split_mosaic
from touchwam.tactile.sharpa_video_history import KEY as SHARPA_KEY, REGIONS as SHARPA_REGIONS, decode_gray_frames

_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
WUJI_REGIONS = [f"{side}.{finger}.tip" for side in ("right", "left") for finger in _FINGERS]
WUJI_SCALE = 4.0
WUJI_COLS = (
    "observation.native.right_tactile_data_fingertips",
    "observation.native.right_tactile_data_fingertips.valid",
    "observation.native.left_tactile_data_fingertips",
    "observation.native.left_tactile_data_fingertips.valid",
)


def _fixed_array(column, shape: tuple[int, ...]) -> np.ndarray:
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    while pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type) or pa.types.is_large_list(arr.type):
        arr = arr.flatten()
    return arr.to_numpy(zero_copy_only=False).reshape(len(column), *shape)


def _flag_array(column) -> np.ndarray:
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    return np.asarray(arr.to_numpy(zero_copy_only=False)).reshape(len(column), -1)[:, 0].astype(bool)


class SharpaInlineStore:
    """Read Sharpa 2x5 deform tactile windows directly from ``videos/observation.images.tactile_deform``."""

    def __init__(
        self,
        bucket_dir: str | Path,
        *,
        eps_df: Optional[pd.DataFrame] = None,
        size: int = 32,
        observation_size: Optional[int] = 224,
        encoder_name: str = "SharpaWave",
        history_times=HISTORY_TIMES,
        future_times=FUTURE_TIMES,
        max_age: Optional[float] = None,
        future_tolerance: Optional[float] = None,
        future_observations: bool = False,
        future_context: bool = False,
    ):
        self.root = Path(bucket_dir).resolve(strict=True)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps = float(self.info["fps"])
        feat = (self.info.get("features") or {}).get(SHARPA_KEY)
        if not feat or feat.get("dtype") != "video" or feat.get("shape") != [480, 1200, 3]:
            raise ValueError(f"{self.root}: missing compatible {SHARPA_KEY} [480, 1200, 3] video feature")
        if not np.isclose(self.fps, 30.0, atol=1e-6, rtol=0):
            raise ValueError(f"{self.root}: Sharpa deform inline reader requires 30 Hz, got {self.fps}")
        self.size = int(size)
        self.observation_hw = None if observation_size is None else (int(observation_size), int(observation_size))
        self.observation_shape = self.observation_hw
        self.names = list(SHARPA_REGIONS)
        self.sensor_names = ["sharpa_real"] * len(self.names)
        self.encoder_names = [str(encoder_name)] * len(self.names)
        self.codec = INTENSITY_CODEC
        self.history_times = np.asarray(history_times, dtype=np.float64)
        self.future_times = np.asarray(future_times, dtype=np.float64)
        self.max_age = float(1.5 / self.fps if max_age is None else max_age)
        self.future_tolerance = float(0.51 / self.fps if future_tolerance is None else future_tolerance)
        self.future_observations = bool(future_observations)
        self.future_context = bool(future_context)
        if self.future_context and self.observation_hw is None:
            raise ValueError("future_context requires observation_size")
        self._resolved: Optional[dict[str, tuple[Path, int, int]]] = None
        if eps_df is not None:
            uniq = eps_df.drop_duplicates("episode_index").sort_values("episode_index")
            self.episodes = {str(int(r.episode_index)): {"frames": int(r.length)} for r in uniq.itertuples(index=False)}
        else:
            self._ensure_resolved()
            self.episodes = {k: {"frames": v[2]} for k, v in self._resolved.items()}

    def _ensure_resolved(self) -> dict[str, tuple[Path, int, int]]:
        if self._resolved is not None:
            return self._resolved
        from touchwam.data.snapshot.sidecar import raw_episodes

        vfiles = sorted(glob.glob(str(self.root / f"videos/{SHARPA_KEY}/chunk-*/file-*.mp4")))
        total_frames = int(self.info.get("total_frames", -1))
        # Fast path when all episodes are present in a single tactile video file (0..N-1 contiguous).
        if (
            not (self.root / "meta/episodes").is_dir()
            and len(vfiles) == 1
            and getattr(self, "episodes", None)
        ):
            ep_ids = sorted(int(k) for k in self.episodes)
            lengths = [int(self.episodes[str(e)]["frames"]) for e in ep_ids]
            if ep_ids == list(range(len(ep_ids))) and sum(lengths) == total_frames:
                vpath = Path(vfiles[0])
                offset = 0
                resolved = {}
                for e, n in zip(ep_ids, lengths):
                    resolved[str(e)] = (vpath, offset, n)
                    offset += n
                self._resolved = resolved
                return resolved

        raw = raw_episodes(self.root)
        chunk_col = f"videos/{SHARPA_KEY}/chunk_index"
        file_col = f"videos/{SHARPA_KEY}/file_index"
        ts_col = f"videos/{SHARPA_KEY}/from_timestamp"
        if any(c not in raw.columns for c in (chunk_col, file_col, ts_col)):
            raise ValueError(f"{self.root}: cannot determine video offsets for {SHARPA_KEY}")
        resolved = {}
        video_tpl = self.info["video_path"]
        for i in range(len(raw)):
            ep_idx = int(raw["episode_index"].iloc[i])
            length = int(raw["length"].iloc[i])
            chunk_idx = int(raw[chunk_col].iloc[i])
            file_idx = int(raw[file_col].iloc[i])
            start = round(float(raw[ts_col].iloc[i]) * self.fps)
            vpath = self.root / video_tpl.format(video_key=SHARPA_KEY, chunk_index=chunk_idx, file_index=file_idx)
            resolved[str(ep_idx)] = (vpath, start, length)
        self._resolved = resolved
        return resolved

    def window(self, episode, reference_time, *, segment_start_s=None, segment_end_s=None):
        import cv2

        resolved = self._ensure_resolved()
        vpath, ep_start, length = resolved[str(int(episode))]
        times = np.arange(length, dtype=np.float64) / self.fps
        if not np.isfinite(reference_time):
            raise ValueError("Nonfinite window reference time")
        start = float(times[0]) if segment_start_s is None else max(float(times[0]), float(segment_start_s))
        end = float(times[-1]) if segment_end_s is None else min(float(times[-1]), float(segment_end_s))
        if not start - 1e-8 <= reference_time <= end + 1e-8:
            raise ValueError("Reference outside episode/segment")

        ht = reference_time + self.history_times
        hi = np.searchsorted(times, ht + 1e-8, side="right") - 1
        hc = hi.clip(0, len(times) - 1)
        hv = ((hi >= 0) & (times[hc] >= start - 1e-8) & (times[hc] <= ht + 1e-8)
              & (ht - times[hc] <= self.max_age + 1e-8))

        ft = reference_time + self.future_times
        right = np.searchsorted(times, ft).clip(0, len(times) - 1)
        left = (right - 1).clip(0)
        fi = np.where(np.abs(times[left] - ft) <= np.abs(times[right] - ft), left, right)
        fv = ((times[fi] > reference_time + 1e-8) & (times[fi] <= end + 1e-8)
              & (np.abs(times[fi] - ft) <= self.future_tolerance + 1e-8)
              & (ft <= end + 1e-8))

        fo, fo_time = fi, fv
        if self.observation_hw is not None and self.future_context:
            ct = reference_time + context_times(self.future_times, self.history_times)
            ci = np.searchsorted(times, ct + 1e-8, side="right") - 1
            fo = ci.clip(0, len(times) - 1)
            fo_time = ((ci >= 0) & (times[fo] >= start - 1e-8) & (times[fo] <= ct + 1e-8)
                       & (ct - times[fo] <= self.max_age + 1e-8) & (ct <= end + 1e-8))

        needed_rows = set(hc[hv].tolist()) | set(fi[fv].tolist())
        if self.observation_hw is not None and (self.future_observations or self.future_context):
            needed_rows |= set(fo[fo_time].tolist())
        requested_video_frames = [ep_start + r for r in sorted(needed_rows)]
        decoded = decode_gray_frames(vpath, requested_video_frames, self.fps)

        n = len(self.names)

        def build_maps(rows: np.ndarray, time_valid: np.ndarray):
            out = np.zeros((len(rows), n, 1, self.size, self.size), dtype=np.float32)
            enabled = np.repeat(time_valid[:, None], n, axis=1)
            for i, r in enumerate(rows):
                if not time_valid[i]:
                    continue
                tiles = split_mosaic(decoded[ep_start + int(r)], tile_size=self.size)
                out[i, :, 0] = tiles.astype(np.float32) / 255.0
            return torch.from_numpy(out), torch.from_numpy(enabled)

        def build_obs(rows: np.ndarray, time_valid: np.ndarray):
            hw = self.observation_hw
            out = np.zeros((len(rows), n, 1, *hw), dtype=np.uint8)
            for i, r in enumerate(rows):
                if not time_valid[i]:
                    continue
                gray = decoded[ep_start + int(r)]
                for region in range(n):
                    y, x = divmod(region, 5)
                    tile = gray[y * 240:(y + 1) * 240, x * 240:(x + 1) * 240]
                    out[i, region, 0] = cv2.resize(tile, hw[::-1], interpolation=cv2.INTER_AREA)
            return torch.from_numpy(out)

        history, history_valid = build_maps(hc, hv)
        future, future_valid = build_maps(fi, fv)
        present = torch.ones(n, dtype=torch.bool)
        roi = torch.ones((n, 1, self.size, self.size), dtype=torch.bool)
        result = {
            "tactile_maps": history,
            "tactile_valid": history_valid,
            "future_tactile_maps": future,
            "future_tactile_valid": future_valid,
            "tactile_region_names": list(self.names),
            "tactile_sensor_names": list(self.sensor_names),
            "tactile_layout_present": present,
            "tactile_spatial_valid": roi,
            "tactile_query_mask": torch.ones((len(self.future_times), n), dtype=torch.bool),
            "tactile_codec": INTENSITY_CODEC,
            "tactile_history_times_s": torch.tensor(self.history_times, dtype=torch.float32),
            "future_tactile_times_s": torch.tensor(self.future_times, dtype=torch.float32),
            "tactile_history_source_times_s": torch.tensor(np.where(hv, times[hc] - reference_time, np.nan)),
            "future_tactile_source_times_s": torch.tensor(np.where(fv, times[fi] - reference_time, np.nan)),
            "tactile_native_fps": self.fps,
        }
        if self.observation_hw is not None:
            future_observations = None
            if self.future_context:
                context_valid = torch.from_numpy(np.repeat(fo_time[:, None], n, axis=1))
                result["future_tactile_context_valid"] = context_valid
                newest = context_valid.reshape(len(fi), -1, n)[:, -1]
                future_valid = future_valid & newest
                result["future_tactile_valid"] = future_valid
                future_observations = build_obs(fo, fo_time)
            elif self.future_observations:
                future_observations = build_obs(fi, fv)
            observations = build_obs(hc, hv)
            if future_observations is not None:
                result["future_tactile_observation_maps"] = future_observations
            result.update(
                tactile_observation_shape=self.observation_hw,
                tactile_observation_maps=observations,
                tactile_observation_spatial_valid=torch.ones((n, 1, *self.observation_hw), dtype=torch.bool),
                tactile_encoder_names=list(self.encoder_names),
            )
        return result


class WujiInlineStore:
    """Read Wuji 3-axis fingertip tactile windows directly from bucket parquet data columns."""

    def __init__(
        self,
        bucket_dir: str | Path,
        *,
        eps_df: Optional[pd.DataFrame] = None,
        size: int = 32,
        encoder_name: Optional[str] = None,
        history_times=HISTORY_TIMES,
        future_times=FUTURE_TIMES,
        future_observations: bool = False,
        future_context: bool = False,
    ):
        self.root = Path(bucket_dir).resolve(strict=True)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps = float(self.info["fps"])
        feats = self.info.get("features") or {}
        missing = [c for c in WUJI_COLS if c not in feats]
        if missing:
            raise ValueError(f"{self.root}: missing Wuji tactile columns {missing}")
        self.data_path_template = str(self.info["data_path"])
        self.size = int(size)
        self.sensor = "WujiHand2"
        self.encoder_name = str(encoder_name or self.sensor)
        self.names = list(WUJI_REGIONS)
        self.codec = POINTS_CODEC
        self.observation_hw = (1, 1)
        self.observation_shape = self.observation_hw
        self.spatial = np.ones((len(self.names), 1, 1, 1), dtype=bool)
        self.history_times = np.asarray(history_times, dtype=np.float64)
        self.future_times = np.asarray(future_times, dtype=np.float64)
        self.future_observations = bool(future_observations)
        self.future_context = bool(future_context)
        self._table_cache: dict[tuple[int, int], pa.Table] = {}

        # Map episode_index -> (chunk_index, file_index, row_offset, length)
        self.episodes: dict[str, tuple[int, int, int, int]] = {}
        if eps_df is not None and all(
            c in eps_df.columns for c in ("episode_index", "length", "data/chunk_index", "data/file_index", "_data_row_offset")
        ):
            uniq = eps_df.drop_duplicates("episode_index")
            for i in range(len(uniq)):
                ep = int(uniq["episode_index"].iloc[i])
                chunk = int(uniq["data/chunk_index"].iloc[i])
                fidx = int(uniq["data/file_index"].iloc[i])
                off = int(uniq["_data_row_offset"].iloc[i])
                length = int(uniq["length"].iloc[i])
                self.episodes[str(ep)] = (chunk, fidx, off, length)
        else:
            self._index_from_parquets()

    def _index_from_parquets(self) -> None:
        files = sorted(glob.glob(str(self.root / "data/chunk-*/file-*.parquet")))
        for f in files:
            p = Path(f)
            chunk = int(p.parent.name.split("-")[1])
            fidx = int(p.stem.split("-")[1])
            ep = pq.read_table(p, columns=["episode_index"])["episode_index"].to_numpy()
            if not len(ep):
                continue
            bounds = np.flatnonzero(np.diff(ep)) + 1
            for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(ep)]):
                self.episodes[str(int(ep[lo]))] = (chunk, fidx, int(lo), int(hi - lo))

    def _read_table(self, chunk: int, file_idx: int) -> pa.Table:
        key = (chunk, file_idx)
        table = self._table_cache.get(key)
        if table is None:
            path = self.root / self.data_path_template.format(chunk_index=chunk, file_index=file_idx)
            table = pq.read_table(path, columns=list(WUJI_COLS))
            # Bound cache to 2 tables per bucket to avoid memory bloat across many workers.
            if len(self._table_cache) >= 2:
                self._table_cache.clear()
            self._table_cache[key] = table
        return table

    def _convert_rows(self, table: pa.Table, rows: np.ndarray, enabled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sub = table.take(pa.array(rows.astype(np.int64)))
        right = _fixed_array(sub[WUJI_COLS[0]], (5, 3)).astype(np.float32)
        r_valid = np.repeat(_flag_array(sub[WUJI_COLS[1]])[:, None], 5, axis=1)
        left = _fixed_array(sub[WUJI_COLS[2]], (5, 3)).astype(np.float32)
        l_valid = np.repeat(_flag_array(sub[WUJI_COLS[3]])[:, None], 5, axis=1)
        forces = np.concatenate([right, left], axis=1)  # [T, 10, 3] fx, fy, fz
        good = np.concatenate([r_valid, l_valid], axis=1) & np.isfinite(forces).all(-1) & enabled[:, None]
        vec = np.stack((np.maximum(-forces[..., 2], 0.0), forces[..., 0], forces[..., 1]), axis=-1)
        norm = np.linalg.norm(vec, axis=-1, keepdims=True)
        scaled = vec / (norm + WUJI_SCALE)
        values = np.zeros((len(rows), len(self.names), POINT_CHANNELS), dtype=np.float32)
        values[..., :3] = np.where(good[..., None], scaled, 0.0)
        return values[:, :, :, None, None], good

    def window(self, episode, reference_time, *, segment_start_s=None, segment_end_s=None):
        chunk, file_idx, row_offset, length = self.episodes[str(int(episode))]
        start = 0.0 if segment_start_s is None else max(0.0, float(segment_start_s))
        end = (length - 1) / self.fps if segment_end_s is None else min((length - 1) / self.fps, float(segment_end_s))
        if not np.isfinite(reference_time) or not start - 1e-7 <= reference_time <= end + 1e-7:
            raise ValueError("Tactile reference outside the episode segment")

        table = self._read_table(chunk, file_idx)

        def gather(offsets: np.ndarray, future: bool):
            target = reference_time + offsets
            pos = np.rint(target * self.fps) if future else np.floor(target * self.fps + 1e-6)
            pos = pos.astype(np.int64)
            enabled = (pos >= round(start * self.fps)) & (pos <= round(end * self.fps)) & (pos >= 0) & (pos < length)
            if future:
                enabled &= pos / self.fps > reference_time + 1e-8
            rows = row_offset + pos.clip(0, length - 1)
            maps, good = self._convert_rows(table, rows, enabled)
            times = np.where(good, (pos / self.fps - reference_time)[:, None], np.nan)
            return torch.from_numpy(maps), torch.from_numpy(good), torch.from_numpy(times)

        history, hv, ht = gather(self.history_times, False)
        future, fv, ft = gather(self.future_times, True)
        n = len(self.names)
        spatial = torch.from_numpy(self.spatial.copy())

        def targets(x: torch.Tensor) -> torch.Tensor:
            return x[:, :, :1].expand(-1, -1, 1, self.size, self.size).contiguous()

        map_roi = torch.ones((n, 1, self.size, self.size), dtype=torch.bool)
        extra = {"future_tactile_observation_maps": future} if self.future_observations else {}
        if self.future_context:
            clips, cv, _ = gather(context_times(self.future_times, self.history_times), False)
            fv = fv & cv.reshape(len(self.future_times), -1, n)[:, -1]
            extra = {"future_tactile_observation_maps": clips, "future_tactile_context_valid": cv}
        return {
            **extra,
            "tactile_maps": targets(history),
            "tactile_valid": hv,
            "future_tactile_maps": targets(future),
            "future_tactile_valid": fv,
            "tactile_observation_maps": history,
            "tactile_observation_shape": self.observation_hw,
            "tactile_observation_spatial_valid": spatial,
            "tactile_spatial_valid": map_roi,
            "tactile_region_names": list(self.names),
            "tactile_sensor_names": [self.sensor] * n,
            "tactile_encoder_names": [self.encoder_name] * n,
            "tactile_layout_present": torch.ones(n, dtype=torch.bool),
            "tactile_query_mask": torch.ones((len(self.future_times), n), dtype=torch.bool),
            "tactile_codec": self.codec,
            "tactile_history_times_s": torch.tensor(self.history_times, dtype=torch.float32),
            "future_tactile_times_s": torch.tensor(self.future_times, dtype=torch.float32),
            "tactile_history_source_times_s": ht,
            "future_tactile_source_times_s": ft,
            "tactile_native_fps": self.fps,
        }
