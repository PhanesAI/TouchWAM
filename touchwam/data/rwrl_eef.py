"""RW-RL bimanual EEF (``eef-lerobot_v3`` v2) as a native LeRobot v3 VA reader.

Source: ``raw/RW-RL/eef-lerobot_v3``
(24 R1Lite/G2A subsets; see its README).  Per row:

* ``action.ee_base`` (18) = ``observation.state.ee_base[t+1]`` (left/right
  xyz + rot6d in the robot base frame), ``action.gripper_open`` (2) = source
  gripper command at t, 0 closed / 1 open;
* ``observation.state.ee_base`` / ``observation.state.gripper_open`` at t;
* per-arm and per-gripper validity (``*_valid``); invalid values are NaN.

The sample contract follows the native AgiBot EEF reader, which has the same
next-state action semantics:

* raw 20-D ``[L_xyz, L_rot6d, L_grip, R_xyz, R_rot6d, R_grip]`` scattered to the
  80-D unified layout ``["0-9", "34-43"]`` (grippers at 9 / 43);
* quantile normalization with separate action and state statistics, rot6d dims
  pinned to identity; the statistics are computed on the snapshot's legal spans;
* train windows need two rows, and a tail window that reaches the episode end
  masks its final (successor-less) action;
* additionally the per-row validity masks of the source are applied to the
  action / proprio masks (a NaN value is never supervised or fed).

Cameras: ``camera_top`` (head), ``camera_wrist_left`` / ``camera_wrist_right``
— the same three the crf10 re-encode covers.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List

import numpy as np

from touchwam.data.bases import LeRobotV3Reader, MultiLeRobotV3Reader
from touchwam.data.snapshot.reader import SnapshotMultiMixin, SnapshotReaderMixin
from touchwam.data.utils.lerobotv3 import DataContractError
from touchwam.data.utils.normalization import (
    ROT6D_DIMS_EEF20,
    apply_normalization,
    materialize_eef_stats,
    pin_rot6d_identity,
)

logger = logging.getLogger(__name__)

UNIFY_MAP = ["0-9", "34-43"]
STREAMS = ("action", "observation.state")
_STAT_FIELDS = ("min", "max", "mean", "std", "q01", "q99")
_COLS = tuple(f"{s}.{k}" for s in STREAMS for k in ("ee_base", "ee_base_valid", "gripper_open", "gripper_open_valid"))


def eef20(ee18: np.ndarray, ee_valid: np.ndarray, grip: np.ndarray, grip_valid: np.ndarray) -> np.ndarray:
    """(n,18),(n,2|18),(n,2),(n,2) -> (n,20) float32 with NaN where the source marks a value invalid.

    Accepts either per-arm (width 2) or per-dimension (width 18) ``ee_base_valid`` masks.
    """
    values = np.concatenate([ee18[:, :9], grip[:, :1], ee18[:, 9:], grip[:, 1:]], axis=1).astype(np.float32)
    ee_valid = np.asarray(ee_valid)
    if ee_valid.ndim != 2 or ee_valid.shape[1] not in (2, 18):
        raise DataContractError(f"RW-RL eef: expected (n, 2) or (n, 18) ee_base_valid, got {ee_valid.shape}")
    if ee_valid.shape[1] == 2:
        ee_mask = np.concatenate([np.repeat(ee_valid[:, :1], 9, axis=1),
                                  np.repeat(ee_valid[:, 1:], 9, axis=1)], axis=1).astype(bool)
    else:
        ee_mask = ee_valid.astype(bool)
    grip_mask = np.asarray(grip_valid, dtype=bool)
    mask = np.concatenate([ee_mask[:, :9], grip_mask[:, :1], ee_mask[:, 9:], grip_mask[:, 1:]], axis=1)
    if not np.isfinite(values[mask]).all():
        raise DataContractError("RW-RL eef: a value marked valid is not finite")
    values[~mask] = np.nan
    return values


def _matrix(table, column: str, width: int | tuple[int, ...]) -> np.ndarray:
    arr = table.column(column).combine_chunks()
    flat = arr.flatten() if hasattr(arr, "flatten") else arr.values
    raw = flat.to_numpy(zero_copy_only=False)
    widths = (width,) if isinstance(width, int) else tuple(width)
    for w in widths:
        if len(table) * w == len(raw):
            return raw.reshape(len(table), w)
    raise DataContractError(f"{column}: expected {width} values per row")


def _table_eef20(table, stream: str) -> np.ndarray:
    return eef20(_matrix(table, f"{stream}.ee_base", 18), _matrix(table, f"{stream}.ee_base_valid", (2, 18)),
                 _matrix(table, f"{stream}.gripper_open", 2), _matrix(table, f"{stream}.gripper_open_valid", 2))


class RWRLEefDataset(SnapshotReaderMixin, LeRobotV3Reader):
    SNAPSHOT_GENERIC_STATS = False  # exact NaN-aware stats in compute_eef20_stats
    DATASET_NAME = "RW-RL-eef"
    HEAD_CAMERA = "observation.images.camera_top"
    LEFT_WRIST_CAMERA = "observation.images.camera_wrist_left"
    RIGHT_WRIST_CAMERA = "observation.images.camera_wrist_right"
    NEEDED_COLS = _COLS
    ACTION_DIM = 20
    PROMPT_FILE_REQUIRED = False
    DEFAULT_NORMALIZE_MODE = "quantile"
    training_modality = "video_action"

    def __init__(self, dataset_dir, *, unify_action: bool = True, unify_action_map=None, unify_state_map=None, **kwargs):
        if not unify_action:
            raise ValueError("RW-RL eef reader emits the unified 80-D layout only (unify_action=true)")
        for given in (unify_action_map, unify_state_map):
            if given is not None and [str(x) for x in given] != UNIFY_MAP:
                raise ValueError(f"RW-RL eef unify map is fixed to {UNIFY_MAP}, got {given}")
        self._action_norm_stats = None
        self._proprio_norm_stats = None
        super().__init__(dataset_dir, unify_action=True, unify_action_map=list(UNIFY_MAP),
                         unify_state_map=list(UNIFY_MAP), **kwargs)

    def _resolve_cameras(self, info: dict):
        features = info.get("features", {})
        cams = (self.HEAD_CAMERA, self.LEFT_WRIST_CAMERA, self.RIGHT_WRIST_CAMERA)
        missing = [c for c in cams if features.get(c, {}).get("dtype") != "video"]
        missing += [c for c in self.NEEDED_COLS if c not in features]
        if missing:
            raise DataContractError(f"{self._dataset_dir}: missing RW-RL eef features {missing}")
        return cams

    def _train_min_window_len(self) -> int:
        return 2

    def _n_supervised_action_steps(self, actual_raw_len: int) -> int:
        # Same as AgiBot: a truncated tail window emits the episode's last row,
        # whose next-state target does not exist (also masked by action validity).
        return actual_raw_len if actual_raw_len >= self._num_frames else max(0, actual_raw_len - 1)

    # ----- statistics -----------------------------------------------------

    def _load_stats(self, info: dict):
        if self._snap_mode != "load" or not self._normalize_mode or self._normalize_mode in ("none", "null"):
            return None
        raw = self._snap_src.stats
        if raw is None:
            raise DataContractError(f"snapshot source {self._snap_source} has no stats.json")
        hint = f"snapshot {self._snapshot.snapshot_id}/{self._snap_source}/stats.json"
        self._action_norm_stats = materialize_eef_stats(raw["action"], self._normalize_mode, dim=20,
                                                        strict_minmax=True, source_hint=hint)
        self._proprio_norm_stats = materialize_eef_stats(raw["observation.state"], self._normalize_mode, dim=20,
                                                         strict_minmax=True, source_hint=hint)
        return self._action_norm_stats

    # ----- payload --------------------------------------------------------

    def _stream20(self, win, stream: str, n: int) -> np.ndarray:
        def col(name):
            return np.stack(win[f"{stream}.{name}"].values[:n])
        return eef20(col("ee_base").astype(np.float32), col("ee_base_valid"), col("gripper_open").astype(np.float32),
                     col("gripper_open_valid"))

    def _action_20d(self, win) -> np.ndarray:
        return apply_normalization(self._stream20(win, "action", len(win)), self._action_norm_stats, self._normalize_mode)

    def _proprio_20d(self, win) -> np.ndarray:
        return apply_normalization(self._stream20(win, "observation.state", 1), self._proprio_norm_stats,
                                   self._normalize_mode)

    def _row_valid_unified(self, finite: np.ndarray, rows: int) -> np.ndarray:
        valid = np.zeros((rows, self._raw_action_dim), dtype=bool)
        n = min(rows, len(finite))
        valid[:n] = finite[:n]
        out = np.zeros((rows, self._unify_dim), dtype=bool)
        out[:, self._unify_dst_index] = valid
        return out

    def _finalize_action(self, action_20d, actual_raw_len: int):
        if action_20d is None:
            return super()._finalize_action(None, actual_raw_len)
        finite = np.isfinite(action_20d)
        action, mask = super()._finalize_action(np.where(finite, action_20d, 0.0).astype(np.float32), actual_raw_len)
        return action, mask & self._row_valid_unified(finite, self._num_frames - 1)

    def _finalize_proprio(self, proprio_20d):
        if proprio_20d is None:
            return super()._finalize_proprio(None)
        finite = np.isfinite(proprio_20d)
        proprio, mask = super()._finalize_proprio(np.where(finite, proprio_20d, 0.0).astype(np.float32))
        return proprio, mask & self._row_valid_unified(finite, 1)

    @classmethod
    def _multibucket_wrapper(cls):
        return MultiRWRLEefDataset


def _span_partial(bucket: RWRLEefDataset, chunk: int, file: int, rows, seed: int, p: float):
    """Accumulate action/state statistics of one data file over its legal span rows."""
    table = bucket._load_data_table(chunk, file)
    out = {}
    for stream in STREAMS:
        values = _table_eef20(table, stream)
        if stream == "action":
            idx = np.concatenate([np.arange(o + s, o + e - 1) for o, s, e, _ in rows])  # native: no span-terminal action
        else:
            idx = np.concatenate([np.arange(o + s, o + e) for o, s, e, _ in rows])  # native: every span row
        v = values[idx].astype(np.float64)
        ok = np.isfinite(v)
        z = np.where(ok, v, 0.0)
        rng = np.random.default_rng([seed, chunk, file, len(out)])
        keep = rng.random(len(v)) < p
        out[stream] = dict(n=ok.sum(0), s=z.sum(0), ss=(z * z).sum(0),
                           mn=np.where(ok, v, np.inf).min(0), mx=np.where(ok, v, -np.inf).max(0),
                           sample=v[keep].astype(np.float32))
    return out


def compute_eef20_stats(buckets: List[RWRLEefDataset], sample_cap: int = 2_000_000, seed: int = 0) -> dict:
    """Action/state stats over the legal spans of the given (selected) build-mode buckets.

    Same rows as the native AgiBot stats script (same next-state action semantics): action rows =
    every span row but the last, state rows = every span row; values the source marks invalid are skipped.
    min/max/mean/std are exact; q01/q99 come from a deterministic uniform row
    sample of at most ``sample_cap`` rows per stream.
    """
    jobs, total = [], 0
    for bi, b in enumerate(buckets):
        eps = b._eps_df
        min_len = b._train_min_window_len()
        n_starts = (eps["_valid_end"] - eps["_valid_start"] - min_len) // b._window_stride + 1
        if b._window_stride != 1:
            raise NotImplementedError("stats assume window_stride=1")
        groups = eps.assign(_n=n_starts).groupby(["data/chunk_index", "data/file_index"])
        for (chunk, file), g in groups:
            rows = list(zip(g["_data_row_offset"], g["_valid_start"], g["_valid_end"], g["_n"]))
            total += int((g["_valid_end"] - g["_valid_start"]).sum())
            jobs.append((bi, int(chunk), int(file), rows))
    p = min(1.0, sample_cap / max(total, 1))
    with ThreadPoolExecutor(16) as pool:
        parts = list(pool.map(lambda j: _span_partial(buckets[j[0]], j[1], j[2], j[3], seed + 7919 * j[0], p), jobs))
    stats = {}
    for stream in STREAMS:
        n = sum(x[stream]["n"] for x in parts)
        if (n == 0).any():
            raise DataContractError(f"RW-RL stats: {stream} dims {np.flatnonzero(n == 0).tolist()} have no valid rows")
        mean = sum(x[stream]["s"] for x in parts) / n
        var = np.maximum(sum(x[stream]["ss"] for x in parts) / n - mean ** 2, 0.0)
        sample = np.concatenate([x[stream]["sample"] for x in parts])
        block = {"min": np.min([x[stream]["mn"] for x in parts], axis=0), "max": np.max([x[stream]["mx"] for x in parts], axis=0),
                 "mean": mean, "std": np.where(np.sqrt(var) < 1e-8, 1.0, np.sqrt(var)),  # native _finalize floor
                 "q01": np.nanquantile(sample, 0.01, axis=0), "q99": np.nanquantile(sample, 0.99, axis=0)}
        block = {k: np.asarray(v, dtype=np.float64) for k, v in block.items()}
        pin_rot6d_identity(block, ROT6D_DIMS_EEF20)
        stats[stream] = {k: [float(x) for x in v] for k, v in block.items()}
        stats[stream]["valid_rows_per_dim"] = [int(x) for x in n]
        stats[stream]["quantile_sample_rows"] = int(len(sample))
    stats["population"] = ("legal snapshot spans (AgiBot native rules); action = span rows but the last, state = every span row; "
                           "rows/dims marked invalid by the source excluded; rot6d pinned to identity")
    stats["layout"] = "[L_xyz3, L_rot6d6, L_grip1, R_xyz3, R_rot6d6, R_grip1] -> unified " + ",".join(UNIFY_MAP)
    return stats


class MultiRWRLEefDataset(SnapshotMultiMixin, MultiLeRobotV3Reader):
    training_modality = "video_action"

    def __init__(self, buckets: List[RWRLEefDataset]):
        super().__init__(buckets)
        self.normalization_stats_path = None
        b = self._buckets[0]
        if b._snap_mode == "load":
            from touchwam.data.utils.stats_io import resolve_normalization_stats_path

            path = resolve_normalization_stats_path(b._snapshot.path / "sources" / b._snap_source)
            self.normalization_stats_path = str(path) if path is not None else None
        logger.info("MultiRWRLEefDataset: %d buckets, %d windows", len(self._buckets), len(self))

    def compute_snapshot_stats(self) -> dict:
        return compute_eef20_stats(self._buckets)

    @staticmethod
    def snapshot_normalizer_artifact(stats: dict) -> dict:
        """Deploy-side artifact (AgiBot schema: raw-space eef / eef_state stats dicts)."""
        return {key: {k: np.asarray(stats[stream][k], dtype=np.float32) for k in _STAT_FIELDS}
                for key, stream in (("eef", "action"), ("eef_state", "observation.state"))}

    @classmethod
    def from_config(cls, config, split: str = "train"):
        return RWRLEefDataset.from_config(config, split)
