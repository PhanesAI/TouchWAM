"""Phase-2 snapshot reader: unified wrist poses (+ grippers, + slotted hand joints) and tactile.

One reader for every phase-2 robot source whose dataset provides the unified EEF layer
(``observation.state.ee_base`` / ``action.ee_base``, per hand
``[x, y, z, R00, R10, R20, R01, R11, R21]``, left then right,
per-dimension ``*_ee_base_valid``; the action is the next observed state), and for
video + tactile sources (no action).  LeRobot v3 and v2.x buckets are both read.

Raw vector per row (``K`` = hand joints of a slotted hand, 0 without a spec)::

    [L_pose 9, L_grip 1 (optional), L_fingers K, R_pose 9, R_grip 1 (optional), R_fingers K]

scattered to the 80-D unified layout: pose ``0-8`` / ``34-42``, gripper ``9`` / ``43`` (0 closed,
1 open, ``*.gripper_open``), fingers ``10 + slot`` / ``44 + slot`` (``dexhand_slot_spec_v1``
slots and signs).  Values the source marks invalid are NaN and never supervised or fed; hand
joints of a hand without a published spec are not read (masked, as in every reader).

``state: false`` masks the proprio of a source whose ``observation.state.ee_base`` is not in the
frame of its action (RealSource-World: only the action was re-materialized).

Normalization: quantile, separate action / state statistics over the snapshot's legal spans
(action rows: every span row but the last), rot6d dims pinned to identity, invalid values
excluded; one statistics group per source.  Changing the EEF values only needs the snapshot
statistics rebuilt (``scripts/data/build_snapshot.py``).

Tactile (``tactile`` config): ``sharpa`` (IntensityStore + Sharpa video history, 224 px
SharpaWave observations) or ``arrays`` (pressure /
point arrays of ``scripts/data/export_tactile.py``, ``touchwam.tactile.array_store``).  Stores
are bound to the tactile export's raw buckets (``tactile.raw_root``), which may differ from the
EEF layer the reader reads (same episodes, different ``meta/info.json``).
"""
from __future__ import annotations

import copy
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from touchwam.data.bases import LeRobotV3Reader, MultiLeRobotV3Reader
from touchwam.data.hand_slots import NEXT_STATE, HandColumns, load_hand_slot_spec, select_hand_slot_spec
from touchwam.data.snapshot.reader import SnapshotMultiMixin, SnapshotReaderMixin
from touchwam.data.utils.lerobotv3 import DataContractError
from touchwam.data.utils.normalization import apply_normalization, materialize_eef_stats, pin_rot6d_identity

logger = logging.getLogger(__name__)

STREAMS = ("action", "observation.state")
POSE_DIM = 9
LEFT_POSE, LEFT_GRIP, LEFT_HAND = 0, 9, 10
RIGHT_POSE, RIGHT_GRIP, RIGHT_HAND = 34, 43, 44
_STAT_FIELDS = ("min", "max", "mean", "std", "q01", "q99")
_IDENTITY = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0}
MODALITIES = ("video_action", "video_action_tactile", "video_tactile")


# --------------------------------------------------------------------------- LeRobot v2.x buckets


class LeRobotV2Compat:
    """LeRobot v2.x buckets (one parquet / mp4 per episode, ``meta/episodes.jsonl``) for a v3 reader.

    Episodes become rows with ``data/chunk_index`` = the chunk that holds the episode's file,
    ``data/file_index = episode_index`` and zero file offsets; episodes the metadata lists without
    a data file or without a video of a resolved camera are dropped (never served).  Mix in after ``SnapshotReaderMixin``, before ``LeRobotV3Reader``.
    """

    @property
    def _is_v2(self) -> bool:
        return "{episode_chunk" in self._data_path_template

    def _build_episode_index(self, info: dict) -> pd.DataFrame:
        if not self._is_v2:
            if getattr(self, "_episode_filter", None):
                raise DataContractError(f"{self._dataset_dir}: episode_filter is only read for LeRobot v2.x buckets")
            return super()._build_episode_index(info)
        import json

        from touchwam.data.utils.lerobotv3 import apply_info_splits

        size = int(info.get("chunks_size", 1000))
        chunks = range(max(1, int(info.get("total_chunks", 1))))
        rows = [json.loads(line) for line in open(self._dataset_dir / "meta/episodes.jsonl") if line.strip()]
        listed = len(rows)
        for key, want in (getattr(self, "_episode_filter", None) or {}).items():
            # One hand model per source: a bucket that mixes robots (HumanoidEveryday G1 / H1) is read as one
            # source per robot type, chosen by the per-episode field of meta/episodes.jsonl.
            if any(key not in r for r in rows):
                raise DataContractError(f"{self._dataset_dir}: episode_filter key {key!r} missing from meta/episodes.jsonl")
            rows = [r for r in rows if str(r[key]) == str(want)]
        eps = pd.DataFrame({"episode_index": [int(r["episode_index"]) for r in rows],
                            "length": [int(r["length"]) for r in rows]}).sort_values("episode_index").reset_index(drop=True)
        cams = self._video_cameras()

        def locate(ep):
            # Usually episode_index // chunks_size; some deliveries keep sparse indices above chunks_size in
            # chunk 0, so every declared chunk is tried.
            for chunk in dict.fromkeys([ep // size, *chunks]):
                if (self._dataset_dir / self._data_path_template.format(episode_chunk=chunk, episode_index=ep)).is_file():
                    return chunk if all((self._dataset_dir / self._video_path_template.format(
                        episode_chunk=chunk, episode_index=ep, video_key=cam)).is_file() for cam in cams) else -2
            return -1

        found = np.asarray([locate(int(e)) for e in eps.episode_index], dtype=np.int64)
        eps["data/chunk_index"] = found
        eps["data/file_index"] = eps.episode_index
        if (found < 0).any():
            logger.warning("%s: %d episodes listed without a data file and %d without a video of %s, dropped",
                           self._dataset_dir, int((found == -1).sum()), int((found == -2).sum()), list(cams))
            eps = eps[found >= 0].reset_index(drop=True)
        eps["_data_row_offset"] = 0
        for cam in self._video_cameras():
            eps[f"videos/{cam}/chunk_index"] = eps["data/chunk_index"]
            eps[f"videos/{cam}/file_index"] = eps.episode_index
            eps[f"videos/{cam}/from_timestamp"] = 0.0
            eps[self._video_offset_col(cam)] = 0
        splits = dict(info.get("splits", {}) or {})
        if set(splits) == {"train"} and _whole_delivery(splits["train"], listed):
            # v2.1 converters write train = "0:<number of episodes>", a count, even when episode indices are
            # sparse; the entire delivery belongs to the train split.
            splits = {}
        return apply_info_splits(eps, self._split, splits, source_name=str(self._dataset_dir))

    def _load_data_table(self, chunk_idx: int, file_idx: int):
        if not self._is_v2:
            return super()._load_data_table(chunk_idx, file_idx)
        from touchwam.data.bases.lerobot_v3_reader import _read_data_table_cached

        path = self._dataset_dir / self._data_path_template.format(episode_chunk=chunk_idx, episode_index=file_idx)
        return _read_data_table_cached(str(path), tuple(self.NEEDED_COLS))

    def _video_file_path(self, camera: str, chunk_index: int, file_index: int) -> Path:
        if not self._is_v2:
            return super()._video_file_path(camera, chunk_index, file_index)
        return self._dataset_dir / self._video_path_template.format(
            episode_chunk=chunk_index, episode_index=file_index, video_key=camera)


# --------------------------------------------------------------------------- hand joints


def _whole_delivery(spec, listed: int) -> bool:
    """A ``"0:N"`` split with ``N`` at least the number of listed episodes (a count, not an index range)."""
    try:
        start, end = (int(x) for x in str(spec).split(":"))
    except ValueError:
        return False
    return start == 0 and end >= listed


def _matrix(values, width: int) -> np.ndarray:
    """A list column (pandas Series of arrays, or a pyarrow column) -> (n, width)."""
    if hasattr(values, "combine_chunks"):
        arr = values.combine_chunks()
        if not len(arr):
            return np.zeros((0, width))
        if str(arr.type).startswith(("list", "fixed_size_list", "large_list")):
            return arr.flatten().to_numpy(zero_copy_only=False).reshape(-1, width)
        return arr.to_numpy(zero_copy_only=False).reshape(-1, width)  # a scalar column (episode_index)
    return np.stack(list(values)).reshape(len(values), width) if len(values) else np.zeros((0, width))


# --------------------------------------------------------------------------- reader


class Phase2EefDataset(SnapshotReaderMixin, LeRobotV2Compat, LeRobotV3Reader):
    SNAPSHOT_GENERIC_STATS = False
    DATASET_NAME = "phase2"
    ACTION_DIM = 18
    PROMPT_FILE_REQUIRED = False
    DEFAULT_NORMALIZE_MODE = "quantile"
    CONFIG_KEYS = (*LeRobotV3Reader.CONFIG_KEYS, "cameras", "gripper", "hand_slot_spec", "hand_features", "modality",
                   "source_id", "tactile", "state", "episode_filter")

    def __init__(self, dataset_dir, *, cameras=None, gripper: bool = False, hand_slot_spec=None, hand_features=None,
                 modality: str = "video_action", source_id: Optional[str] = None, tactile=None, state: bool = True,
                 episode_filter=None, unify_action: bool = True, unify_action_map=None, unify_state_map=None, **kwargs):
        if modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
        if not unify_action or unify_action_map is not None or unify_state_map is not None:
            raise ValueError("the phase-2 reader builds its own unified map (unify_action=true, no maps)")
        self.training_modality = modality
        self._has_action = modality != "video_tactile"
        # state: false when the source's observation.state.ee_base is not in the action's frame (proprio masked)
        self._use_state = bool(state) and self._has_action
        if "tactile" in modality and not tactile:
            raise ValueError(f"{modality} needs a tactile store")
        if "tactile" not in modality and tactile:
            raise ValueError(f"{modality} has no tactile; remove the tactile store")
        self._cam_spec = dict(cameras or {})
        if "head" not in self._cam_spec:
            raise ValueError("cameras.head is required (a key or a list of candidate keys)")
        self._gripper = bool(gripper) and self._has_action
        self._episode_filter = dict(episode_filter or {})
        self._hand_spec = None
        if hand_slot_spec and self._has_action:
            specs = [load_hand_slot_spec(x) for x in ([hand_slot_spec] if isinstance(hand_slot_spec, (str, Path))
                                                       else list(hand_slot_spec))]
            if len(specs) != 1:
                raise ValueError("one hand slot spec per phase-2 source (one hand model per source)")
            self._hand_spec = specs[0]
            if not hand_features or set(hand_features) != {"state", "action"}:
                raise ValueError("hand_slot_spec needs hand_features: {state: ..., action: ... | next_state}")
        self._hand_features = dict(hand_features or {})
        self._hand_cols = None  # HandColumns, built from the bucket's info.json (_resolve_cameras)
        kl, kr = self._hand_spec.dof if self._hand_spec else (0, 0)
        self._k = {"left": kl, "right": kr}
        offsets = {"left": self._hand_spec._offsets["left"], "right": self._hand_spec._offsets["right"]} if self._hand_spec \
            else {"left": [], "right": []}
        dst, rot = [], []
        for pose, grip, hand, side in ((LEFT_POSE, LEFT_GRIP, LEFT_HAND, "left"), (RIGHT_POSE, RIGHT_GRIP, RIGHT_HAND, "right")):
            rot += list(range(len(dst) + 3, len(dst) + POSE_DIM))
            dst += list(range(pose, pose + POSE_DIM))
            if self._gripper:
                dst.append(grip)
            dst += [hand + int(o) for o in offsets[side]]
        self.ACTION_DIM = len(dst)
        self._dst = dst
        self._rot_dims = rot
        cols = []
        if self._has_action:
            cols.append("episode_index")
            for s in STREAMS:
                cols += [f"{s}.ee_base", f"{s}.ee_base_valid"]
                if self._gripper:
                    cols += [f"{s}.gripper_open", f"{s}.gripper_open_valid"]
        self.NEEDED_COLS = tuple(cols) or ("frame_index",)
        self._source_id = source_id
        self._tactile_cfg = dict(tactile or {})
        self._action_norm_stats = None
        self._proprio_norm_stats = None
        self.touch = None
        self.tactile_codec = None
        self.tactile_observation_shape = None
        super().__init__(dataset_dir, unify_action=True, unify_action_map=list(dst), unify_state_map=list(dst), **kwargs)

    # ----- cameras ---------------------------------------------------------

    def _resolve_cameras(self, info: dict):
        feats = info.get("features", {})

        def pick(key):
            cand = self._cam_spec.get(key)
            if cand is None:
                return None
            for c in [cand] if isinstance(cand, str) else list(cand):
                name = c if c.startswith("observation.") else f"observation.images.{c}"
                if feats.get(name, {}).get("dtype") == "video":
                    return name
            if key == "head":
                raise DataContractError(f"{self._dataset_dir}: none of the head cameras {cand} is a video feature")
            return None

        missing = [c for c in self.NEEDED_COLS if c not in feats and c != "frame_index"]
        if missing:
            raise DataContractError(f"{self._dataset_dir}: missing phase-2 features {missing}")
        if self._hand_spec is not None:
            # Hand columns come from the spec and the bucket's own features (validity columns included).
            layout = self._hand_spec.layout(str(self._dataset_dir.name), None)
            self._hand_cols = HandColumns(self._hand_spec, layout, self._hand_features, feats)
            self.NEEDED_COLS = tuple(dict.fromkeys((*self.NEEDED_COLS, *self._hand_cols.columns)))
        return pick("head"), pick("left_wrist"), pick("right_wrist")

    def _build_episode_index(self, info: dict) -> pd.DataFrame:
        eps = super()._build_episode_index(info)
        if self._snap_mode == "build" and not self._is_v2:
            self._video_offsets_from_timestamps(eps, info)
        return eps

    def _video_offsets_from_timestamps(self, eps: pd.DataFrame, info: dict) -> None:
        """LeRobot v3: the frames of an episode start at ``from_timestamp`` in its video file.

        Usually that is the cumulative length of the episodes before it in the file; some cameras start
        one or two frames into a per-episode file, so the stored offset is respected.
        the same way). The offsets are frozen into the snapshot's episode rows.
        """
        fps = float(info["fps"])
        for cam in self._video_cameras():
            col = f"videos/{cam}/from_timestamp"
            if col not in eps.columns:
                continue
            video_fps = float(info["features"][cam].get("info", {}).get("video.fps", fps))
            if not np.isclose(video_fps, fps):
                raise DataContractError(f"{self._dataset_dir}/{cam}: video {video_fps} fps != data {fps} fps")
            start = eps[col].to_numpy(np.float64) * video_fps
            if not np.isfinite(start).all() or (start < -1e-6).any() or \
                    not np.allclose(start, np.round(start), atol=2e-3, rtol=0):
                raise DataContractError(f"{self._dataset_dir}/{cam}: from_timestamp is not on a frame boundary")
            eps[self._video_offset_col(cam)] = np.round(start).astype(np.int64)

    def _train_min_window_len(self) -> int:
        return 2 if self._has_action else 1

    def _n_supervised_action_steps(self, actual_raw_len: int) -> int:
        return actual_raw_len if actual_raw_len >= self._num_frames else max(0, actual_raw_len - 1)

    def snapshot_reader_config(self) -> dict:
        cfg = super().snapshot_reader_config()
        cfg.update(modality=self.training_modality, gripper=self._gripper, state=self._use_state,
                   hand=self._hand_cols.describe() if self._hand_cols else None, raw_dim=int(self._raw_action_dim),
                   unify_map=list(self._dst))
        return cfg

    # ----- raw vectors -----------------------------------------------------

    def _raw(self, frame, stream: str, n: int, next_frame=None) -> np.ndarray:
        """(n, ACTION_DIM) float32, NaN where the source marks a value invalid.

        ``next_frame``: the rows after these rows (statistics), for hands whose action is the next state.
        """
        ee = _matrix(frame[f"{stream}.ee_base"][:n], 18).astype(np.float32)
        ok = _matrix(frame[f"{stream}.ee_base_valid"][:n], 18).astype(bool)
        parts, masks = [], []
        grip = gok = hand = None
        if self._gripper:
            grip = _matrix(frame[f"{stream}.gripper_open"][:n], 2).astype(np.float32)
            gok = _matrix(frame[f"{stream}.gripper_open_valid"][:n], 2).astype(bool)
        if self._hand_cols is not None:
            episodes = np.asarray(_matrix(frame["episode_index"][:n], 1)).reshape(-1)
            nxt = None if next_frame is None else np.asarray(_matrix(next_frame["episode_index"][:n], 1)).reshape(-1)
            hand = self._hand_cols.read(frame, "action" if stream == "action" else "state", n, episodes=episodes,
                                        next_frame=next_frame, next_episodes=nxt)
        at = 0
        for i, side in enumerate(("left", "right")):
            parts.append(ee[:, 9 * i:9 * i + 9])
            masks.append(ok[:, 9 * i:9 * i + 9])
            if self._gripper:
                parts.append(grip[:, i:i + 1])
                masks.append(gok[:, i:i + 1])
            if hand is not None and self._k[side]:
                h = hand[:, at:at + self._k[side]]
                at += self._k[side]
                parts.append(h)
                masks.append(np.isfinite(h))
        values = np.concatenate(parts, axis=1)
        mask = np.concatenate(masks, axis=1) & np.isfinite(values)
        values[~mask] = np.nan
        return values

    def _action_20d(self, win):
        if not self._has_action:
            return None
        return apply_normalization(self._raw(win, "action", len(win)), self._action_norm_stats, self._normalize_mode)

    def _proprio_20d(self, win):
        if not self._use_state:
            return None
        return apply_normalization(self._raw(win, "observation.state", 1), self._proprio_norm_stats, self._normalize_mode)

    def _row_valid_unified(self, finite: np.ndarray, rows: int) -> np.ndarray:
        valid = np.zeros((rows, self._raw_action_dim), dtype=bool)
        n = min(rows, len(finite))
        valid[:n] = finite[:n]
        out = np.zeros((rows, self._unify_dim), dtype=bool)
        out[:, self._unify_dst_index] = valid
        return out

    def _finalize_action(self, action, actual_raw_len: int):
        if action is None:
            return super()._finalize_action(None, actual_raw_len)
        finite = np.isfinite(action)
        out, mask = super()._finalize_action(np.where(finite, action, 0.0).astype(np.float32), actual_raw_len)
        return out, mask & self._row_valid_unified(finite, self._num_frames - 1)

    def _finalize_proprio(self, proprio):
        if proprio is None:
            return super()._finalize_proprio(None)
        finite = np.isfinite(proprio)
        out, mask = super()._finalize_proprio(np.where(finite, proprio, 0.0).astype(np.float32))
        return out, mask & self._row_valid_unified(finite, 1)

    # ----- statistics ------------------------------------------------------

    def _load_stats(self, info: dict):
        if not self._has_action or self._snap_mode != "load" or not self._normalize_mode \
                or self._normalize_mode in ("none", "null"):
            return None
        raw = self._snap_src.stats
        if raw is None:
            raise DataContractError(f"snapshot source {self._snap_source} has no stats.json")
        if raw.get("raw_dim") != self._raw_action_dim:
            raise DataContractError(f"{self._snap_source}: stats for {raw.get('raw_dim')}-D, reader emits {self._raw_action_dim}-D")
        hint = f"snapshot {self._snapshot.snapshot_id}/{self._snap_source}/stats.json"
        self._action_norm_stats = materialize_eef_stats(raw["action"], self._normalize_mode, dim=self._raw_action_dim,
                                                        strict_minmax=True, source_hint=hint)
        self._proprio_norm_stats = materialize_eef_stats(raw["observation.state"], self._normalize_mode,
                                                         dim=self._raw_action_dim, strict_minmax=True, source_hint=hint)
        return self._action_norm_stats

    # ----- tactile ---------------------------------------------------------

    def _post_init(self, info: dict) -> None:
        super()._post_init(info)
        if self._hand_spec is not None and select_hand_slot_spec([self._hand_spec], self._snap_bucket) is None:
            raise DataContractError(f"{self._snap_bucket}: hand slot spec {self._hand_spec.spec_id} does not cover this bucket")
        if not self._tactile_cfg:
            return
        from touchwam.tactile.intensity_store import FUTURE_TIMES, HISTORY_TIMES

        cfg = self._tactile_cfg
        kind = cfg.get("store")
        root = Path(cfg["root"]) if cfg.get("root") else None
        raw_bucket = (Path(cfg["raw_root"]) / self._snap_bucket) if cfg.get("raw_root") else Path(self._dataset_dir)
        future_times = tuple(cfg.get("future_times", FUTURE_TIMES))
        alignment = cfg.get("future_alignment", "seconds")
        if alignment == "video":
            # One tactile frame at every future video frame of the window: rows video_stride, 2 video_stride, ...
            # of the dataset clock (the video itself is read at rows 0, video_stride, ...).
            if "future_times" in cfg:
                raise ValueError("tactile.future_alignment=video fixes the future times; drop future_times")
            frames = (self._num_frames - 1) // self._video_stride
            if frames < 1:
                raise ValueError("tactile.future_alignment=video needs a window with a future video frame")
            future_times = tuple(k * self._video_stride / self._fps for k in range(1, frames + 1))
        elif alignment != "seconds":
            raise ValueError("tactile.future_alignment must be seconds or video")
        common = dict(history_times=tuple(cfg.get("history_times", HISTORY_TIMES)), future_times=future_times,
                      future_observations=bool(cfg.get("future_observations", False)),
                      future_context=bool(cfg.get("future_context", False)))
        size = int(cfg.get("map_size", 32))
        if kind == "sharpa":
            if root is None:
                raise ValueError("tactile store 'sharpa' requires tactile.root")
            from touchwam.tactile.intensity_store import IntensityStore

            self.touch = IntensityStore(root / self._snap_bucket / "tactile/manifest.json", raw_bucket, size=size,
                                        observation_size=224, encoder_name=cfg.get("encoder_name", "SharpaWave"),
                                        observation_manifest=root / self._snap_bucket / "observation.json", **common)
            self.tactile_codec = "tactile_intensity_v1"
        elif kind == "sharpa_inline":
            from touchwam.tactile.inline_stores import SharpaInlineStore

            self.touch = SharpaInlineStore(raw_bucket, eps_df=self._eps_df, size=size,
                                           observation_size=int(cfg.get("observation_size", 224)),
                                           encoder_name=cfg.get("encoder_name", "SharpaWave"), **common)
            self.tactile_codec = self.touch.codec
        elif kind == "arrays":
            if root is None:
                raise ValueError("tactile store 'arrays' requires tactile.root")
            from touchwam.tactile.array_store import ArrayTactileStore

            self.touch = ArrayTactileStore(root, self._snap_bucket, raw_bucket, size=size,
                                           encoder_name=cfg.get("encoder_name"), **common)
            self.tactile_codec = self.touch.codec
        elif kind == "wuji_inline":
            from touchwam.tactile.inline_stores import WujiInlineStore

            self.touch = WujiInlineStore(raw_bucket, eps_df=self._eps_df, size=size,
                                         encoder_name=cfg.get("encoder_name"), **common)
            self.tactile_codec = self.touch.codec
        else:
            raise ValueError(f"unknown tactile store {kind!r}")
        self.tactile_observation_shape = getattr(self.touch, "observation_hw", None) or getattr(self.touch, "observation_shape", None)
        missing = [int(e) for e in self._eps_df.episode_index if str(int(e)) not in self.touch.episodes]
        if missing:
            raise DataContractError(f"{self._snap_bucket}: tactile store lacks episodes {missing[:5]}")

    def _observation_extras(self, idx, row, offset, valid_start, valid_end, win):
        out = {"training_modality": self.training_modality, "source_id": self._source_id or self._snap_source,
               "episode_id": int(row.episode_index), "episode_start_frame": int(offset)}
        if self.touch is not None:
            out.update(self.touch.window(int(row.episode_index), offset / self._fps,
                                         segment_start_s=valid_start / self._fps, segment_end_s=(valid_end - 1) / self._fps))
        return out

    @classmethod
    def _multibucket_wrapper(cls):
        return MultiPhase2EefDataset

    # ----- discovery (build mode) -----------------------------------------

    @classmethod
    def from_config(cls, config, split: str = "train"):
        """As the snapshot mixin, but build mode finds buckets like the sidecar builder (dataset_index.json /
        deep walk, primary buckets only) so deep multi-job layouts are read."""
        from touchwam.data.utils import get_cfg as _get

        if _get(config, "snapshot_mode", "load") != "build":
            return super().from_config(config, split)
        from touchwam.data.snapshot.sidecar import discover_buckets
        from touchwam.data.snapshot.spans import plain
        from touchwam.data.snapshot.reader import SNAPSHOT_KEYS
        from touchwam.data.utils.lerobotv3 import build_multibucket

        missing = object()
        root = Path(_get(config, "dataset_dir"))
        common = {"split": split, "seed": int(_get(config, "seed", 42))}
        for key in tuple(cls.CONFIG_KEYS) + SNAPSHOT_KEYS + tuple(cls.SNAPSHOT_EXTRA_KEYS):
            value = _get(config, key, missing)
            if value is missing or (value is None and key != "normalize_mode"):
                continue
            common[key] = plain(value)
        common.setdefault("bucket_root", str(root))
        sub_dirs = [root / b for b in discover_buckets(root)]
        return build_multibucket(cls, sub_dirs, common, base_seed=common["seed"], total_hours=None,
                                 wrapper_cls=cls._multibucket_wrapper(), source_name=cls.__name__, strict=True)


# --------------------------------------------------------------------------- statistics


def _bucket_partial(bucket: Phase2EefDataset, chunk: int, file: int, rows, seed: int, p: float):
    table = bucket._load_data_table(chunk, file)
    out = {}
    for si, stream in enumerate(STREAMS):
        if stream == "action":
            idx = np.concatenate([np.arange(o + s, o + e - 1) for o, s, e in rows])
        else:
            idx = np.concatenate([np.arange(o + s, o + e) for o, s, e in rows])
        if not len(idx):
            continue
        sub = table.take(idx)
        nxt = None
        if stream == "action" and bucket._hand_cols is not None and bucket._hand_cols.source["action"] == NEXT_STATE:
            # action rows exclude each span's last row, so idx + 1 stays inside the span (same episode)
            t1 = table.take(idx + 1)
            nxt = {c: t1.column(c) for c in t1.column_names}
        v = bucket._raw({c: sub.column(c) for c in sub.column_names}, stream, len(idx), next_frame=nxt).astype(np.float64)
        ok = np.isfinite(v)
        z = np.where(ok, v, 0.0)
        keep = np.random.default_rng([seed, chunk, file, si]).random(len(v)) < p
        out[stream] = dict(n=ok.sum(0), s=z.sum(0), ss=(z * z).sum(0), mn=np.where(ok, v, np.inf).min(0),
                           mx=np.where(ok, v, -np.inf).max(0), sample=v[keep].astype(np.float32))
    return out


def compute_phase2_stats(buckets: List[Phase2EefDataset], sample_cap: int = 2_000_000, seed: int = 0) -> Optional[dict]:
    b0 = buckets[0]
    if not b0._has_action:
        return None
    jobs, total = [], 0
    for bi, b in enumerate(buckets):
        eps = b._eps_df
        for (chunk, file), g in eps.groupby(["data/chunk_index", "data/file_index"]):
            rows = list(zip(g["_data_row_offset"], g["_valid_start"], g["_valid_end"]))
            total += int((g["_valid_end"] - g["_valid_start"]).sum())
            jobs.append((bi, int(chunk), int(file), rows))
    p = min(1.0, sample_cap / max(total, 1))
    with ThreadPoolExecutor(32) as pool:
        parts = list(pool.map(lambda j: _bucket_partial(buckets[j[0]], j[1], j[2], j[3], seed + 7919 * j[0], p), jobs))
    dim = b0._raw_action_dim
    stats = {"raw_dim": dim, "unify_map": list(b0._dst), "rot6d_dims": list(b0._rot_dims),
             "hand": b0._hand_cols.describe() if b0._hand_cols else None, "gripper": b0._gripper}
    for stream in STREAMS:
        got = [x[stream] for x in parts if stream in x]
        n = sum(x["n"] for x in got)
        empty = np.flatnonzero(n == 0)
        mean = sum(x["s"] for x in got) / np.maximum(n, 1)
        var = np.maximum(sum(x["ss"] for x in got) / np.maximum(n, 1) - mean ** 2, 0.0)
        sample = np.concatenate([x["sample"] for x in got])
        block = {"min": np.min([x["mn"] for x in got], axis=0), "max": np.max([x["mx"] for x in got], axis=0),
                 "mean": mean, "std": np.where(np.sqrt(var) < 1e-8, 1.0, np.sqrt(var)),
                 "q01": np.nanquantile(sample, 0.01, axis=0), "q99": np.nanquantile(sample, 0.99, axis=0)}
        block = {k: np.asarray(v, dtype=np.float64) for k, v in block.items()}
        for k in block:  # dims without any valid row (a hand the source never measures): identity, never valid anyway
            block[k][empty] = {"min": -1, "max": 1, "mean": 0, "std": 1, "q01": -1, "q99": 1}[k]
        pin_rot6d_identity(block, b0._rot_dims)
        stats[stream] = {k: [float(x) for x in v] for k, v in block.items()}
        stats[stream]["valid_rows_per_dim"] = [int(x) for x in n]
        stats[stream]["quantile_sample_rows"] = int(len(sample))
    stats["population"] = ("legal snapshot spans; action = span rows but the last, state = every span row; values the "
                           "source marks invalid excluded; rot6d pinned to identity; dims never valid get identity")
    return stats


class MultiPhase2EefDataset(SnapshotMultiMixin, MultiLeRobotV3Reader):
    def __init__(self, buckets: List[Phase2EefDataset]):
        super().__init__(buckets)
        b = self._buckets[0]
        self.training_modality = b.training_modality
        self.tactile_codec = b.tactile_codec
        self.tactile_observation_shape = b.tactile_observation_shape
        if len({x.training_modality for x in self._buckets}) != 1 or len({x.tactile_codec for x in self._buckets}) != 1:
            raise DataContractError("phase-2 source buckets must share one modality and tactile codec")
        shapes = {tuple(x.tactile_observation_shape) if x.tactile_observation_shape else None for x in self._buckets}
        if len(shapes) != 1:
            raise DataContractError(f"phase-2 source buckets have different tactile observation shapes {shapes}")
        self.normalization_stats_path = None
        logger.info("MultiPhase2EefDataset(%s): %d buckets, %d windows", b._snap_source, len(self._buckets), len(self))

    def compute_snapshot_stats(self):
        return compute_phase2_stats(self._buckets)

    def normalization_sources_for_config(self, config):
        """One unified 80-D ``{eef, eef_state}`` transform, as the snapshot AgiBot reader exports it.

        The source's quantile statistics scattered to its slots (one statistics group per source, so every
        bucket shares them); every other slot is identity. ``state: false`` sources feed no proprio: their
        state transform is identity with no valid slot. Sources without action declare no normalization.
        """
        b = self._buckets[0]
        resolved = copy.deepcopy(dict(config))
        resolved.update(action_mode="eef", normalize_mode=b._normalize_mode, unify_action=True,
                        normalization_layout="unified_80")
        if b._action_norm_stats is None:
            if b._has_action:
                raise DataContractError(f"{b._snap_source}: an action source without loaded statistics")
            resolved["normalize_mode"] = None
            return {"unified80": dict(config=resolved, training_modality=self.training_modality, stats_path=None,
                                      stats_payload=None)}
        width, slots = int(b._unify_dim), np.asarray(b._dst)
        payload, valid = {}, {}
        for key, stats, fed in (("eef", b._action_norm_stats, True), ("eef_state", b._proprio_norm_stats, b._use_state)):
            block = {k: np.full(width, v, dtype=np.float32) for k, v in _IDENTITY.items()}
            if fed:
                for k in _STAT_FIELDS:
                    block[k][slots] = np.asarray(stats[k], dtype=np.float32)
            payload[key] = block
            valid[key] = sorted(slots.tolist()) if fed else []
        resolved["unified_valid_slots"] = valid
        return {"unified80": dict(config=resolved, training_modality=self.training_modality, stats_path=None,
                                  stats_payload=payload)}

    @staticmethod
    def snapshot_normalizer_artifact(stats: dict) -> dict:
        return {key: {k: np.asarray(stats[stream][k], dtype=np.float32) for k in _STAT_FIELDS}
                for key, stream in (("eef", "action"), ("eef_state", "observation.state"))}

    @classmethod
    def from_config(cls, config, split: str = "train"):
        return Phase2EefDataset.from_config(config, split)
