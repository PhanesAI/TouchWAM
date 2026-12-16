"""Base-frame relative EEF actions on the eef_base_flu_v1 exports (unified phase-2 training).

Data: ``raw/<dataset>/eef_base_flu/<version>`` (schema ``eef_base_flu_v1``): ``observation.state.ee_base``
/ ``action.ee_base`` per hand ``[x, y, z, R00, R10, R20, R01, R11, R21]`` in the robot's own base frame
(X forward, Y left, Z up), left then right (a single arm in the left slots), per-dimension
``*_ee_base_valid``; the action is the measured pose of the next frame of the episode.  Grippers:
``*.gripper_open`` (0 closed, 1 fully open; the action is the command) where the bucket has the
columns.  Dexterous hands: published ``dexhand_slot_spec_v1`` files (``hand_slots`` config).

Every window is one chunk anchored at its first frame ``t0``::

    action[k], k = 0 .. T-1, target = action.ee_base[t0 + k] (= pose[t0 + k + 1]):
        dp = p_target - p_t0,  dR = R_target R_t0^T   (base frame: the robots' tool frames cancel)
        rot6d(dR) = its first two columns (column-major, as the export); grippers and hand joints
        are their absolute target values
    proprio: the absolute pose / gripper / hand joints at t0

A relative value is valid where the anchor pose and the target pose are both valid.  The raw vector
is the unified slots 0..67 (per side: pose 9, gripper 1, 24 hand slots); a bucket fills what it has,
the rest is NaN (never supervised, never fed).  Every bucket of an action source must have an end
effector (gripper columns or a hand slot spec that covers it).

Normalization: one table per statistics group ``<robot_type>@<fps>`` of a source (groups with fewer than
``MIN_GROUP_ANCHORS`` anchors use the source table ``*``); ``y = clip((x - q01) / (q99 - q01) * 2 - 1, -c, c)``:

    dp              per (step, dim): q01 = -s, q99 = s, s = q99(|dp|) (zero motion stays 0)     c = 2
    rot6d(dR)       per (step, side): q01 = I - s, q99 = I + s, s = q99(max |rot6d(dR) - I|)    c = 2
    gripper         q01 = 0, q99 = 1 (2x - 1 for every dataset)                                c = 1
    hand joints     per dim quantiles of the targets, shared by every step                     c = 1
    proprio         xyz / hand joints per dim quantiles; rot6d unchanged; gripper 2x - 1       c = 1

The statistics are bound to the chunk length (``num_frames - 1`` steps) and stored in the snapshot's
``stats.json`` (schema ``eef_base_delta_stats_v1``) with the clipped share of every step.
"""
from __future__ import annotations

import copy
import functools
import json
import logging
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

from touchwam.data.hand_slots import HandColumns, load_hand_slot_spec
from touchwam.data.phase2_eef import (MODALITIES, LeRobotV2Compat, MultiPhase2EefDataset, Phase2EefDataset,
                                          _matrix)
from touchwam.data.utils.lerobotv3 import DataContractError
from touchwam.geometry import se3_chunk as _se3
from touchwam.geometry.se3_chunk import ID6, rot6d, rot_matrices  # noqa: F401 (re-exported)

logger = logging.getLogger(__name__)

SCHEMA = "eef_base_delta_stats_v1"
ACTION_MODE = "eef_base_delta"
WIDTH = 68
SIDES = (("left", 0), ("right", 34))
XYZ = [b + i for _, b in SIDES for i in range(3)]
ROT = [b + 3 + i for _, b in SIDES for i in range(6)]
GRIPS = [b + 9 for _, b in SIDES]
HANDS = [b + 10 + i for _, b in SIDES for i in range(24)]
REL_CLIP = 2.0
MIN_GROUP_ANCHORS = 20_000
ANCHOR_CAP = 200_000
SAMPLE_CAP = 300_000
DP_FLOOR = 1e-3
ROT_FLOOR = 1e-3
CLIP_REPORT = 0.003
GRIPPER_COLS = ("observation.state.gripper_open", "observation.state.gripper_open_valid",
                "action.gripper_open", "action.gripper_open_valid")


# --------------------------------------------------------------------------- geometry


POSE_BLOCKS = tuple(b for _, b in SIDES)


def relative(target: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Absolute slot rows ``[n, 68]`` and the absolute anchor row ``[68]`` -> relative rows (NaN invalid)."""
    return _se3.relative(target, anchor, POSE_BLOCKS)


def compose(rel: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Inverse of :func:`relative` on the pose slots: ``p = p_t0 + dp``, ``R = GS(dR) R_t0`` (deployment)."""
    return _se3.compose(rel, anchor, POSE_BLOCKS)


def apply_table(x: np.ndarray, q01: np.ndarray, q99: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """``clip((x - q01) / (q99 - q01) * 2 - 1, -clip, clip)``; 2-D tables are per step (rows of ``x``)."""
    x = np.asarray(x, np.float64)
    lo, hi = (q01[:len(x)], q99[:len(x)]) if np.ndim(q01) == 2 else (q01, q99)
    y = (x - lo) / np.maximum(hi - lo, 1e-6) * 2.0 - 1.0
    return np.clip(y, -clip, clip)


def invert_table(y: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    y = np.asarray(y, np.float64)
    lo, hi = (q01[:len(y)], q99[:len(y)]) if np.ndim(q01) == 2 else (q01, q99)
    return (y + 1.0) / 2.0 * np.maximum(hi - lo, 1e-6) + lo


# --------------------------------------------------------------------------- export metadata


@functools.lru_cache(maxsize=None)
def _export_roots(version_root: str) -> tuple:
    path = Path(version_root) / "EXPORT.json"
    if not path.is_file():
        return ()
    roots = json.loads(path.read_text()).get("roots") or []
    pairs = [(os.path.normpath(str(r["root"])), str(r.get("robot_type"))) for r in roots]
    return tuple(sorted(pairs, key=lambda p: -len(p[0])))


@functools.lru_cache(maxsize=None)
def _export_root_types(version_root: str) -> dict:
    """root -> (robot type, rank in the longest-first order); the first of equal roots wins."""
    types = {}
    for rank, (root, rt) in enumerate(_export_roots(version_root)):
        types.setdefault(root, (rt, rank))
    return types


def robot_type_of(version_root, bucket: str) -> Optional[str]:
    """The robot type of the export root that holds ``bucket`` (``EXPORT.json`` roots; longest prefix).

    A lookup of the bucket path and its parents (an export has thousands of roots, and every bucket
    reader asks once).
    """
    types = _export_root_types(str(version_root))
    hit, b = types.get("."), os.path.normpath(bucket)
    while b:
        found = types.get(b)
        if found is not None:
            hit = found if hit is None or found[1] < hit[1] else hit
            break
        parent = os.path.dirname(b)
        if parent == b:
            break
        b = parent
    return None if hit is None else hit[0]


# --------------------------------------------------------------------------- reader


class EefBaseDeltaDataset(Phase2EefDataset):
    DATASET_NAME = "eef_base_delta"
    CONFIG_KEYS = (*Phase2EefDataset.CONFIG_KEYS, "hand_slots", "require_end_effector")

    def __init__(self, dataset_dir, *, cameras=None, gripper: bool = True, hand_slot_spec=None, hand_features=None,
                 hand_slots=None, modality: str = "video_action", source_id: Optional[str] = None, tactile=None,
                 state: bool = True, episode_filter=None, require_end_effector: bool = True, unify_action: bool = True,
                 unify_action_map=None, unify_state_map=None, **kwargs):
        if modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
        if not unify_action or unify_action_map is not None or unify_state_map is not None:
            raise ValueError("the eef_base_delta reader builds its own unified map (unify_action=true, no maps)")
        if hand_slot_spec or hand_features:
            raise ValueError("eef_base_delta: configure hands as hand_slots: [{spec, features, buckets}]")
        self.training_modality = modality
        self._has_action = modality != "video_tactile"
        self._use_state = bool(state) and self._has_action
        if ("tactile" in modality) != bool(tactile):
            raise ValueError(f"{modality}: a tactile store is needed exactly for tactile modalities")
        self._cam_spec = dict(cameras or {})
        if "head" not in self._cam_spec:
            raise ValueError("cameras.head is required (a key or a list of candidate keys)")
        self._gripper = bool(gripper) and self._has_action
        self._episode_filter = dict(episode_filter or {})
        self._hand_entries = []
        snap_dir = kwargs.get("snapshot_dir")
        for entry in (hand_slots or []) if self._has_action else []:
            entry = dict(entry)
            if "spec" not in entry or set(entry) - {"spec", "features", "buckets"} or \
                    set(dict(entry.get("features") or {})) != {"state", "action"}:
                raise ValueError(f"hand_slots entries are {{spec, features: {{state, action}}, buckets?}}, got {entry}")
            spec_ref = entry["spec"]
            spec_path = Path(spec_ref)
            if not spec_path.is_absolute() and not spec_path.exists() and snap_dir:
                candidate = Path(snap_dir) / spec_path
                if candidate.exists():
                    spec_ref = str(candidate)
            self._hand_entries.append((load_hand_slot_spec(spec_ref), dict(entry["features"]),
                                       re.compile(entry["buckets"]) if entry.get("buckets") else None))
        self._require_ee = bool(require_end_effector) and self._has_action
        self._hand_spec = None  # Phase2EefDataset's single-spec path stays off
        self._hand_features = {}
        self._hand_cols = None
        self._hand_slot_index = None
        self._k = {"left": 0, "right": 0}
        self._dst = list(range(WIDTH))
        self._rot_dims = list(ROT)
        self.ACTION_DIM = WIDTH
        cols = []
        if self._has_action:
            cols.append("episode_index")
            for s in ("action", "observation.state"):
                cols += [f"{s}.ee_base", f"{s}.ee_base_valid"]
        self.NEEDED_COLS = tuple(cols) or ("frame_index",)
        self._version_root = Path(kwargs.get("bucket_root") or Path(dataset_dir).parent)
        self._bucket_gripper = False
        self._robot_type = None
        self._fps_key = None
        self._group = None
        self._tables = None
        self._source_id = source_id
        self._tactile_cfg = dict(tactile or {})
        self._action_norm_stats = None
        self._proprio_norm_stats = None
        self.touch = None
        self.tactile_codec = None
        self.tactile_observation_shape = None
        super(Phase2EefDataset, self).__init__(dataset_dir, unify_action=True, unify_action_map=list(self._dst),
                                               unify_state_map=list(self._dst), **kwargs)

    # ----- bucket layout ----------------------------------------------------

    def _resolve_cameras(self, info: dict):
        feats = info.get("features", {})

        def pick(key):
            cand = self._cam_spec.get(key)
            if cand is None:
                return None
            for c in [cand] if isinstance(cand, str) else list(cand):
                name = c if c in feats or c.startswith("observation.") else f"observation.images.{c}"
                if feats.get(name, {}).get("dtype") == "video":
                    return name
            if key == "head":
                raise DataContractError(f"{self._dataset_dir}: none of the head cameras {cand} is a video feature")
            return None

        missing = [c for c in self.NEEDED_COLS if c not in feats and c != "frame_index"]
        if missing:
            raise DataContractError(f"{self._dataset_dir}: missing eef_base_flu features {missing}")
        self._robot_type = robot_type_of(self._version_root, self._snap_bucket)
        self._fps_key = f"{float(info['fps']):g}"
        if (
            self._robot_type is None
            and self._snap_mode == "load"
            and not (self._version_root / "EXPORT.json").is_file()
            and self._snap_src.stats
        ):
            group = (self._snap_src.stats.get("bucket_group") or {}).get(self._snap_bucket)
            if isinstance(group, str) and "@" in group:
                rt, fps_key = group.rsplit("@", 1)
                if fps_key == self._fps_key and rt and rt != "unknown":
                    self._robot_type = rt
        if self._has_action:
            self._bucket_gripper = self._gripper and all(c in feats for c in GRIPPER_COLS)
            if self._bucket_gripper:
                self.NEEDED_COLS = tuple(dict.fromkeys((*self.NEEDED_COLS, *GRIPPER_COLS)))
            self._select_hand(feats)
            if self._require_ee and not self._bucket_gripper and self._hand_cols is None:
                raise DataContractError(f"{self._snap_bucket}: no end effector (no gripper_open columns and no "
                                        "configured hand slot spec covers this bucket)")
        return pick("head"), pick("left_wrist"), pick("right_wrist")

    def _select_hand(self, feats: dict) -> None:
        names = list(dict.fromkeys([self._snap_bucket, self._snap_bucket.split("/")[0], os.path.basename(self._snap_bucket)]))
        for spec, features, rx in self._hand_entries:
            if rx is not None and not rx.search(self._snap_bucket):
                continue
            if spec.coverage_declared:
                hit = next((n for n in names if spec.covers(n)), None)
                if hit is None:
                    continue
            else:
                hit = self._snap_bucket
            layout = spec.layout(hit, self._robot_type)
            self._hand_cols = HandColumns(spec, layout, features, feats)
            self._k = dict(zip(("left", "right"), spec.dof))
            self._hand_slot_index = [b + 10 + np.asarray(off, dtype=np.int64)
                                     for (_, b), off in zip(SIDES, layout.offsets)]
            self.NEEDED_COLS = tuple(dict.fromkeys((*self.NEEDED_COLS, *self._hand_cols.columns)))
            return

    def _video_file_path(self, camera: str, chunk_index: int, file_index: int) -> Path:
        """The re-encoded tree (video_root) where it holds this bucket, the bucket's own video otherwise."""
        if self._snap_video_root is not None and not self._in_video_root():
            return LeRobotV2Compat._video_file_path(self, camera, chunk_index, file_index)
        if self._snap_video_root is not None and self._is_v2:
            # LeRobot v2.1 bucket (one video file per episode): the tree mirrors the same relative path.
            return self._snap_video_root / self._snap_bucket / self._video_path_template.format(
                episode_chunk=chunk_index, episode_index=file_index, video_key=camera)
        return super()._video_file_path(camera, chunk_index, file_index)

    def _in_video_root(self) -> bool:
        if getattr(self, "_video_root_has_bucket", None) is None:
            self._video_root_has_bucket = (self._snap_video_root / self._snap_bucket / "videos").is_dir()
        return self._video_root_has_bucket

    def group_key(self) -> str:
        return f"{self._robot_type or 'unknown'}@{self._fps_key}"

    def snapshot_reader_config(self) -> dict:
        cfg = super(Phase2EefDataset, self).snapshot_reader_config()
        cfg.update(modality=self.training_modality, action_representation=ACTION_MODE, anchor="chunk_start",
                   rotation="base_left_mul", raw_dim=WIDTH, unify_map=list(self._dst), gripper=self._gripper,
                   state=self._use_state, require_end_effector=self._require_ee,
                   hand_slots=[{"spec": s.spec_id, "sha256": s.sha256, "features": f, "buckets": rx.pattern if rx else None}
                               for s, f, rx in self._hand_entries])
        return cfg

    # ----- raw slots --------------------------------------------------------

    def _raw_slots(self, frame, stream: str, n: int) -> np.ndarray:
        """``[n, 68]`` absolute values of ``stream`` (``action`` / ``observation.state``), NaN where invalid."""
        out = np.full((n, WIDTH), np.nan, dtype=np.float32)
        ee = _matrix(frame[f"{stream}.ee_base"][:n], 18).astype(np.float32)
        ok = _matrix(frame[f"{stream}.ee_base_valid"][:n], 18).astype(bool)
        for i, (_, b) in enumerate(SIDES):
            blk = ee[:, 9 * i:9 * i + 9]
            good = ok[:, 9 * i:9 * i + 9].all(1) & np.isfinite(blk).all(1)
            out[good, b:b + 9] = blk[good]
        if self._bucket_gripper:
            g = _matrix(frame[f"{stream}.gripper_open"][:n], 2).astype(np.float32)
            gv = _matrix(frame[f"{stream}.gripper_open_valid"][:n], 2).astype(bool) & np.isfinite(g)
            for i, (_, b) in enumerate(SIDES):
                out[gv[:, i], b + 9] = g[gv[:, i], i]
        if self._hand_cols is not None:
            episodes = np.asarray(_matrix(frame["episode_index"][:n], 1)).reshape(-1)
            h = self._hand_cols.read(frame, "action" if stream == "action" else "state", n, episodes=episodes)
            at = 0
            for (side, _), idx in zip(SIDES, self._hand_slot_index):
                k = self._k[side]
                if k:
                    out[:, idx] = h[:, at:at + k]
                    at += k
        return out

    def _action_20d(self, win):
        if not self._has_action:
            return None
        # A window holds num_frames rows and num_frames - 1 action steps; all rows are read so that a hand action
        # taken from the next state keeps its last step.
        steps = min(len(win), self._num_frames - 1)
        target = self._raw_slots(win, "action", len(win))[:steps]
        rel = relative(target, self._raw_slots(win, "observation.state", 1)[0])
        return apply_table(rel, *self._tables["action"]).astype(np.float32)

    def _proprio_20d(self, win):
        if not self._use_state:
            return None
        return apply_table(self._raw_slots(win, "observation.state", 1), *self._tables["state"]).astype(np.float32)

    # ----- statistics -------------------------------------------------------

    def _load_stats(self, info: dict):
        if not self._has_action or self._snap_mode != "load":
            return None
        if self._normalize_mode != "quantile":
            raise ValueError("the eef_base_delta reader normalizes with its quantile tables (normalize_mode: quantile)")
        raw = self._snap_src.stats
        if raw is None or raw.get("schema") != SCHEMA:
            raise DataContractError(f"snapshot source {self._snap_source}: no {SCHEMA} stats.json")
        if int(raw["steps"]) != self._num_frames - 1:
            raise DataContractError(f"{self._snap_source}: statistics for {raw['steps']} steps, chunks have {self._num_frames - 1}")
        if raw["bucket_keys"].get(self._snap_bucket) != self.group_key():
            raise DataContractError(f"{self._snap_bucket}: group {self.group_key()} differs from the snapshot "
                                    f"({raw['bucket_keys'].get(self._snap_bucket)})")
        self._group = raw["bucket_group"][self._snap_bucket]
        g = raw["groups"][self._group]
        self._tables = {s: (np.asarray(g[s]["q01"], np.float64), np.asarray(g[s]["q99"], np.float64),
                            np.asarray(g[s]["clip"], np.float64)) for s in ("action", "state")}
        return {"group": self._group}

    @classmethod
    def _multibucket_wrapper(cls):
        return MultiEefBaseDeltaDataset


class MultiEefBaseDeltaDataset(MultiPhase2EefDataset):
    def compute_snapshot_stats(self):
        return compute_eef_base_delta_stats(self._buckets)

    @staticmethod
    def snapshot_normalizer_artifact(stats: dict):
        return None  # checkpoints export the tables (normalization_sources_for_config)

    def normalization_sources_for_config(self, config):
        """One ``{eef, eef_state}`` transform per statistics group, step-wise (``[T, 80]``), unused slots identity."""
        b0 = self._buckets[0]
        resolved = copy.deepcopy(dict(config))
        resolved.update(action_mode=ACTION_MODE, unify_action=True)
        if not b0._has_action:
            resolved["normalize_mode"] = None
            return {"unified80": dict(config=resolved, training_modality=self.training_modality, stats_path=None,
                                      stats_payload=None)}
        raw = b0._snap_src.stats
        used = {b._group for b in self._buckets}
        out = {}
        for name in sorted(used):
            payload = group_payload(raw, name)
            cfg = dict(resolved, normalize_mode="quantile", normalization_layout="unified_80_stepwise",
                       anchor="chunk_start", rotation="base_left_mul", statistics_group=name)
            valid = group_valid_slots(raw, name)
            if valid is not None:
                if not b0._use_state:   # state: false -- the reader feeds no proprio for this source
                    valid["eef_state"] = []
                cfg["unified_valid_slots"] = valid
            out[f"group_{re.sub(r'[^A-Za-z0-9_.@-]+', '_', name)}"] = dict(
                config=cfg, training_modality=self.training_modality, stats_path=None, stats_payload=payload)
        return out

    @classmethod
    def from_config(cls, config, split: str = "train"):
        return EefBaseDeltaDataset.from_config(config, split)


# --------------------------------------------------------------------------- deployment contract


def group_payload(raw: dict, group: str, model_dim: int = 80) -> dict:
    """``{eef, eef_state}`` model-space (``[T, 80]`` / ``[80]``) tables of one statistics group, as checkpoints save."""
    g = raw["groups"][group]
    payload = {}
    for key, s in (("eef", "action"), ("eef_state", "state")):
        q01, q99, clip = (np.asarray(g[s][f], np.float32) for f in ("q01", "q99", "clip"))
        pad = ((0, 0), (0, model_dim - WIDTH)) if q01.ndim == 2 else (0, model_dim - WIDTH)
        payload[key] = {"q01": np.pad(q01, pad, constant_values=-1.0), "q99": np.pad(q99, pad, constant_values=1.0),
                        "clip": np.pad(clip, (0, model_dim - WIDTH), constant_values=1.0)}
    return payload


def group_valid_slots(raw: dict, group: str) -> Optional[dict]:
    """``{eef, eef_state}`` slots with at least one valid value in the group's legal spans, or ``None``.

    The counts are taken on the statistics subsample, so a slot measured in a tiny share of a group could read 0.
    A slot the group never measures (no gripper on a dexterous hand, the absent arm of a single-arm robot)
    is always a masked zero in training; the serving contract reads these slots (``unified_valid_slots``)
    to keep such a slot out of the proprio and on the noise path of the action head, whatever a client
    puts there.
    """
    g = raw["groups"][group]
    if "state_valid_per_dim" not in g or "action_valid_per_dim" not in g:
        return None
    return {"eef": [i for i, n in enumerate(g["action_valid_per_dim"]) if int(n) > 0],
            "eef_state": [i for i, n in enumerate(g["state_valid_per_dim"]) if int(n) > 0]}


def action_contract_from_stats(raw: dict, group: str, *, model_dim: int = 80, source: Optional[str] = None):
    """The deployment :class:`~touchwam.serving.contract.ActionContract` of one statistics group of a snapshot's
    ``eef_base_delta_stats_v1`` statistics (``stats.json``), identical to what a checkpoint of this group serves.
    Checkpoints exported before the group's measured slots were recorded (no ``unified_valid_slots`` in their
    config) serve every mapped slot as active, so their ``contract_sha`` differs from this one.
    ``contract.save(path)`` writes the ``action_contract.json`` payload."""
    from touchwam.serving.contract import contract_from_config

    if raw.get("schema") != SCHEMA:
        raise DataContractError(f"expected {SCHEMA} statistics, got {raw.get('schema')!r}")
    if group not in raw["groups"]:
        raise DataContractError(f"statistics group {group!r} not in {sorted(raw['groups'])}")
    cfg = dict(action_mode=ACTION_MODE, normalize_mode="quantile", normalization_layout="unified_80_stepwise",
               unify_action=True, anchor="chunk_start", rotation="base_left_mul", statistics_group=group)
    valid = group_valid_slots(raw, group)
    if valid is not None:
        cfg["unified_valid_slots"] = valid
    return contract_from_config(cfg, group_payload(raw, group, model_dim), model_dim=model_dim,
                                horizon=int(raw["steps"]), source=source)


# --------------------------------------------------------------------------- statistics


def _quantiles(x: np.ndarray):
    """Per column q01 / q99; degenerate columns get +-0.5 around the median, never-valid ones -1 / 1."""
    q01, q99 = np.full(x.shape[1], -1.0), np.full(x.shape[1], 1.0)
    degenerate = []
    for j in range(x.shape[1]):
        col = x[:, j][np.isfinite(x[:, j])]
        if len(col) < 2:
            continue
        lo, hi = np.quantile(col, 0.01), np.quantile(col, 0.99)
        if hi - lo < 1e-4:
            m = float(np.median(col))
            lo, hi = m - 0.5, m + 0.5
            degenerate.append(j)
        q01[j], q99[j] = lo, hi
    return q01, q99, degenerate


def _step_quantile(v: np.ndarray, floor: float) -> np.ndarray:
    """q99 over axis 0 of ``[m, T, d]`` (NaN excluded), floored; columns without data -> 1."""
    t, d = v.shape[1:]
    out = np.ones((t, d))
    for i in range(t):
        for j in range(d):
            col = v[:, i, j]
            col = col[np.isfinite(col)]
            if len(col):
                out[i, j] = max(float(np.quantile(col, 0.99)), floor)
    return out


def finish_group(dp, dev, state, action, steps: int) -> dict:
    """Tables of one group from anchored relative samples and absolute samples (see the module docstring)."""
    a_q01, a_q99 = np.tile(-1.0, (steps, WIDTH)), np.tile(1.0, (steps, WIDTH))
    clip = np.ones(WIDTH)
    s_dp = _step_quantile(np.abs(dp), DP_FLOOR)  # [T, 6]
    s_rot = _step_quantile(dev, ROT_FLOOR)  # [T, 2]
    for j, d in enumerate(XYZ):
        a_q01[:, d], a_q99[:, d], clip[d] = -s_dp[:, j], s_dp[:, j], REL_CLIP
    for side in range(2):
        for i in range(6):
            d = ROT[6 * side + i]
            a_q01[:, d], a_q99[:, d], clip[d] = ID6[i] - s_rot[:, side], ID6[i] + s_rot[:, side], REL_CLIP
    for d in GRIPS:
        a_q01[:, d], a_q99[:, d] = 0.0, 1.0
    h_q01, h_q99, h_deg = _quantiles(action[:, HANDS])
    a_q01[:, HANDS], a_q99[:, HANDS] = h_q01, h_q99
    s_q01, s_q99 = np.full(WIDTH, -1.0), np.full(WIDTH, 1.0)
    dims = XYZ + HANDS
    q01, q99, s_deg = _quantiles(state[:, dims])
    s_q01[dims], s_q99[dims] = q01, q99
    for d in GRIPS:
        s_q01[d], s_q99[d] = 0.0, 1.0
    with np.errstate(invalid="ignore"):
        over_dp = np.abs(dp) / s_dp[None] > REL_CLIP
        over_rot = dev / s_rot[None] > REL_CLIP
    n_dp, n_rot = np.isfinite(dp).sum(0), np.isfinite(dev).sum(0)
    f_dp = np.where(n_dp > 0, (over_dp & np.isfinite(dp)).sum(0) / np.maximum(n_dp, 1), 0.0)
    f_rot = np.where(n_rot > 0, (over_rot & np.isfinite(dev)).sum(0) / np.maximum(n_rot, 1), 0.0)
    names = [f"{side}_{a}" for side, _ in SIDES for a in "xyz"]
    flagged = [dict(step=int(k), dim=names[j], fraction=round(float(f_dp[k, j]), 5))
               for k, j in zip(*np.nonzero(f_dp > CLIP_REPORT))]
    flagged += [dict(step=int(k), dim=f"{SIDES[j][0]}_rot", fraction=round(float(f_rot[k, j]), 5))
                for k, j in zip(*np.nonzero(f_rot > CLIP_REPORT))]
    return {
        "action": {"q01": a_q01.tolist(), "q99": a_q99.tolist(), "clip": clip.tolist()},
        "state": {"q01": s_q01.tolist(), "q99": s_q99.tolist(), "clip": np.ones(WIDTH).tolist()},
        "anchors": int(len(dp)), "valid_anchors_per_step": {"pose": n_rot.tolist()},
        "state_valid_per_dim": np.isfinite(state).sum(0).tolist(), "action_valid_per_dim": np.isfinite(action).sum(0).tolist(),
        "scale": {"dp": s_dp.tolist(), "rot": s_rot.tolist()},
        "clip_fraction": {"dp": np.round(f_dp, 6).tolist(), "rot": np.round(f_rot, 6).tolist()},
        "clipped_over_threshold": flagged,
        "degenerate_dims": {"action_hand": [HANDS[j] for j in h_deg], "state": [dims[j] for j in s_deg]},
    }


def _anchored(S: np.ndarray, A: np.ndarray, rows: np.ndarray, limit: np.ndarray, steps: int):
    """dp ``[m, T, 6]`` and rotation deviation ``[m, T, 2]`` of anchors at file rows ``rows``."""
    m = len(rows)
    idx = rows[:, None] + np.arange(steps)[None]
    inside = idx <= limit[:, None]
    idx = np.minimum(idx, len(A) - 1)
    dp = np.full((m, steps, 6), np.nan, np.float32)
    dev = np.full((m, steps, 2), np.nan, np.float32)
    for j, (_, b) in enumerate(SIDES):
        a = S[rows, b:b + 9].astype(np.float64)
        t = A[idx, b:b + 9].astype(np.float64)
        aok = np.isfinite(a).all(1)
        ok = np.isfinite(t).all(-1) & inside & aok[:, None]
        if not ok.any():
            continue
        r0 = rot_matrices(np.where(aok[:, None], a[:, 3:9], ID6))
        rt = rot_matrices(np.where(ok[..., None], t[..., 3:9], ID6))
        r6 = rot6d(rt @ np.swapaxes(r0, -1, -2)[:, None])
        dp[:, :, 3 * j:3 * j + 3] = np.where(ok[..., None], t[..., :3] - a[:, None, :3], np.nan)
        dev[:, :, j] = np.where(ok, np.abs(r6 - ID6).max(-1), np.nan)
    return dp, dev


def _job(bucket: EefBaseDeltaDataset, chunk: int, file: int, spans, p_anchor: float, p_sample: float, seed, steps):
    table = bucket._load_data_table(chunk, file)
    frame = {c: table.column(c) for c in table.column_names}
    n = table.num_rows
    S = bucket._raw_slots(frame, "observation.state", n)
    A = bucket._raw_slots(frame, "action", n)
    rng = np.random.default_rng(seed)
    rows, limit, s_rows, a_rows = [], [], [], []
    for off, s, e in spans:
        off, s, e = int(off), int(s), int(e)
        if e - s >= 2:  # anchors t0 in [s, e - 2] (windows of at least two frames)
            t0 = np.arange(s, e - 1)
            t0 = t0[rng.random(len(t0)) < p_anchor]
            rows.append(off + t0)
            limit.append(np.full(len(t0), off + e - 2))
            a = np.arange(off + s, off + e - 1)  # action rows (targets inside the span)
            a_rows.append(a[rng.random(len(a)) < p_sample])
        st = np.arange(off + s, off + e)
        s_rows.append(st[rng.random(len(st)) < p_sample])
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    limit = np.concatenate(limit) if limit else np.zeros(0, np.int64)
    dp, dev = _anchored(S, A, rows, limit, steps)
    s_idx = np.concatenate(s_rows) if s_rows else np.zeros(0, np.int64)
    a_idx = np.concatenate(a_rows) if a_rows else np.zeros(0, np.int64)
    return dp, dev, S[s_idx], A[a_idx]


def compute_eef_base_delta_stats(buckets: List[EefBaseDeltaDataset], seed: int = 0, workers: int = 16) -> Optional[dict]:
    b0 = buckets[0]
    if not b0._has_action:
        return None
    steps = b0._num_frames - 1
    keys = {b._snap_bucket: b.group_key() for b in buckets}
    jobs, anchors, rows = [], Counter(), Counter()
    for bi, b in enumerate(buckets):
        for (chunk, file), g in b._eps_df.groupby(["data/chunk_index", "data/file_index"]):
            spans = list(zip(g["_data_row_offset"], g["_valid_start"], g["_valid_end"]))
            anchors[keys[b._snap_bucket]] += int(sum(max(0, int(e) - int(s) - 1) for _, s, e in spans))
            rows[keys[b._snap_bucket]] += int(sum(int(e) - int(s) for _, s, e in spans))
            jobs.append((bi, int(chunk), int(file), spans))

    def run(j):
        bi, chunk, file, spans = j
        k = keys[buckets[bi]._snap_bucket]
        p_a = min(1.0, ANCHOR_CAP / max(anchors[k], 1))
        p_s = min(1.0, SAMPLE_CAP / max(rows[k], 1))
        return k, _job(buckets[bi], chunk, file, spans, p_a, p_s, [seed, bi, chunk, file], steps)

    parts = defaultdict(list)
    with ThreadPoolExecutor(workers) as pool:
        for k, res in pool.map(run, jobs):
            parts[k].append(res)

    def cat(ps, i, shape):
        arrs = [p[i] for p in ps if len(p[i])]
        return np.concatenate(arrs) if arrs else np.zeros(shape, np.float32)

    def finish(ps):
        return finish_group(cat(ps, 0, (0, steps, 6)), cat(ps, 1, (0, steps, 2)), cat(ps, 2, (0, WIDTH)),
                            cat(ps, 3, (0, WIDTH)), steps)

    groups, bucket_group = {}, {}
    small = [k for k in parts if anchors[k] < MIN_GROUP_ANCHORS]
    for k in sorted(parts):
        if k not in small:
            groups[k] = finish(parts[k])
    if small or not groups:
        groups["*"] = finish([p for k in sorted(parts) for p in parts[k]])
    for b, k in keys.items():
        bucket_group[b] = k if k in groups else "*"
    return {
        "schema": SCHEMA, "action_mode": ACTION_MODE, "anchor": "chunk_start", "rotation": "base_left_mul",
        "steps": steps, "raw_dim": WIDTH, "unify_map": list(range(WIDTH)),
        "group_anchors": dict(anchors), "small_groups_pooled": sorted(small),
        "groups": groups, "bucket_keys": keys, "bucket_group": bucket_group,
        "population": ("anchors t0 of the legal snapshot spans with a window of >= 2 frames (cap "
                       f"{ANCHOR_CAP} per group); step k valid where t0 + k + 1 stays in the span and both poses are "
                       f"valid; absolute samples: span rows (state) and span rows but the last (targets), cap {SAMPLE_CAP}"),
    }
