"""Bench2Dex tasks for the phase-2 TouchWAM model (unified encoder, frame-aligned touch).

Same release, windows, video and prompts as ``bench2dex_touchwam_native`` (one window = 33 video rows
at 20 Hz, 9 frames every 4 rows, 32 commanded actions ``a[t0 .. t0+31]``, proprio ``s[t0]``). What
changes is what the phase-2 model was pretrained on:

Actions (``action_space``), raw 58-D = per hand ``[xyz, rot6d (columns 0 then 1), 20 Sharpa joints]``
in the common robot root ``link_0`` (X forward, Y left, Z up), mapped to the 80-D slots by the
release's unify map (the slots of the phase-2 hand_slots vocabulary: same URDF, same joint order):

- ``relative`` (as phase 2): ``dp = p[t0+k] - p_s[t0]``, ``dR = R[t0+k] R_s[t0]^T`` as rot6d; joints absolute.
- ``absolute`` (as the earlier Bench2Dex fine-tunes): the commanded pose itself; joints absolute.

Normalization (quantile tables, ``y = clip((x - q01) / (q99 - q01) * 2 - 1, -c, c)``), fitted on the
train split of every task of the release (pooled, as before), written by :func:`write_stats`:

    relative dp       per (step, dim): q01 = -s, q99 = s, s = q99(|dp|)             c = 2
    relative rot6d    per (step, hand): I -/+ s, s = q99(max |rot6d(dR) - I|)       c = 2
    absolute xyz      per dim quantiles of the targets, shared by every step        c = 2
    absolute rot6d    unchanged (q01 = -1, q99 = 1)                                 c = 2
    joints            per dim quantiles of the targets, shared by every step        c = 1
    proprio           xyz / joints per dim quantiles, rot6d unchanged               c = 1

``joint_range=min_max`` (stats --joint-range min_max): joints and proprio xyz / joints use the training
minimum and maximum instead of q01 / q99, so no recorded value is clipped (a per-task release has joints
that rest for 98 % of the frames and move only at the grasp: their q01..q99 band was the rest pose alone);
a dimension whose range is below 1e-4 gets median -/+ 0.5 (as the phase-2 pretraining). Written into the
same q01 / q99 fields, so the reader and deployment are unchanged.

The action table is per step ([32, 58]); deployment unnormalizes the full 32-step chunk with it and, for
``relative``, composes the pose with the proprio of the request (:func:`compose58`).

Other robots (per-task ``bench2dex_touchwam_native_v3`` releases): the raw vector is
``[L pose9, L hand k_L, R pose9, R hand k_R]`` (release embodiment). ``hand_slots`` picks the hand slots:

- ``release`` (default, the earlier fine-tunes): the release's unify map (Sharpa: named slots; other
  hands: active joints front-aligned in order).
- ``named``: each active joint goes to the slot of its anatomical position (thumb CMC, index MCP, ...)
  with the direction sign of ``bench2dex_hand_slots.json`` (from the hand slot table, the same slot
  vocabulary as the phase-2 pretraining hand_slots specs). Signed values are what the model sees:
  the reader multiplies hand joints by the sign before statistics and normalization; deployment
  multiplies the proprio it sends and the actions it receives by the same sign (``raw_joint_sign`` in the
  export metadata). Sharpa's named slots equal its release map, all signs +1.

Touch (``tactile.future_clock=dataset``, ``future_target=streaming``, fps 20): history = native rows
t0-3 .. t0; one future frame at every future video frame (rows t0+4, ..., t0+32); the streaming target of
a future row r is the history clip r-3 .. r. Encoder-resolution maps are delivered as uint8.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.nn import functional as F

from touchwam import pose_delta
from touchwam.data.bases import BaseDataset
from touchwam.data.bench2dex_tactile import Bench2DexTactileMixture, CAMERAS, _decode_rgb
from touchwam.data.bench2dex_touchwam import NativeTactileStore
from touchwam.data.transforms.multiview import assemble_multiview_layout
from touchwam.data.utils.normalization import apply_normalization
from touchwam.data.utils.unify_action import map_to_unify, parse_unify_spec

SCHEMA = "bench2dex_phase2_stats_v1"
DATASET_TYPE = "bench2dex_touchwam_phase2"
ACTION_SPACES = ("relative", "absolute")
HAND_SLOT_MODES = ("release", "named")
SLOT_TABLE = Path(__file__).with_name("bench2dex_hand_slots.json")
SHARPA = "multi_iiwa7_with_sharpa"
LEFT_HAND_SLOT, RIGHT_POSE_SLOT, RIGHT_HAND_SLOT = 10, 34, 44
STEPS = 32
RAW = 58                             # Sharpa dual-hand layout
HANDS = (0, 29)                      # raw offset of each Sharpa hand block (pose 9 + joints 20)
ID6 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])          # rot6d of the identity
POSE_CLIP, JOINT_CLIP = 2.0, 1.0
DP_FLOOR = ROT_FLOOR = 1e-3
FPS = 20
HISTORY_ROWS = np.arange(-3, 1)
FUTURE_ROWS = np.arange(4, 33, 4)
VIDEO_ROWS = np.arange(0, 33, 4)


# --------------------------------------------------------------------------- layout


def _ranges(indices):
    out, start = [], None
    for i, value in enumerate(indices):
        if start is None:
            start = value
        if i + 1 == len(indices) or indices[i + 1] != value + 1:
            out.append(f"{start}-{value}")      # "12-12", not "12": Hydra would read a bare number as int
            start = None
    return out


class Layout:
    """Raw vector of one release (pose blocks, hand joints, sign) and its 80-D slot map."""

    def __init__(self, manifest, hand_slots="release"):
        if hand_slots not in HAND_SLOT_MODES:
            raise ValueError(f"hand_slots must be one of {HAND_SLOT_MODES}, got {hand_slots!r}")
        emb = manifest.get("embodiment")
        release_map = list(manifest.get("unify_action_map") or [])
        if emb is None:                                   # Sharpa layout (no embodiment record)
            self.robot_key, k = SHARPA, (20, 20)
        else:
            self.robot_key, k = emb["robot_key"], tuple(emb["hand_dofs"])
            if emb.get("unify_action_map") != release_map:
                raise ValueError("Release embodiment and unify map disagree")
        self.raw_dim = 18 + k[0] + k[1]
        self.hands = (0, 9 + k[0])
        self.xyz = [b + i for b in self.hands for i in range(3)]
        self.rot = [b + 3 + i for b in self.hands for i in range(6)]
        self.pose = sorted(self.xyz + self.rot)
        self.joints = [i for i in range(self.raw_dim) if i not in self.pose]
        self.sign = np.ones(self.raw_dim)
        self.hand_slots = hand_slots
        if hand_slots == "release" or self.robot_key == SHARPA:
            self.unify_map = release_map
            self.semantics = (emb or {}).get("hand_slot_semantics", "sharpa_named_22_joint_pretrained_slots")
        else:
            table = json.loads(SLOT_TABLE.read_text())
            if table.get("schema") != "bench2dex_hand_slots_v1" or self.robot_key not in table["robots"]:
                raise ValueError(f"No named hand slots for {self.robot_key}")
            dst = []
            for side, base, pose_slot in (("left", LEFT_HAND_SLOT, 0), ("right", RIGHT_HAND_SLOT, RIGHT_POSE_SLOT)):
                rows = table["robots"][self.robot_key]["sides"][side]
                names = emb["sides"][side]["hand_joints"]
                if [r[0] for r in rows] != list(names):
                    raise ValueError(f"{self.robot_key} {side}: slot table joints differ from the release")
                first = self.hands[0 if side == "left" else 1] + 9
                dst += list(range(pose_slot, pose_slot + 9)) + [base + r[1] for r in rows]
                self.sign[first:first + len(rows)] = [r[2] for r in rows]
            if len(set(dst)) != len(dst) or len(dst) != self.raw_dim or max(dst) >= 80:
                raise ValueError("Invalid named slot map")
            self.unify_map = _ranges(dst)
            self.semantics = "bench2dex_hand_slots_v1_named"
        if len(parse_unify_spec(self.unify_map)) != self.raw_dim:
            raise ValueError("Slot map width differs from the raw vector")
        if self.robot_key == SHARPA and (self.raw_dim != RAW or self.hands != HANDS):
            raise ValueError("Expected the 58-D two-hand Sharpa release")

    def signed(self, rows):
        """Raw rows -> the model's hand joint orientation (the sign is its own inverse)."""
        return np.asarray(rows) * self.sign.astype(np.asarray(rows).dtype)

    def record(self):
        return dict(robot_key=self.robot_key, hand_slots=self.hand_slots, hand_slot_semantics=self.semantics,
                    unify_action_map=list(self.unify_map), raw_joint_sign=self.sign.astype(int).tolist())


# --------------------------------------------------------------------------- geometry


def relative58(target, anchor):
    """Absolute rows ``[n, 58]`` and the absolute proprio ``[58]`` -> relative pose rows (joints unchanged)."""
    return pose_delta.relative(target, anchor, HANDS)


def compose58(rel, anchor):
    """Inverse of :func:`relative58`: ``p = p_t0 + dp``, ``R = GS(dR) R_t0`` (deployment)."""
    return pose_delta.compose(rel, anchor, HANDS)


def targets(actions, states, start, space, hands=HANDS):
    """Raw action chunk of the window that starts at ``start`` in ``space``."""
    chunk = np.asarray(actions[start:start + STEPS], np.float64)
    return pose_delta.relative(chunk, states[start], hands) if space == "relative" else chunk


# --------------------------------------------------------------------------- statistics


def _windows(store, split, task_name=None):
    """``(episode, start)`` of every training window of the release (all tasks, or one)."""
    out = []
    for source, e in store.episodes.items():
        if e["split"] != split or (task_name is not None and e["task_name"] != task_name):
            continue
        for a, b in e["segments"]:
            out += [(source, s) for s in range(a, b - STEPS)]
    return out


def _numeric(store, source, layout):
    """Actions and states of one episode, hand joints signed as the model sees them."""
    e = store.episodes[source]
    p = store.prepared_root / e["numeric"]
    if _sha256(p) != e["numeric_sha256"]:
        raise ValueError(f"Action/state values changed: {p}")
    with np.load(p, allow_pickle=False) as z:
        action, state = z["action"], z["state"]
    if action.shape[1] != layout.raw_dim or state.shape[1] != layout.raw_dim:
        raise ValueError(f"{p}: raw width {action.shape[1]} differs from the release layout {layout.raw_dim}")
    return layout.signed(action), layout.signed(state)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


JOINT_RANGES = ("quantile", "min_max")
DEGENERATE = 1e-4


def _range(values, mode):
    """Per-dimension (low, high) of ``values`` [N, D]: q01 / q99 or min / max with the degenerate fallback."""
    if mode == "quantile":
        return np.quantile(values, 0.01, axis=0), np.quantile(values, 0.99, axis=0)
    lo, hi = values.min(0), values.max(0)
    flat = hi - lo < DEGENERATE
    med = np.median(values, axis=0)
    return np.where(flat, med - 0.5, lo), np.where(flat, med + 0.5, hi)


def fit_stats(store, space, *, max_windows=60000, seed=0, hand_slots="release", task_name=None,
              joint_range="quantile"):
    """Quantile tables of one action space on the train split of the release (pooled tasks, or one task)."""
    if space not in ACTION_SPACES:
        raise ValueError(f"action_space must be one of {ACTION_SPACES}")
    if joint_range not in JOINT_RANGES:
        raise ValueError(f"joint_range must be one of {JOINT_RANGES}")
    layout = Layout(store.meta, hand_slots)
    RAW, HANDS, XYZ, ROT, POSE, JOINTS = (layout.raw_dim, layout.hands, layout.xyz, layout.rot, layout.pose,
                                          layout.joints)
    windows = _windows(store, "train", task_name)
    rng = np.random.default_rng(seed)
    if len(windows) > max_windows:
        windows = [windows[i] for i in np.sort(rng.choice(len(windows), max_windows, replace=False))]
    by_source = {}
    for source, start in windows:
        by_source.setdefault(source, []).append(start)
    chunks, states = [], []
    for source, starts in by_source.items():
        actions, state = _numeric(store, source, layout)
        for start in starts:
            chunks.append(targets(actions, state, start, space, HANDS))
            states.append(state[start])
    x = np.stack(chunks)                 # [W, 32, RAW]
    s = np.stack(states)                 # [W, RAW]
    if not np.isfinite(x).all() or not np.isfinite(s).all():
        raise ValueError("Non-finite actions or states inside the training windows")
    q01 = np.empty((STEPS, RAW))
    q99 = np.empty((STEPS, RAW))
    flat = x.reshape(-1, RAW)
    jq01, jq99 = _range(flat[:, JOINTS], joint_range)
    q01[:, JOINTS], q99[:, JOINTS] = jq01, jq99
    if space == "relative":
        sp = np.maximum(np.quantile(np.abs(x[:, :, XYZ]), 0.99, axis=0), DP_FLOOR)        # [32, 6]
        q01[:, XYZ], q99[:, XYZ] = -sp, sp
        for b in HANDS:
            dev = np.abs(x[:, :, b + 3:b + 9] - ID6).max(-1)                               # [W, 32]
            sr = np.maximum(np.quantile(dev, 0.99, axis=0), ROT_FLOOR)[:, None]            # [32, 1]
            q01[:, b + 3:b + 9], q99[:, b + 3:b + 9] = ID6 - sr, ID6 + sr
    else:
        q01[:, XYZ] = np.quantile(flat[:, XYZ], 0.01, axis=0)
        q99[:, XYZ] = np.quantile(flat[:, XYZ], 0.99, axis=0)
        q01[:, ROT], q99[:, ROT] = -1.0, 1.0
    clip = np.full(RAW, JOINT_CLIP)
    clip[POSE] = POSE_CLIP
    sq01, sq99 = np.quantile(s, 0.01, axis=0), np.quantile(s, 0.99, axis=0)
    if joint_range == "min_max":
        keep = sorted(XYZ + JOINTS)
        sq01[keep], sq99[keep] = _range(s[:, keep], joint_range)
    sq01[ROT], sq99[ROT] = -1.0, 1.0
    y = np.clip((x - q01) / np.maximum(q99 - q01, 1e-6) * 2 - 1, -clip, clip)
    clipped = (np.abs((x - q01) / np.maximum(q99 - q01, 1e-6) * 2 - 1) > clip).mean(0)
    block = lambda lo, hi: {"q01": lo.astype(np.float32), "q99": hi.astype(np.float32),
                            "min": lo.astype(np.float32), "max": hi.astype(np.float32),
                            "mean": ((lo + hi) / 2).astype(np.float32), "std": ((hi - lo) / 2).astype(np.float32)}
    meta = {"schema": SCHEMA, "action_space": space, "manifest_sha256": store.digest,
            "windows": int(len(x)), "steps": STEPS, "raw_dim": RAW, "clip": clip.tolist(),
            "clipped_share_per_step": clipped.mean(1).round(5).tolist(),
            "normalized_abs_mean": float(np.abs(y).mean()),
            "tasks": sorted({e["task_name"] for e in store.episodes.values()
                             if task_name is None or e["task_name"] == task_name}), "seed": seed,
            **({"layout": layout.record()} if hand_slots != "release" or task_name is not None else {}),
            **({"joint_range": joint_range} if joint_range != "quantile" else {})}
    return {"eef": block(q01, q99), "eef_state": block(sq01, sq99), "bench2dex_phase2": meta}


def write_stats(manifest_path, space, out, *, source_root=None, max_windows=60000, seed=0, hand_slots="release",
                task_name=None, joint_range="quantile"):
    from touchwam.data.utils.stats_io import save_stats_dict

    store = NativeTactileStore(manifest_path, source_root=source_root)
    stats = fit_stats(store, space, max_windows=max_windows, seed=seed, hand_slots=hand_slots, task_name=task_name,
                      joint_range=joint_range)
    save_stats_dict(out, stats)
    return stats


def load_stats(path, store, space, layout):
    from touchwam.data.utils.stats_io import load_stats_dict

    stats = load_stats_dict(path)
    meta = stats.get("bench2dex_phase2", {})
    if meta.get("schema") != SCHEMA or meta.get("action_space") != space or meta.get("manifest_sha256") != store.digest:
        raise ValueError(f"{path}: statistics of another release or action space ({meta.get('action_space')})")
    saved = meta.get("layout")
    if (saved or {}).get("hand_slots", "release") != layout.hand_slots or (
            saved is not None and (saved["unify_action_map"] != layout.unify_map
                                   or saved["raw_joint_sign"] != layout.sign.astype(int).tolist())):
        raise ValueError(f"{path}: statistics of another hand slot layout")
    if meta.get("raw_dim") != layout.raw_dim:
        raise ValueError(f"{path}: statistics of another raw width")
    return stats


# --------------------------------------------------------------------------- dataset


class Bench2DexPhase2Dataset(BaseDataset):
    training_modality = "video_action_tactile"
    tactile_observation_shape = (224, 224)
    action_dim = 80

    def __init__(self, store, *, split, task_name, action_space, stats_path, height=384, width=320,
                 text_cache_dir=None, hand_slots="release", proprio_history=None):
        if split not in ("train", "val"):
            raise ValueError("Unknown split")
        self.store, self.height, self.width, self.action_space = store, height, width, action_space
        self.layout = Layout(store.meta, hand_slots)
        # Proprio history (model.architecture.proprio_history): rows t0 - k * stride_rows, k = 1..lags, clamped to
        # the first row of the window's segment (deployment repeats the first state of the episode the same way).
        self.history_lags = None
        if proprio_history:
            ph = dict(proprio_history)
            self.history_lags = int(ph["stride_rows"]) * np.arange(1, int(ph["lags"]) + 1)
        self.normalization_stats_path = str(Path(stats_path).resolve())
        self.stats = load_stats(self.normalization_stats_path, store, action_space, self.layout)
        a, s = self.stats["eef"], self.stats["eef_state"]
        self._q01, self._q99 = np.asarray(a["q01"], np.float64), np.asarray(a["q99"], np.float64)
        self._clip = np.asarray(self.stats["bench2dex_phase2"]["clip"], np.float64)
        self._state_stats = {"q01": np.asarray(s["q01"]), "q99": np.asarray(s["q99"])}
        self._text_cache = None
        if text_cache_dir:
            from touchwam.data.utils.encode_cache import TextCache
            self._text_cache = TextCache(text_cache_dir, store)
        self.episodes = [(source, e) for source, e in store.episodes.items()
                         if e["split"] == split and (task_name is None or e["task_name"] == task_name)]
        self.numeric, self.windows, self.offsets = [], [], [0]
        for idx, (source, e) in enumerate(self.episodes):
            self.numeric.append(_numeric(store, source, self.layout))
            for a0, b0 in e["segments"]:
                count = max(0, b0 - a0 - STEPS)
                if count:
                    self.windows.append((idx, a0))
                    self.offsets.append(self.offsets[-1] + count)
        if len(self) == 0:
            raise ValueError("Empty task/split")
        self.dst = parse_unify_spec(self.layout.unify_map)
        self.training_data_contract = {
            "dataset_type": DATASET_TYPE, "split": split, "task_name": task_name, "manifest_sha256": store.digest,
            "action_space": action_space, "normalization_sha256": _sha256(self.normalization_stats_path),
            "unify_action_map": list(self.layout.unify_map), **self.layout.record(), "training_modality": self.training_modality, "tactile_fps": FPS,
            "tactile_history_rows": HISTORY_ROWS.tolist(), "future_tactile_rows": FUTURE_ROWS.tolist(),
            "tactile_observation_shape": [224, 224]}
        if self.history_lags is not None:
            self.training_data_contract["proprio_history_rows"] = (-self.history_lags).tolist()

    def __len__(self):
        return self.offsets[-1]

    def normalize_action(self, raw):
        y = (raw - self._q01) / np.maximum(self._q99 - self._q01, 1e-6) * 2.0 - 1.0
        return np.clip(y, -self._clip, self._clip).astype(np.float32)

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        seg = bisect.bisect_right(self.offsets, index) - 1
        idx, first = self.windows[seg]
        start = first + index - self.offsets[seg]
        source, ep = self.episodes[idx]
        actions, states = self.numeric[idx]
        action = self.normalize_action(targets(actions, states, start, self.action_space, self.layout.hands))
        rows = [start]
        if self.history_lags is not None:
            rows += np.maximum(start - self.history_lags, first).tolist()
        state = apply_normalization(states[rows], self._state_stats, "quantile").astype(np.float32)
        action, am = map_to_unify(action, self.dst, unify_dim=80)
        state, sm = map_to_unify(state, self.dst, unify_dim=80)
        with h5py.File(self.store.source_path(source), "r") as h:
            video = [assemble_multiview_layout({c: _decode_rgb(h[f"cameras/{c}/rgb"][t]) for c in CAMERAS},
                                               CAMERAS, self.height, self.width) for t in start + VIDEO_ROWS]
            touch = read_touch(self.store, source, start, h)
        cached = {}
        if self._text_cache is not None:
            cached["text_embed"], cached["text_len"] = self._text_cache.get(ep["prompt"])
        return {**touch, **cached, "video": video, "vace_video": None, "first_frame_image": [video[0]],
                "video_mask": torch.ones(len(VIDEO_ROWS), dtype=torch.bool), "action": torch.from_numpy(action),
                "action_mask": torch.from_numpy(np.broadcast_to(am, action.shape).copy()),
                "proprio": torch.from_numpy(state),
                "proprio_mask": torch.from_numpy(np.broadcast_to(sm, state.shape).copy()),
                "prompt": ep["prompt"]}


def read_touch(store, source, start, h):
    """Frame-aligned regional touch of the window at ``start`` (see the module docstring)."""
    ep = store.episodes[source]
    segment = next(((a, b) for a, b in ep["segments"] if a <= start and start + STEPS < b), None)
    if segment is None:
        raise ValueError("Tactile window crosses a valid segment boundary")
    first = segment[0]
    n = len(store.sites)
    hist = start + HISTORY_ROWS
    fut = start + FUTURE_ROWS
    ctx = (fut[:, None] + HISTORY_ROWS[None]).reshape(-1)          # frame-major [F*H]
    hv = hist >= first
    rows = np.unique(np.r_[hist[hv], fut, ctx])
    raw = np.empty((len(rows), n, 240, 240), np.uint8)
    for i, site in enumerate(store.sites):
        ds = h[f"robot/tactile/tacmap/{site}"]
        if ds.dtype != np.uint8 or ds.shape[1:] != (240, 240):
            raise ValueError("Native tacmap schema changed")
        for j, row in enumerate(rows):             # one gzip frame per chunk: read each row once
            raw[j, i] = ds[int(row)]
    pick = lambda r: raw[np.searchsorted(rows, r)]
    raw_h = np.zeros((4, n, 240, 240), np.uint8)
    raw_h[hv] = pick(hist[hv])
    raw_f, raw_c = pick(fut), pick(ctx)

    def labels(x):
        t = x.shape[0]
        return F.interpolate(torch.from_numpy(x).reshape(t * n, 1, 240, 240).float() / 255,
                             (32, 32), mode="area").reshape(t, n, 1, 32, 32)

    def observation(x, valid=None):
        out = np.zeros((x.shape[0], n, 1, 224, 224), np.uint8)
        for t in range(x.shape[0]):
            if valid is not None and not valid[t]:
                continue
            for i in range(n):
                out[t, i, 0] = cv2.resize(x[t, i], (224, 224), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(out)

    ht = HISTORY_ROWS.astype(np.float32) / FPS
    ft = FUTURE_ROWS.astype(np.float32) / FPS
    hvalid = np.broadcast_to(hv[:, None], (4, n)).copy()
    return {
        "training_modality": "video_action_tactile",
        "tactile_maps": labels(raw_h), "tactile_valid": torch.from_numpy(hvalid),
        "future_tactile_maps": labels(raw_f), "future_tactile_valid": torch.ones(len(fut), n, dtype=torch.bool),
        "tactile_observation_maps": observation(raw_h, hv),
        "future_tactile_observation_maps": observation(raw_c),
        "future_tactile_context_valid": torch.ones(len(ctx), n, dtype=torch.bool),
        "tactile_observation_shape": (224, 224),
        "tactile_observation_spatial_valid": torch.ones(n, 1, 224, 224, dtype=torch.bool),
        "tactile_spatial_valid": torch.ones(n, 1, 32, 32, dtype=torch.bool),
        "tactile_query_mask": torch.ones(len(fut), n, dtype=torch.bool),
        "tactile_layout_present": torch.ones(n, dtype=torch.bool),
        "tactile_region_names": list(store.regions), "tactile_sensor_names": ["bench2dex_sim"] * n,
        "tactile_encoder_names": ["SharpaWave"] * n, "tactile_codec": "tactile_intensity_v1",
        "tactile_fps": FPS, "tactile_native_fps": FPS,
        "tactile_history_times_s": torch.from_numpy(ht),
        "future_tactile_times_s": torch.from_numpy(ft),
        "tactile_history_source_times_s": torch.from_numpy(np.where(hv, ht, np.nan).astype(np.float32)),
        "future_tactile_source_times_s": torch.from_numpy(ft.copy()),
    }


class Bench2DexPhase2Mixture(Bench2DexTactileMixture):
    training_modality = "video_action_tactile"
    tactile_observation_shape = (224, 224)

    def encode_cache_prompts(self):
        return self.datasets[0].store.encode_cache_prompts()

    def encode_cache_text_signature(self):
        return self.datasets[0].store.encode_cache_text_signature()

    @classmethod
    def from_config(cls, config, split="train"):
        space = config.get("action_space")
        if space not in ACTION_SPACES:
            raise ValueError(f"dataloader.action_space must be one of {ACTION_SPACES}, got {space!r}")
        if config.get("normalize_mode") != "quantile" or config.get("action_mode") != "eef":
            raise ValueError("bench2dex_touchwam_phase2 uses normalize_mode=quantile and action_mode=eef")
        store = NativeTactileStore(config["manifest_path"], source_root=config.get("source_root"))
        hand_slots = config.get("hand_slots") or "release"
        layout = Layout(store.meta, hand_slots)
        if list(config.get("unify_action_map") or []) != layout.unify_map or \
                list(config.get("unify_state_map") or []) != layout.unify_map:
            raise ValueError(f"dataloader unify maps must equal the {hand_slots} slot map {layout.unify_map} "
                             "(deployment reads them)")
        names = sorted({e["task_name"] for e in store.episodes.values()})
        if config.get("task_name") is not None:
            names = [config["task_name"]]
        datasets = [Bench2DexPhase2Dataset(store, split=split, task_name=n, action_space=space,
                                           stats_path=config["stats_path"], height=config.get("height", 384),
                                           width=config.get("width", 320), text_cache_dir=config.get("text_cache_dir"),
                                           hand_slots=hand_slots, proprio_history=config.get("proprio_history"))
                    for n in names]
        result = cls(datasets, names, seed=config.get("seed", 42), split=split)
        result.training_data_contract = {
            "dataset_type": DATASET_TYPE, "split": split, "manifest_sha256": store.digest, "action_space": space,
            **({"hand_layout": layout.record()} if hand_slots != "release" else {}),
            "task_contracts": [d.training_data_contract for d in datasets], "source_root": str(store.source_root),
            "sampling_algorithm": "equal_task_full_permutations_v1", "seed": config.get("seed", 42)}
        return result


def main():
    parser = argparse.ArgumentParser(description="Fit the phase-2 Bench2Dex action statistics")
    parser.add_argument("command", choices=["stats"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--action-space", choices=ACTION_SPACES, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-root")
    parser.add_argument("--max-windows", type=int, default=60000)
    parser.add_argument("--hand-slots", choices=HAND_SLOT_MODES, default="release")
    parser.add_argument("--task", help="fit one task of a multi-task release")
    parser.add_argument("--joint-range", choices=JOINT_RANGES, default="quantile")
    parser.add_argument("--print-map", action="store_true", help="print the slot map and sign, write nothing")
    args = parser.parse_args()
    if args.print_map:
        print(json.dumps(Layout(json.loads(Path(args.manifest).read_text()), args.hand_slots).record()))
        return
    stats = write_stats(args.manifest, args.action_space, args.out, source_root=args.source_root,
                        max_windows=args.max_windows, hand_slots=args.hand_slots, task_name=args.task,
                        joint_range=args.joint_range)
    print(json.dumps(stats["bench2dex_phase2"], indent=1))


if __name__ == "__main__":
    main()
