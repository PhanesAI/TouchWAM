"""DexJoCo LeRobot v3 tasks for the phase-2 TouchWAM model (video + action, relative/absolute EEF).

Adapts the 11 DexJoCo MuJoCo dexterous-manipulation tasks (5 bimanual + 6 single-arm right Franka +
Wonik Allegro 16-DoF hands, 30 Hz LeRobot v3.0) to TouchWAM phase-2 conventions:

Canonical 50-D raw vector (always left block first, right block second, FLU world/base frame):

    [0..8]    left EEF pose   [x, y, z, rot6d (cols 0 then 1)]
    [9..24]   left Allegro    16 joints in TouchWAM semantic hand-slot order
    [25..33]  right EEF pose  [x, y, z, rot6d (cols 0 then 1)]
    [34..49]  right Allegro   16 joints in TouchWAM semantic hand-slot order

Mapped into the 80-D unified vector via ``DEXJOCO_UNIFY_MAP``:

    ["0-8", "10-12", "14-26", "34-42", "44-46", "48-60"]

which aligns every Allegro joint with the 24-slot ``dexhand_slot_spec_v1`` vocabulary
(``touchwam.tactile.registry.HAND_SLOT_NAMES``):

    offset  slot             Allegro right (raw idx, sign)   Allegro left (raw idx, sign)
    ------  ---------------  ------------------------------  -----------------------------
      0     thumb_CMC_FE     thj0 (12, +1)                   thj0 (12, +1)
      1     thumb_CMC_AA     thj1 (13, +1)                   thj1 (13, +1)
      2     thumb_MCP_FE     thj2 (14, +1)                   thj2 (14, +1)
      4     thumb_IP         thj3 (15, +1)                   thj3 (15, +1)
      5     index_MCP_FE     ffj1 ( 1, +1)                   ffj1 ( 9, +1)
      6     index_MCP_AA     ffj0 ( 0, +1)                   ffj0 ( 8, -1)
      7     index_PIP        ffj2 ( 2, +1)                   ffj2 (10, +1)
      8     index_DIP        ffj3 ( 3, +1)                   ffj3 (11, +1)
      9     middle_MCP_FE    mfj1 ( 5, +1)                   mfj1 ( 5, +1)
     10     middle_MCP_AA    mfj0 ( 4, +1)                   mfj0 ( 4, -1)
     11     middle_PIP       mfj2 ( 6, +1)                   mfj2 ( 6, +1)
     12     middle_DIP       mfj3 ( 7, +1)                   mfj3 ( 7, +1)
     13     ring_MCP_FE      rfj1 ( 9, +1)                   rfj1 ( 1, +1)
     14     ring_MCP_AA      rfj0 ( 8, +1)                   rfj0 ( 0, -1)
     15     ring_PIP         rfj2 (10, +1)                   rfj2 ( 2, +1)
     16     ring_DIP         rfj3 (11, +1)                   rfj3 ( 3, +1)

Two DexJoCo hardware/simulator quirks handled here:
1. DexJoCo stores ``allegro_right`` as ``[ff, mf, rf, th]`` and ``allegro_left`` as
   ``[rf, mf, ff, th]`` (index and ring swapped on the left hand).
2. ``ffj0/mfj0/rfj0`` share ``axis="0 0 1"`` in both palm frames, so ``+j0`` swings radially
   (toward the thumb) on the right hand and ulnarly (away from the thumb) on the left hand;
   negating left ``j0`` aligns both hands to the same anatomical abduction sign.
3. Single-arm tasks operate the right Franka + right Allegro hand: their data occupies the
   right block ``[25..49]`` (unified ``34-42, 44-46, 48-60``) while the left block ``[0..24]``
   stays zeroed and masked (``action_mask=False``, ``proprio_mask=False``), and the wrist
   camera sits in the bottom-right L-shape multiview slot.

Actions (``action_space``):
- ``relative`` (phase-2 default): ``dp = p[t0+k] - p_s[t0]``, ``dR = R[t0+k] R_s[t0]^T``
  as rot6d (``k = 0..31``); finger joints stay absolute.
- ``absolute``: absolute FLU pose + finger joints.

Normalization (quantile tables, identical to ``bench2dex_phase2.py``):
    relative dp       per (step, dim): q01 = -s, q99 = s, s = max(q99(|dp|), 1e-3), c = 2
    relative rot6d    per (step, hand): I -/+ s, s = max(q99(max|rot6d(dR) - I|), 1e-3), c = 2
    absolute xyz      per-dim quantiles shared across steps, c = 2
    absolute rot6d    [-1, 1], c = 2
    joints            per-dim quantiles shared across steps, c = 1
    proprio           xyz / joints per-dim quantiles, rot6d [-1, 1], c = 1
"""
from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from touchwam.data.bases import BaseDataset
from touchwam.data.transforms.multiview import assemble_multiview_layout
from touchwam.data.transforms.video import VideoColorJitter, color_jitter_enabled
from touchwam.data.utils.encode_cache import TEXT_MAX_LENGTH, TextCache, digest as cache_digest
from touchwam.data.utils.lerobotv3 import (
    compute_file_local_offsets,
    load_episodes_parquet,
    parse_info_json,
)
from touchwam.data.utils.normalization import apply_normalization
from touchwam.data.utils.unify_action import UNIFY_DIM, map_to_unify, parse_unify_spec
from touchwam.data.utils.video_io import decode_video_frames

logger = logging.getLogger(__name__)

SCHEMA = "dexjoco_phase2_stats_v1"
DATASET_TYPE = "dexjoco_phase2"
ACTION_SPACES = ("relative", "absolute")
SAMPLING_STRATEGIES = ("equal_task", "proportional")

STEPS = 32
VIDEO_ROWS = np.arange(0, 33, 4)
FPS = 30
HISTORY_ROWS = np.array([-3, -2, -1, 0], dtype=np.int64)
FUTURE_ROWS = np.arange(4, STEPS + 1, 4, dtype=np.int64)
STREAMING_CTX_OFFSETS = (FUTURE_ROWS[:, None] + HISTORY_ROWS[None]).reshape(-1)
HISTORY_TIMES_S = (HISTORY_ROWS.astype(np.float32) / FPS)
FUTURE_TIMES_S = (FUTURE_ROWS.astype(np.float32) / FPS)

from touchwam.dexjoco_tactile import (
    CONTACT3_SHAPE,
    default_tactile_params,
    dexjoco_pad_names,
    dexjoco_region_names,
    encode_contact3_frames,
    encode_points_frames,
)
from touchwam.dexjoco_geometry import (  # noqa: F401
    ALLEGRO_SLOT_OFFSETS,
    DEXJOCO_UNIFY_MAP,
    HANDS,
    ID6,
    JOINTS,
    LEFT_HAND_INV_PERM,
    LEFT_HAND_PERM,
    LEFT_HAND_SIGN,
    LEFT_SLICE,
    POSE,
    RAW,
    RIGHT_HAND_INV_PERM,
    RIGHT_HAND_PERM,
    RIGHT_HAND_SIGN,
    RIGHT_SLICE,
    ROT,
    XYZ,
    active_pose_offsets,
    canonical50_state_mask,
    canonical50_to_dexjoco_action,
    compose50,
    dexjoco_action_to_canonical50,
    dexjoco_state_to_canonical50,
    relative50,
)

POSE_CLIP, JOINT_CLIP = 2.0, 1.0
DP_FLOOR = ROT_FLOOR = 1e-3

_TOP_CAMERA_CANDIDATES = (
    "observation.images.random_camera",
    "observation.images.ego",
    "observation.images.front",
    "observation.images.ego_right",
)


def targets(actions: np.ndarray, states: np.ndarray, start: int, space: str, dual_arm: bool) -> np.ndarray:
    """Raw 50-D action chunk of the window that starts at ``start`` in ``space``."""
    chunk = np.asarray(actions[start : start + STEPS], dtype=np.float64)
    return relative50(chunk, states[start], dual_arm) if space == "relative" else chunk


# --------------------------------------------------------------------------- task discovery & I/O



_H5_CACHE_MAX = 64
_H5_CACHE_PID: int = -1
_H5_CACHE: "OrderedDict[str, object]" = OrderedDict()

_REGIME_LEROBOT_TO_TACTILE = {
    "dexjoco_lerobot_datasets": "dexjoco_raw_datasets",
    "dexjoco_lerobot_datasets_rand_full": "dexjoco_raw_datasets_rand_full",
}


def _get_cached_h5(h5_path: str):
    """Per-process LRU cache of open read-only h5py.File handles (fork-safe via PID check)."""
    global _H5_CACHE_PID
    import h5py

    pid = os.getpid()
    if _H5_CACHE_PID != pid:
        _H5_CACHE.clear()
        _H5_CACHE_PID = pid

    handle = _H5_CACHE.get(h5_path)
    if handle is not None:
        _H5_CACHE.move_to_end(h5_path)
        return handle

    handle = h5py.File(h5_path, "r")
    _H5_CACHE[h5_path] = handle
    if len(_H5_CACHE) > _H5_CACHE_MAX:
        _, old = _H5_CACHE.popitem(last=False)
        try:
            old.close()
        except Exception:
            pass
    return handle


def _resolve_tactile_task_alignment(
    tactile_root: Path,
    dataset_root: Path,
    task_name: str,
    ep_lengths: Sequence[int],
    dual_arm: bool,
    alignment_index_path: Optional[str | Path] = None,
) -> List[Tuple[str, int, int, bool]]:
    """Resolve verified ``(h5_path, raw_offset, raw_len, succeed)`` per LeRobot episode."""
    import h5py

    tactile_root = Path(tactile_root)
    regime_lr = dataset_root.name

    # Locate optional precomputed alignment index JSON.
    idx_candidates = []
    if alignment_index_path is not None:
        idx_candidates.append(Path(alignment_index_path))
    idx_candidates.extend([
        tactile_root / "lerobot_alignment_index_v1.json",
        tactile_root.parent / "lerobot_alignment_index_v1.json",
    ])
    idx_file = next((c for c in idx_candidates if c.is_file()), None)

    entries = None
    tactile_task_dir = None
    if idx_file is not None:
        payload = json.loads(idx_file.read_text())
        regimes = payload.get("regimes") or {}
        reg_entry = regimes.get(regime_lr)
        if reg_entry is None:
            # Support /dev/shm or renamed copies: infer regime from tactile_root or dataset_root name.
            inferred = (
                "dexjoco_lerobot_datasets_rand_full"
                if ("rand_full" in regime_lr or "rand_full" in tactile_root.name)
                else "dexjoco_lerobot_datasets"
            )
            reg_entry = regimes.get(inferred)
        if reg_entry and task_name in (reg_entry.get("tasks") or {}):
            entries = reg_entry["tasks"][task_name]
            subdir = reg_entry.get("tactile_subdir")
            if (tactile_root / task_name).is_dir():
                tactile_task_dir = tactile_root / task_name
            elif subdir and (tactile_root / subdir / task_name).is_dir():
                tactile_task_dir = tactile_root / subdir / task_name
            elif subdir and (idx_file.parent / subdir / task_name).is_dir():
                tactile_task_dir = idx_file.parent / subdir / task_name

    if tactile_task_dir is None:
        if (tactile_root / task_name).is_dir():
            tactile_task_dir = tactile_root / task_name
        else:
            mapped = _REGIME_LEROBOT_TO_TACTILE.get(regime_lr)
            if mapped and (tactile_root / mapped / task_name).is_dir():
                tactile_task_dir = tactile_root / mapped / task_name
            else:
                raise FileNotFoundError(
                    f"Cannot find DexJoCo tactile directory for task={task_name!r} under {tactile_root}"
                )

    out: List[Tuple[str, int, int, bool]] = []
    if entries is not None:
        if len(entries) != len(ep_lengths):
            raise ValueError(
                f"{task_name}: alignment index has {len(entries)} episodes != LeRobot {len(ep_lengths)}"
            )
        for ei, (entry, lr_len) in enumerate(zip(entries, ep_lengths)):
            if entry.get("mode") != "slice":
                raise ValueError(f"{task_name} ep {ei}: unsupported alignment mode {entry.get('mode')!r}")
            if int(entry["lr_len"]) != int(lr_len):
                raise ValueError(
                    f"{task_name} ep {ei}: alignment index lr_len={entry['lr_len']} != LeRobot {lr_len}"
                )
            offset = int(entry["offset"])
            raw_len = int(entry["raw_len"])
            if offset < 0 or offset + int(lr_len) > raw_len:
                raise ValueError(f"{task_name} ep {ei}: invalid offset={offset} for raw_len={raw_len}, lr_len={lr_len}")
            hp = tactile_task_dir / str(entry["h5"])
            if not hp.is_file():
                raise FileNotFoundError(f"Missing tactile HDF5: {hp}")
            out.append((str(hp), offset, raw_len, bool(entry.get("succeed", True))))
    else:
        h5_files = sorted(tactile_task_dir.glob("*.h5"))
        if len(h5_files) != len(ep_lengths):
            raise ValueError(
                f"{task_name}: found {len(h5_files)} HDF5 files in {tactile_task_dir} != LeRobot {len(ep_lengths)}"
            )
        for ei, (hp, lr_len) in enumerate(zip(h5_files, ep_lengths)):
            with h5py.File(hp, "r") as h:
                raw_len = int(h["tactile/net_force"].shape[0])
                succeed = bool(h.attrs.get("succeed", True))
            offset = raw_len - int(lr_len)
            if offset < 0:
                raise ValueError(f"{task_name} ep {ei}: HDF5 len {raw_len} < LeRobot len {lr_len} ({hp.name})")
            out.append((str(hp), offset, raw_len, succeed))

    # Verify pad_name registry order on the first episode so left/right pads can never be misordered.
    expected_pads = dexjoco_pad_names(dual_arm)
    with h5py.File(out[0][0], "r") as h:
        actual_pads = [
            x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in h["tactile/pad_name"][:]
        ]
    if actual_pads != expected_pads:
        raise ValueError(f"{task_name}: tactile pad_name order mismatch: got {actual_pads[:4]}..., expected {expected_pads[:4]}...")
    return out


_AV_CONTAINER_CACHE_MAX = 64
_AV_CONTAINER_CACHE_PID: int = -1
_AV_CONTAINER_CACHE: "OrderedDict[str, object]" = OrderedDict()


def _get_cached_av_container(video_path: str):
    """Per-process LRU cache of open PyAV containers (fork-safe via PID check)."""
    global _AV_CONTAINER_CACHE_PID
    import av
    from touchwam.data.utils import video_io

    pid = os.getpid()
    if _AV_CONTAINER_CACHE_PID != pid:
        _AV_CONTAINER_CACHE.clear()
        _AV_CONTAINER_CACHE_PID = pid

    container = _AV_CONTAINER_CACHE.get(video_path)
    if container is not None:
        _AV_CONTAINER_CACHE.move_to_end(video_path)
        return container

    container = av.open(video_path, options={"hwaccel": "none"})
    stream = container.streams.video[0]
    threads = getattr(video_io, "_decode_threads", None)
    if threads is not None:
        stream.thread_count = threads
    _AV_CONTAINER_CACHE[video_path] = container
    if len(_AV_CONTAINER_CACHE) > _AV_CONTAINER_CACHE_MAX:
        _, old = _AV_CONTAINER_CACHE.popitem(last=False)
        try:
            old.close()
        except Exception:
            pass
    return container


def _decode_video_frames_cached(video_path: str, frame_indices: List[int], height: int, width: int) -> list:
    """Bit-exact cached-container keyframe-aware decode for short-GOP DexJoCo AV1 videos.

    Falls back to ``video_io.decode_video_frames`` if any target frame is missed.
    """
    if not frame_indices:
        return []
    from PIL import Image

    try:
        container = _get_cached_av_container(video_path)
        stream = container.streams.video[0]
        if not (stream.frames and stream.duration and stream.frames > 0):
            return decode_video_frames(video_path, frame_indices, height, width)
        pts_per_frame = stream.duration / stream.frames
        origin = stream.start_time or 0
        idx_map = {}
        for tidx in frame_indices:
            container.seek(max(0, origin + int(tidx * pts_per_frame)), stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                abs_idx = int(round((frame.pts - origin) / pts_per_frame))
                if abs_idx == tidx:
                    idx_map[tidx] = frame.to_image()
                    break
                if abs_idx > tidx:
                    break
        if len(idx_map) == len(frame_indices):
            return [idx_map[i].resize((width, height), Image.LANCZOS) for i in frame_indices]
    except Exception:
        _AV_CONTAINER_CACHE.pop(video_path, None)
    return decode_video_frames(video_path, frame_indices, height, width)


def discover_tasks(dataset_root: str | Path, tasks: Optional[Sequence[str]] = None) -> List[str]:
    """Return sorted DexJoCo LeRobot task folder names under ``dataset_root``."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"DexJoCo dataset_root not found: {root}")
    found = sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and (p / "meta" / "info.json").is_file()
    )
    if not found:
        raise ValueError(f"No LeRobot v3 tasks (meta/info.json) found under {root}")
    if tasks is None:
        return found
    wanted = list(tasks)
    missing = [t for t in wanted if t not in found]
    if missing:
        raise ValueError(f"Requested DexJoCo tasks {missing} not found under {root}; available: {found}")
    return wanted


def resolve_task_cameras(info: dict) -> Tuple[str, str, str]:
    """Resolve ``(top, bottom_left, bottom_right)`` LeRobot feature keys for one DexJoCo task."""
    features = info.get("features", {})
    top = next((k for k in _TOP_CAMERA_CANDIDATES if k in features), None)
    if top is None:
        raise ValueError(f"No supported top camera in features: {sorted(features)}")
    if "observation.images.wrist_left" in features and "observation.images.wrist_right" in features:
        return (top, "observation.images.wrist_left", "observation.images.wrist_right")
    if "observation.images.wrist" in features:
        # Single-arm DexJoCo uses the right arm/hand -> place wrist in bottom-right slot.
        return (top, "__missing_left__", "observation.images.wrist")
    raise ValueError(f"Unrecognized wrist camera layout in features: {sorted(features)}")


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _task_digest(dataset_root: Path, task_names: Sequence[str]) -> str:
    """Stable digest of the selected task set (meta/info.json + episode metadata)."""
    entries = []
    for name in sorted(task_names):
        tdir = dataset_root / name
        info_sha = _sha256_file(tdir / "meta" / "info.json")
        ep_files = sorted((tdir / "meta" / "episodes").rglob("*.parquet"))
        ep_shas = [(str(p.relative_to(tdir)), _sha256_file(p)) for p in ep_files]
        entries.append([name, info_sha, ep_shas])
    return cache_digest(entries)


def _load_task_prompts(task_dir: Path) -> dict[int, str]:
    """Read ``meta/tasks.parquet`` into ``{task_index: prompt_str}``."""
    p = task_dir / "meta" / "tasks.parquet"
    if not p.is_file():
        raise FileNotFoundError(f"Missing tasks.parquet: {p}")
    df = pq.read_table(p).to_pandas()
    if "task_index" not in df.columns:
        raise ValueError(f"{p}: missing task_index column")
    if "task" in df.columns:
        return {int(row["task_index"]): str(row["task"]) for _, row in df.iterrows()}
    # LeRobot v3 writes prompt strings as the pandas index (__index_level_0__).
    return {int(row["task_index"]): str(idx) for idx, row in df.iterrows()}


def _load_episodes_with_offsets(task_dir: Path):
    eps_df = load_episodes_parquet(task_dir)
    eps_df["_data_row_offset"] = compute_file_local_offsets(eps_df, "data/chunk_index", "data/file_index")
    return eps_df


def _load_task_numeric(task_dir: Path, info: dict, eps_df) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], bool]:
    """Load per-episode canonical 50-D ``(actions, states)`` float64 arrays for one task."""
    act_dim = int(info["features"]["action"]["shape"][0])
    state_dim = int(info["features"]["observation.state"]["shape"][0])
    if (act_dim, state_dim) == (44, 46):
        dual_arm = True
    elif (act_dim, state_dim) == (22, 23):
        dual_arm = False
    else:
        raise ValueError(f"{task_dir}: unsupported (action_dim, state_dim)={(act_dim, state_dim)}")

    data_path_tpl = info["data_path"]
    table_cache: dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def get_file_arrays(chunk_idx: int, file_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (chunk_idx, file_idx)
        if key not in table_cache:
            path = task_dir / data_path_tpl.format(chunk_index=chunk_idx, file_index=file_idx)
            tbl = pq.read_table(path, columns=["action", "observation.state"])
            raw_a = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)
            raw_s = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)
            table_cache[key] = (
                dexjoco_action_to_canonical50(raw_a, dual_arm=dual_arm),
                dexjoco_state_to_canonical50(raw_s, dual_arm=dual_arm),
            )
        return table_cache[key]

    episodes_numeric: List[Tuple[np.ndarray, np.ndarray]] = []
    for _, row in eps_df.iterrows():
        c_idx = int(row["data/chunk_index"])
        f_idx = int(row["data/file_index"])
        off = int(row["_data_row_offset"])
        length = int(row["length"])
        a_all, s_all = get_file_arrays(c_idx, f_idx)
        episodes_numeric.append((a_all[off : off + length], s_all[off : off + length]))
    return episodes_numeric, dual_arm


# --------------------------------------------------------------------------- statistics


def _safe_quantiles_1d(arr: np.ndarray, valid_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-column (q01, q99) over rows where ``valid_mask[:, j]`` is True; inactive -> (-1, 1)."""
    d = arr.shape[1]
    q01 = np.full(d, -1.0, dtype=np.float64)
    q99 = np.full(d, 1.0, dtype=np.float64)
    for j in range(d):
        vals = arr[valid_mask[:, j], j]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 2:
            continue
        lo, hi = float(np.quantile(vals, 0.01)), float(np.quantile(vals, 0.99))
        if hi - lo < 1e-4:
            m = float(np.median(vals))
            lo, hi = m - 0.5, m + 0.5
        q01[j], q99[j] = lo, hi
    return q01, q99


def fit_stats(
    dataset_root: str | Path,
    space: str,
    *,
    tasks: Optional[Sequence[str]] = None,
    max_windows: int = 120000,
    seed: int = 0,
) -> dict:
    """Fit pooled step-wise quantile tables on DexJoCo LeRobot tasks for ``space``."""
    if space not in ACTION_SPACES:
        raise ValueError(f"action_space must be one of {ACTION_SPACES}, got {space!r}")
    root = Path(dataset_root)
    task_names = discover_tasks(root, tasks)

    task_data = []
    all_windows: List[Tuple[int, int, int]] = []  # (task_i, ep_i, start)
    for ti, name in enumerate(task_names):
        tdir = root / name
        info = parse_info_json(tdir)
        eps_df = _load_episodes_with_offsets(tdir)
        numeric, dual_arm = _load_task_numeric(tdir, info, eps_df)
        task_data.append((name, numeric, dual_arm))
        for ei, (acts, _states) in enumerate(numeric):
            n_win = max(0, len(acts) - STEPS)
            for start in range(n_win):
                all_windows.append((ti, ei, start))

    if not all_windows:
        raise ValueError(f"No valid {STEPS}-step windows found under {root} for tasks {task_names}")

    rng = np.random.default_rng(seed)
    if len(all_windows) > max_windows:
        pick = rng.choice(len(all_windows), size=max_windows, replace=False)
        windows = [all_windows[int(i)] for i in sorted(pick)]
    else:
        windows = all_windows

    n_w = len(windows)
    x = np.empty((n_w, STEPS, RAW), dtype=np.float64)
    s = np.empty((n_w, RAW), dtype=np.float64)
    w_valid = np.zeros((n_w, RAW), dtype=bool)
    for i, (ti, ei, start) in enumerate(windows):
        _, numeric, dual_arm = task_data[ti]
        acts, states = numeric[ei]
        x[i] = targets(acts, states, start, space, dual_arm)
        s[i] = states[start]
        w_valid[i, RIGHT_SLICE] = True
        if dual_arm:
            w_valid[i, LEFT_SLICE] = True

    q01 = np.full((STEPS, RAW), -1.0, dtype=np.float64)
    q99 = np.full((STEPS, RAW), 1.0, dtype=np.float64)

    # Finger joints: shared across steps, computed over valid rows only.
    flat_x = x.reshape(-1, RAW)
    flat_valid = np.repeat(w_valid, STEPS, axis=0)
    jq01, jq99 = _safe_quantiles_1d(flat_x[:, JOINTS], flat_valid[:, JOINTS])
    q01[:, JOINTS] = jq01
    q99[:, JOINTS] = jq99

    if space == "relative":
        for b in HANDS:
            side_rows = w_valid[:, b]
            if not side_rows.any():
                continue
            # Per (step, xyz_dim): zero-centered symmetric scale q99(|dp|)
            sp = np.maximum(np.quantile(np.abs(x[side_rows, :, b : b + 3]), 0.99, axis=0), DP_FLOOR)
            q01[:, b : b + 3], q99[:, b : b + 3] = -sp, sp
            # Per (step, hand): symmetric scale around identity rot6d
            dev = np.abs(x[side_rows, :, b + 3 : b + 9] - ID6).max(-1)  # [W_side, 32]
            sr = np.maximum(np.quantile(dev, 0.99, axis=0), ROT_FLOOR)[:, None]  # [32, 1]
            q01[:, b + 3 : b + 9], q99[:, b + 3 : b + 9] = ID6 - sr, ID6 + sr
    else:
        xyz_lo, xyz_hi = _safe_quantiles_1d(flat_x[:, XYZ], flat_valid[:, XYZ])
        q01[:, XYZ], q99[:, XYZ] = xyz_lo, xyz_hi
        q01[:, ROT], q99[:, ROT] = -1.0, 1.0

    clip = np.full(RAW, JOINT_CLIP, dtype=np.float64)
    clip[POSE] = POSE_CLIP

    sq01, sq99 = _safe_quantiles_1d(s, w_valid)
    sq01[ROT], sq99[ROT] = -1.0, 1.0

    # Measure normalized distribution & clipped share on valid dimensions only.
    y_unclipped = (x - q01) / np.maximum(q99 - q01, 1e-6) * 2.0 - 1.0
    y = np.clip(y_unclipped, -clip, clip)
    valid_3d = np.broadcast_to(w_valid[:, None, :], y.shape)
    clipped_flags = (np.abs(y_unclipped) > clip) & valid_3d
    denom_per_step = np.maximum(valid_3d.sum(axis=(0, 2)), 1)
    clipped_per_step = (clipped_flags.sum(axis=(0, 2)) / denom_per_step).round(5).tolist()
    norm_abs_mean = float(np.abs(y[valid_3d]).mean())

    def make_block(lo: np.ndarray, hi: np.ndarray) -> dict:
        return {
            "q01": lo.astype(np.float32),
            "q99": hi.astype(np.float32),
            "min": lo.astype(np.float32),
            "max": hi.astype(np.float32),
            "mean": ((lo + hi) / 2.0).astype(np.float32),
            "std": ((hi - lo) / 2.0).astype(np.float32),
        }

    meta = {
        "schema": SCHEMA,
        "action_space": space,
        "dataset_root": str(root.resolve()),
        "dataset_digest": _task_digest(root, task_names),
        "tasks": list(task_names),
        "windows": int(n_w),
        "total_available_windows": int(len(all_windows)),
        "steps": STEPS,
        "raw_dim": RAW,
        "unify_map": list(DEXJOCO_UNIFY_MAP),
        "clip": clip.tolist(),
        "clipped_share_per_step": clipped_per_step,
        "normalized_abs_mean": norm_abs_mean,
        "seed": int(seed),
    }
    return {"eef": make_block(q01, q99), "eef_state": make_block(sq01, sq99), "dexjoco_phase2": meta}


def write_stats(
    dataset_root: str | Path,
    space: str,
    out: str | Path,
    *,
    tasks: Optional[Sequence[str]] = None,
    max_windows: int = 120000,
    seed: int = 0,
) -> dict:
    from touchwam.data.utils.stats_io import save_stats_dict

    stats = fit_stats(dataset_root, space, tasks=tasks, max_windows=max_windows, seed=seed)
    save_stats_dict(out, stats)
    return stats


def load_stats(path: str | Path, space: str, requested_tasks: Sequence[str]) -> dict:
    from touchwam.data.utils.stats_io import load_stats_dict

    stats = load_stats_dict(path)
    meta = stats.get("dexjoco_phase2", {})
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unexpected schema {meta.get('schema')!r}, expected {SCHEMA!r}")
    if meta.get("action_space") != space:
        raise ValueError(f"{path}: stats action_space={meta.get('action_space')!r} != {space!r}")
    if int(meta.get("raw_dim", -1)) != RAW or int(meta.get("steps", -1)) != STEPS:
        raise ValueError(f"{path}: incompatible stats shape (raw_dim={meta.get('raw_dim')}, steps={meta.get('steps')})")
    covered = set(meta.get("tasks") or [])
    missing = [t for t in requested_tasks if t not in covered]
    if missing:
        raise ValueError(f"{path}: stats cover {sorted(covered)}, missing requested tasks {missing}")
    return stats


# --------------------------------------------------------------------------- dataset


class DexJoCoPhase2TaskDataset(BaseDataset):
    """Single DexJoCo LeRobot v3 task in TouchWAM phase-2 format (VA or VAT)."""

    training_modality = "video_action"
    tactile_codec = None
    tactile_observation_shape = None
    action_dim = UNIFY_DIM
    DEPLOY_ACTION_MODE = "eef"

    def __init__(
        self,
        task_dir: str | Path,
        *,
        task_name: str,
        action_space: str,
        stats: dict,
        stats_path: str,
        height: int = 384,
        width: int = 320,
        color_jitter: Optional[dict] = None,
        text_cache: Optional[TextCache] = None,
        tactile_root: Optional[str | Path] = None,
        tactile_representation: str = "contact3",
        tactile_force_scale: Optional[float] = None,
        tactile_sensor_name: Optional[str] = None,
        tactile_encoder_name: Optional[str] = None,
        tactile_map_size: int = 32,
        tactile_require_succeed: bool = False,
        tactile_alignment_index: Optional[str | Path] = None,
    ):
        self.task_dir = Path(task_dir)
        self.task_name = str(task_name)
        self.action_space = str(action_space)
        self.height = int(height)
        self.width = int(width)
        self.normalization_stats_path = str(Path(stats_path).resolve())
        self.stats = stats

        a, s = stats["eef"], stats["eef_state"]
        self._q01 = np.asarray(a["q01"], dtype=np.float64)
        self._q99 = np.asarray(a["q99"], dtype=np.float64)
        self._clip = np.asarray(stats["dexjoco_phase2"]["clip"], dtype=np.float64)
        self._state_stats = {"q01": np.asarray(s["q01"], dtype=np.float64), "q99": np.asarray(s["q99"], dtype=np.float64)}
        self._text_cache = text_cache
        self._color_jitter = VideoColorJitter.from_config(color_jitter) if color_jitter_enabled(color_jitter) else None

        self.info = parse_info_json(self.task_dir)
        self.fps = int(round(float(self.info["fps"])))
        if self.fps != FPS:
            raise ValueError(f"{self.task_dir}: expected fps={FPS}, got {self.fps}")
        self.cameras = resolve_task_cameras(self.info)
        self.video_path_tpl = self.info["video_path"]
        self.prompts_by_task_idx = _load_task_prompts(self.task_dir)

        self.eps_df = _load_episodes_with_offsets(self.task_dir)
        self.numeric, self.dual_arm = _load_task_numeric(self.task_dir, self.info, self.eps_df)
        self.dst = parse_unify_spec(DEXJOCO_UNIFY_MAP)
        if len(self.dst) != RAW:
            raise ValueError(f"Expected {RAW} unified slots, got {len(self.dst)}")

        # Raw validity mask: dual-arm = all 50 valid; single-arm = right block [25..49] only.
        raw_mask = np.zeros(RAW, dtype=bool)
        raw_mask[RIGHT_SLICE] = True
        if self.dual_arm:
            raw_mask[LEFT_SLICE] = True
        self._raw_valid_mask = raw_mask
        unified_mask = np.zeros(UNIFY_DIM, dtype=bool)
        unified_mask[self.dst] = raw_mask
        self._unified_action_mask = np.broadcast_to(unified_mask, (STEPS, UNIFY_DIM)).copy()
        self._unified_proprio_mask = unified_mask[None, :].copy()

        # Optional DJ-TFA-2.0-palmar tactile sidecar (video_action_tactile).
        self._tactile_enabled = tactile_root is not None
        self._tactile_ep_meta: Optional[List[Tuple[str, int, int, bool]]] = None
        self.tactile_require_succeed = bool(tactile_require_succeed)
        if self._tactile_enabled:
            tdefaults = default_tactile_params(tactile_representation)
            self.training_modality = "video_action_tactile"
            self.tactile_representation = str(tactile_representation)
            self.tactile_codec = tdefaults["codec"]
            self.tactile_observation_shape = tdefaults["observation_shape"]
            self.tactile_force_scale = float(
                tdefaults["scale"] if tactile_force_scale is None else tactile_force_scale
            )
            self.tactile_sensor_name = str(
                tdefaults["sensor_name"] if tactile_sensor_name is None else tactile_sensor_name
            )
            self.tactile_encoder_name = str(
                tdefaults["encoder_name"] if tactile_encoder_name is None else tactile_encoder_name
            )
            self.tactile_map_size = int(tactile_map_size)
            self.tactile_region_names = dexjoco_region_names(self.dual_arm)
            ep_lengths = [int(x) for x in self.eps_df["length"].tolist()]
            self._tactile_ep_meta = _resolve_tactile_task_alignment(
                Path(tactile_root),
                self.task_dir.parent,
                self.task_name,
                ep_lengths,
                self.dual_arm,
                alignment_index_path=tactile_alignment_index,
            )
            n_reg = len(self.tactile_region_names)
            self._tactile_obs_spatial = torch.ones(n_reg, 1, *self.tactile_observation_shape, dtype=torch.bool)
            self._tactile_spatial_valid = torch.ones(n_reg, 1, self.tactile_map_size, self.tactile_map_size, dtype=torch.bool)
            self._tactile_layout_present = torch.ones(n_reg, dtype=torch.bool)
            self._tactile_query_mask = torch.ones(len(FUTURE_ROWS), n_reg, dtype=torch.bool)
            self._tactile_future_valid = torch.ones(len(FUTURE_ROWS), n_reg, dtype=torch.bool)
            self._tactile_ctx_valid = torch.ones(len(STREAMING_CTX_OFFSETS), n_reg, dtype=torch.bool)
        else:
            self.training_modality = "video_action"
            self.tactile_representation = None
            self.tactile_codec = None
            self.tactile_observation_shape = None
            self.tactile_force_scale = None
            self.tactile_sensor_name = None
            self.tactile_encoder_name = None
            self.tactile_map_size = int(tactile_map_size)
            self.tactile_region_names = []

        # Precompute episode metadata and window offsets.
        self._ep_meta = []
        self._offsets = [0]
        all_prompts = set()
        for ei, (_, row) in enumerate(self.eps_df.iterrows()):
            ep_len = int(row["length"])
            ep_tasks = row["tasks"]
            if isinstance(ep_tasks, (list, tuple, np.ndarray)) and len(ep_tasks) > 0:
                prompt = str(ep_tasks[0])
            else:
                prompt = next(iter(self.prompts_by_task_idx.values()))
            all_prompts.add(prompt)

            cam_locs = {}
            for cam in self.cameras:
                if cam.startswith("__missing_"):
                    continue
                c_idx = int(row[f"videos/{cam}/chunk_index"])
                f_idx = int(row[f"videos/{cam}/file_index"])
                from_ts = float(row[f"videos/{cam}/from_timestamp"])
                vpath = str(self.task_dir / self.video_path_tpl.format(
                    video_key=cam, chunk_index=c_idx, file_index=f_idx
                ))
                cam_locs[cam] = (vpath, int(round(from_ts * self.fps)))
            self._ep_meta.append((prompt, cam_locs))
            skip_ep = (
                self._tactile_enabled
                and self.tactile_require_succeed
                and not self._tactile_ep_meta[ei][3]
            )
            count = 0 if skip_ep else max(0, ep_len - STEPS)
            self._offsets.append(self._offsets[-1] + count)

        if self._offsets[-1] == 0:
            raise ValueError(f"{self.task_dir}: no episodes longer than {STEPS} frames")
        self.prompts = sorted(all_prompts)

        # Precompute multiview per-slot target sizes (matching assemble_multiview_layout).
        self._top_h = int(round(self.height * (2.0 / 3.0)))
        self._bot_h = self.height - self._top_h
        self._half_w = self.width // 2
        self._right_w = self.width - self._half_w

        self.training_data_contract = {
            "dataset_type": DATASET_TYPE,
            "task_name": self.task_name,
            "dual_arm": self.dual_arm,
            "fps": self.fps,
            "cameras": list(self.cameras),
            "action_space": self.action_space,
            "normalization_sha256": _sha256_file(self.normalization_stats_path),
            "unify_action_map": list(DEXJOCO_UNIFY_MAP),
            "training_modality": self.training_modality,
            "num_episodes": len(self._ep_meta),
            "num_windows": len(self),
        }
        if self._tactile_enabled:
            self.training_data_contract.update({
                "tactile_codec": self.tactile_codec,
                "tactile_representation": self.tactile_representation,
                "tactile_force_scale": self.tactile_force_scale,
                "tactile_sensor_name": self.tactile_sensor_name,
                "tactile_encoder_name": self.tactile_encoder_name,
                "tactile_observation_shape": list(self.tactile_observation_shape),
                "tactile_region_names": list(self.tactile_region_names),
                "tactile_require_succeed": self.tactile_require_succeed,
                "tactile_fps": FPS,
                "tactile_history_rows": HISTORY_ROWS.tolist(),
                "future_tactile_rows": FUTURE_ROWS.tolist(),
            })

    def __len__(self) -> int:
        return self._offsets[-1]

    def normalize_action(self, raw: np.ndarray) -> np.ndarray:
        y = (raw - self._q01) / np.maximum(self._q99 - self._q01, 1e-6) * 2.0 - 1.0
        y = np.clip(y, -self._clip, self._clip)
        if not self.dual_arm:
            y[:, LEFT_SLICE] = 0.0
        return y.astype(np.float32)

    def normalize_state(self, raw_1d: np.ndarray) -> np.ndarray:
        y = apply_normalization(raw_1d[None, :], self._state_stats, "quantile").astype(np.float32)
        if not self.dual_arm:
            y[:, LEFT_SLICE] = 0.0
        return y

    def _decode_multiview_video(self, cam_locs: dict, start: int) -> list:
        decoded_per_cam = {}
        slot_sizes = {
            self.cameras[0]: (self._top_h, self.width),
            self.cameras[1]: (self._bot_h, self._half_w),
            self.cameras[2]: (self._bot_h, self._right_w),
        }
        for cam in self.cameras:
            if cam.startswith("__missing_"):
                continue
            vpath, vstart = cam_locs[cam]
            frame_indices = [vstart + start + int(r) for r in VIDEO_ROWS]
            sh, sw = slot_sizes[cam]
            decoded_per_cam[cam] = _decode_video_frames_cached(vpath, frame_indices, sh, sw)

        video = []
        missing_masks = []
        want_mask = self._color_jitter is not None
        for fi in range(len(VIDEO_ROWS)):
            frames_by_cam = {cam: imgs[fi] for cam, imgs in decoded_per_cam.items()}
            if want_mask:
                img, mmask = assemble_multiview_layout(
                    frames_by_cam, list(self.cameras), self.height, self.width, return_missing_mask=True
                )
                video.append(img)
                missing_masks.append(mmask)
            else:
                video.append(assemble_multiview_layout(frames_by_cam, list(self.cameras), self.height, self.width))
        if self._color_jitter is not None:
            video = self._color_jitter(video, missing_masks=missing_masks)
        return video

    def _read_tactile_window(self, ei: int, start: int) -> dict:
        h5_path, offset, _raw_len, _succeed = self._tactile_ep_meta[ei]
        n = len(self.tactile_region_names)
        hist = start + HISTORY_ROWS
        hv = hist >= 0
        fut = start + FUTURE_ROWS
        ctx = start + STREAMING_CTX_OFFSETS

        lo_lr = max(0, int(hist[0]))
        hi_lr = int(fut[-1])
        lo_raw = offset + lo_lr
        hi_raw = offset + hi_lr + 1
        h = _get_cached_h5(h5_path)

        if self.tactile_representation == "contact3":
            raw_slice = np.asarray(h["tactile/force_canonical"][lo_raw:hi_raw], dtype=np.float32)
            raw_h = np.zeros((len(HISTORY_ROWS), n, 3, *CONTACT3_SHAPE), dtype=np.float32)
            raw_h[hv] = raw_slice[hist[hv] - lo_lr]
            obs_h = encode_contact3_frames(raw_h, scale=self.tactile_force_scale, valid=hv)
            obs_f = encode_contact3_frames(raw_slice[fut - lo_lr], scale=self.tactile_force_scale)
            obs_c = encode_contact3_frames(raw_slice[ctx - lo_lr], scale=self.tactile_force_scale)

            def _labels(obs_arr: np.ndarray) -> torch.Tensor:
                t = obs_arr.shape[0]
                normal = torch.from_numpy(obs_arr[:, :, :1]).reshape(t * n, 1, *CONTACT3_SHAPE)
                return F.interpolate(
                    normal, (self.tactile_map_size, self.tactile_map_size), mode="area"
                ).reshape(t, n, 1, self.tactile_map_size, self.tactile_map_size)

            maps_h = _labels(obs_h)
            maps_f = _labels(obs_f)
        else:
            raw_slice = np.asarray(h["tactile/net_force"][lo_raw:hi_raw], dtype=np.float32)
            raw_h = np.zeros((len(HISTORY_ROWS), n, 3), dtype=np.float32)
            raw_h[hv] = raw_slice[hist[hv] - lo_lr]
            obs_h = encode_points_frames(raw_h, scale=self.tactile_force_scale, valid=hv)
            obs_f = encode_points_frames(raw_slice[fut - lo_lr], scale=self.tactile_force_scale)
            obs_c = encode_points_frames(raw_slice[ctx - lo_lr], scale=self.tactile_force_scale)
            maps_h = torch.from_numpy(obs_h[:, :, :1]).expand(
                -1, -1, 1, self.tactile_map_size, self.tactile_map_size
            ).contiguous()
            maps_f = torch.from_numpy(obs_f[:, :, :1]).expand(
                -1, -1, 1, self.tactile_map_size, self.tactile_map_size
            ).contiguous()

        hvalid = np.broadcast_to(hv[:, None], (len(HISTORY_ROWS), n)).copy()
        return {
            "tactile_maps": maps_h,
            "tactile_valid": torch.from_numpy(hvalid),
            "future_tactile_maps": maps_f,
            "future_tactile_valid": self._tactile_future_valid.clone(),
            "tactile_observation_maps": torch.from_numpy(obs_h),
            "future_tactile_observation_maps": torch.from_numpy(obs_c),
            "future_tactile_context_valid": self._tactile_ctx_valid.clone(),
            "tactile_observation_shape": self.tactile_observation_shape,
            "tactile_observation_spatial_valid": self._tactile_obs_spatial.clone(),
            "tactile_spatial_valid": self._tactile_spatial_valid.clone(),
            "tactile_query_mask": self._tactile_query_mask.clone(),
            "tactile_layout_present": self._tactile_layout_present.clone(),
            "tactile_region_names": list(self.tactile_region_names),
            "tactile_sensor_names": [self.tactile_sensor_name] * n,
            "tactile_encoder_names": [self.tactile_encoder_name] * n,
            "tactile_codec": self.tactile_codec,
            "tactile_fps": FPS,
            "tactile_native_fps": FPS,
            "tactile_history_times_s": torch.from_numpy(HISTORY_TIMES_S.copy()),
            "future_tactile_times_s": torch.from_numpy(FUTURE_TIMES_S.copy()),
            "tactile_history_source_times_s": torch.from_numpy(
                np.where(hv, HISTORY_TIMES_S, np.nan).astype(np.float32)
            ),
            "future_tactile_source_times_s": torch.from_numpy(FUTURE_TIMES_S.copy()),
        }

    def __getitem__(self, index: int) -> dict:
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        ei = bisect.bisect_right(self._offsets, index) - 1
        start = index - self._offsets[ei]

        actions, states = self.numeric[ei]
        prompt, cam_locs = self._ep_meta[ei]

        action_raw = targets(actions, states, start, self.action_space, self.dual_arm)
        action = self.normalize_action(action_raw)
        state = self.normalize_state(states[start])

        action_u, _ = map_to_unify(action, self.dst, unify_dim=UNIFY_DIM)
        state_u, _ = map_to_unify(state, self.dst, unify_dim=UNIFY_DIM)
        video = self._decode_multiview_video(cam_locs, start)

        cached = {}
        if self._text_cache is not None:
            cached["text_embed"], cached["text_len"] = self._text_cache.get(prompt)

        touch = self._read_tactile_window(ei, start) if self._tactile_enabled else {}

        return {
            **touch,
            **cached,
            "training_modality": self.training_modality,
            "video": video,
            "vace_video": None,
            "first_frame_image": [video[0]],
            "video_mask": torch.ones(len(VIDEO_ROWS), dtype=torch.bool),
            "action": torch.from_numpy(action_u),
            "action_mask": torch.from_numpy(self._unified_action_mask.copy()),
            "proprio": torch.from_numpy(state_u),
            "proprio_mask": torch.from_numpy(self._unified_proprio_mask.copy()),
            "prompt": prompt,
        }


class DexJoCoPhase2Mixture(BaseDataset):
    """Single-task or multi-task DexJoCo dataset wrapper with TextCache and checkpoint export."""

    training_modality = "video_action"
    tactile_codec = None
    tactile_observation_shape = None
    action_dim = UNIFY_DIM
    DEPLOY_ACTION_MODE = "eef"

    def __init__(
        self,
        datasets: List[DexJoCoPhase2TaskDataset],
        task_names: List[str],
        *,
        dataset_root: Path,
        action_space: str,
        stats_path: str,
        seed: int = 42,
        sampling_strategy: str = "equal_task",
    ):
        if sampling_strategy not in SAMPLING_STRATEGIES:
            raise ValueError(f"sampling_strategy must be one of {SAMPLING_STRATEGIES}, got {sampling_strategy!r}")
        modalities = {ds.training_modality for ds in datasets}
        codecs = {ds.tactile_codec for ds in datasets}
        obs_shapes = {ds.tactile_observation_shape for ds in datasets}
        if len(modalities) != 1 or len(codecs) != 1 or len(obs_shapes) != 1:
            raise ValueError(
                f"DexJoCo tasks must share one modality/codec/observation shape: "
                f"modalities={modalities}, codecs={codecs}, obs_shapes={obs_shapes}"
            )
        self.training_modality = modalities.pop()
        self.tactile_codec = codecs.pop()
        self.tactile_observation_shape = obs_shapes.pop()
        self.datasets = datasets
        self.task_names = list(task_names)
        self.dataset_root = Path(dataset_root)
        self.action_space = action_space
        self.normalization_stats_path = str(Path(stats_path).resolve())
        self.seed = int(seed)
        self.sampling_strategy = sampling_strategy
        self._epoch = 0
        self._prompts = sorted({p for ds in datasets for p in ds.prompts})
        self._dataset_digest = _task_digest(self.dataset_root, self.task_names)
        self._build_index_map()

    def _build_index_map(self) -> None:
        if len(self.datasets) == 1 or self.sampling_strategy == "proportional":
            self._index_map = [(ti, i) for ti, ds in enumerate(self.datasets) for i in range(len(ds))]
            return
        # Equal-task full permutations (identical to Bench2DexTactileMixture).
        rng = np.random.default_rng(self.seed + self._epoch)
        target = max(len(ds) for ds in self.datasets)
        rows = []
        for ti, ds in enumerate(self.datasets):
            n = len(ds)
            idx = []
            while len(idx) < target:
                idx.extend(rng.permutation(n).tolist())
            for i in idx[:target]:
                rows.append((ti, int(i)))
        perm = rng.permutation(len(rows))
        self._index_map = [rows[int(k)] for k in perm]

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self._build_index_map()

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, index: int) -> dict:
        ti, local_idx = self._index_map[int(index)]
        return self.datasets[ti][local_idx]

    def encode_cache_prompts(self) -> List[str]:
        return list(self._prompts)

    def encode_cache_text_signature(self) -> dict:
        return {
            "dataset": DATASET_TYPE,
            "tasks": list(self.task_names),
            "dataset_digest": self._dataset_digest,
            "prompts_sha256": cache_digest(self._prompts),
            "max_length": TEXT_MAX_LENGTH,
        }

    def normalization_sources_for_config(self, config) -> dict:
        resolved = copy.deepcopy(dict(config))
        resolved.update(
            action_mode="eef",
            normalize_mode="quantile",
            unify_action=True,
            unify_action_map=list(DEXJOCO_UNIFY_MAP),
            unify_state_map=list(DEXJOCO_UNIFY_MAP),
        )
        return {
            "dexjoco": dict(
                config=resolved,
                training_modality=self.training_modality,
                stats_path=self.normalization_stats_path,
                stats_payload=None,
            )
        }

    @classmethod
    def from_config(cls, config, split: str = "train") -> "DexJoCoPhase2Mixture":
        space = config.get("action_space")
        if space not in ACTION_SPACES:
            raise ValueError(f"dataloader.action_space must be one of {ACTION_SPACES}, got {space!r}")
        if config.get("normalize_mode") != "quantile" or config.get("action_mode") != "eef":
            raise ValueError("dexjoco_phase2 requires normalize_mode=quantile and action_mode=eef")
        if list(config.get("unify_action_map") or []) != DEXJOCO_UNIFY_MAP or \
                list(config.get("unify_state_map") or []) != DEXJOCO_UNIFY_MAP:
            raise ValueError(f"dataloader unify maps must equal {DEXJOCO_UNIFY_MAP}")

        dataset_root = Path(config["dataset_root"])
        stats_path = str(Path(config["stats_path"]).resolve())
        task_name = config.get("task_name")
        tasks_cfg = config.get("tasks")
        if task_name is not None and tasks_cfg is not None:
            raise ValueError("Set at most one of dataloader.task_name or dataloader.tasks")
        if task_name is not None:
            requested = [str(task_name)]
        elif tasks_cfg is not None:
            requested = [str(t) for t in tasks_cfg]
        else:
            requested = None

        names = discover_tasks(dataset_root, requested)
        stats = load_stats(stats_path, space, names)

        # Build dummy signature holder for TextCache verification before per-task datasets.
        height = int(config.get("height", 384))
        width = int(config.get("width", 320))
        color_jitter = config.get("color_jitter")
        text_cache_dir = config.get("text_cache_dir")
        tactile_root = config.get("tactile_root")
        tactile_representation = str(config.get("tactile_representation", "contact3"))
        tactile_force_scale = config.get("tactile_force_scale")
        tactile_sensor_name = config.get("tactile_sensor_name")
        tactile_encoder_name = config.get("tactile_encoder_name")
        tactile_map_size = int(config.get("tactile_map_size", 32))
        tactile_require_succeed = bool(config.get("tactile_require_succeed", False))
        tactile_alignment_index = config.get("tactile_alignment_index")

        datasets = [
            DexJoCoPhase2TaskDataset(
                dataset_root / n,
                task_name=n,
                action_space=space,
                stats=stats,
                stats_path=stats_path,
                height=height,
                width=width,
                color_jitter=color_jitter,
                text_cache=None,
                tactile_root=tactile_root,
                tactile_representation=tactile_representation,
                tactile_force_scale=tactile_force_scale,
                tactile_sensor_name=tactile_sensor_name,
                tactile_encoder_name=tactile_encoder_name,
                tactile_map_size=tactile_map_size,
                tactile_require_succeed=tactile_require_succeed,
                tactile_alignment_index=tactile_alignment_index,
            )
            for n in names
        ]
        result = cls(
            datasets,
            names,
            dataset_root=dataset_root,
            action_space=space,
            stats_path=stats_path,
            seed=int(config.get("seed", 42)),
            sampling_strategy=str(config.get("sampling_strategy", "equal_task")),
        )
        if text_cache_dir:
            tc = TextCache(text_cache_dir, result)
            for ds in datasets:
                ds._text_cache = tc
        result.training_data_contract = {
            "dataset_type": DATASET_TYPE,
            "split": split,
            "dataset_root": str(dataset_root.resolve()),
            "dataset_digest": result._dataset_digest,
            "action_space": space,
            "normalization_sha256": _sha256_file(stats_path),
            "unify_action_map": list(DEXJOCO_UNIFY_MAP),
            "training_modality": result.training_modality,
            "tactile_codec": result.tactile_codec,
            "tactile_observation_shape": list(result.tactile_observation_shape) if result.tactile_observation_shape else None,
            "sampling_algorithm": result.sampling_strategy,
            "seed": result.seed,
            "task_contracts": [d.training_data_contract for d in datasets],
        }
        return result


# --------------------------------------------------------------------------- CLI


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit phase-2 DexJoCo action/proprio normalization statistics")
    parser.add_argument("command", choices=["stats"])
    parser.add_argument("--dataset-root", required=True, help="Directory containing DexJoCo LeRobot v3 task folders")
    parser.add_argument("--action-space", choices=ACTION_SPACES, default="relative")
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task folder names (default: all)")
    parser.add_argument("--out", required=True, help="Output .npy stats path")
    parser.add_argument("--max-windows", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    stats = write_stats(
        args.dataset_root,
        args.action_space,
        args.out,
        tasks=args.tasks,
        max_windows=args.max_windows,
        seed=args.seed,
    )
    print(json.dumps(stats["dexjoco_phase2"], indent=2))


if __name__ == "__main__":
    main()
