"""Bench2Dex HDF5 reader for one fixed robot embodiment and action layout."""

from __future__ import annotations

import bisect
import json
import re
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import yaml
from PIL import Image

from touchwam.data.bases import BaseDataset
from touchwam.data.transforms.multiview import assemble_multiview_layout
from touchwam.data.utils import get_cfg
from touchwam.data.utils.normalization import apply_normalization

CAMERAS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right")
STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _active_indices(h5: h5py.File, active_dof_map: dict) -> tuple[list[int], list[str]]:
    robot_key = _text(h5["meta/robot_key"][()])
    spec = active_dof_map["robots"].get(robot_key)
    if spec is None:
        raise ValueError(f"No active-DOF map for robot_key={robot_key!r}")
    names = [_text(value) for value in h5["robot/joint_names"][:]]
    active_names = set(spec["active_joint_names"])
    indices = [i for i, name in enumerate(names) if name in active_names]
    if len(indices) != int(spec["active_dof"]) or len(active_names) != len(indices):
        raise ValueError(f"Active joints of {robot_key} do not match HDF5 runtime joint names")
    return indices, [names[i] for i in indices]


def _segments(valid: np.ndarray, min_length: int) -> list[list[int]]:
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [[int(start), int(end)] for start, end in zip(starts, ends) if end - start >= min_length]


def _stats(values: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "mean": values.mean(axis=0).astype(np.float32),
        "std": values.std(axis=0).astype(np.float32),
        "min": values.min(axis=0).astype(np.float32),
        "max": values.max(axis=0).astype(np.float32),
        "q01": np.quantile(values, 0.01, axis=0).astype(np.float32),
        "q99": np.quantile(values, 0.99, axis=0).astype(np.float32),
    }


def prepare_manifest(
    input_dir: str | Path,
    output_dir: str | Path,
    active_dof_map_path: str | Path,
    *,
    num_frames: int = 33,
    val_fraction: float = 0.1,
    seed: int = 42,
    allow_non_demo: bool = False,
) -> dict:
    """Freeze completed episodes, trim homing, and fit train-only joint stats."""
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    active_dof_map = yaml.safe_load(Path(active_dof_map_path).read_text())
    paths = sorted(input_dir.glob("episode_*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No completed HDF5 episodes under {input_dir}")
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")

    episodes: list[dict] = []
    reference: tuple | None = None
    excluded = {"non_demo": 0, "short_or_invalid": 0}
    for path in paths:
        with h5py.File(path, "r") as h5:
            if not allow_non_demo and not (
                bool(h5["meta/demo_eligible"][()]) and bool(h5["meta/success"][()])
            ):
                excluded["non_demo"] += 1
                continue
            if _text(h5["meta/action_type"][()]) != "absolute":
                raise ValueError(f"{path}: only absolute joint targets are supported")
            indices, names = _active_indices(h5, active_dof_map)
            n = len(h5["robot/qpos"])
            if h5["robot/qpos"].shape != h5["action/commanded"].shape:
                raise ValueError(f"{path}: state/action shapes differ")
            signature = (_text(h5["meta/robot_key"][()]), tuple(names), tuple(h5["cameras"].keys()))
            if reference is None:
                reference = signature
            elif signature != reference:
                raise ValueError(f"{path}: robot/joint/camera schema differs from the first episode")
            for camera in CAMERAS:
                if f"cameras/{camera}/rgb" not in h5:
                    raise ValueError(f"{path}: missing camera {camera}")

            homing_step = int(h5["meta/homing_start_sim_step"][()])
            if homing_step <= 0:
                raise ValueError(f"{path}: missing valid homing_start_sim_step")
            sim_steps = h5["time/sim_step"][:]
            if len(sim_steps) != n or np.any(np.diff(sim_steps) < 0):
                raise ValueError(f"{path}: invalid time/sim_step")
            cutoff = int(np.searchsorted(sim_steps, homing_step, side="left"))
            state = h5["robot/qpos"][:]
            action = h5["action/commanded"][:]
            valid = np.asarray(h5["frame_valid"][:], dtype=bool)
            valid &= np.asarray(h5["action/action_valid"][:], dtype=bool)
            valid &= np.isfinite(state[:, indices]).all(axis=1)
            valid &= np.isfinite(action[:, indices]).all(axis=1)
            valid[cutoff:] = False
            segments = _segments(valid, num_frames)
            if not segments:
                excluded["short_or_invalid"] += 1
                continue
            match = re.match(r"episode_(\d+)(?:_\d+)?\.hdf5$", path.name)
            if match is None:
                raise ValueError(f"Unexpected episode name: {path.name}")
            episodes.append(
                {
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "group": match.group(1),
                    "prompt": _text(h5["meta/instruction"][()]),
                    "segments": segments,
                }
            )

    if not episodes:
        raise ValueError(f"No usable episodes; excluded={excluded}. Use --allow-non-demo only for a smoke run.")
    groups = sorted({episode["group"] for episode in episodes})
    rng = np.random.default_rng(seed)
    val_count = min(len(groups) - 1, max(1, round(len(groups) * val_fraction))) if val_fraction else 0
    val_groups = set(rng.choice(groups, size=val_count, replace=False).tolist()) if val_count else set()
    for episode in episodes:
        episode["split"] = "val" if episode["group"] in val_groups else "train"

    action_rows, state_rows = [], []
    for episode in episodes:
        if episode["split"] != "train":
            continue
        with h5py.File(episode["path"], "r") as h5:
            for start, end in episode["segments"]:
                action_rows.append(h5["action/commanded"][start:end, indices])
                state_rows.append(h5["robot/qpos"][start:end, indices])
    stats = {"joint": _stats(np.concatenate(action_rows)), "joint_state": _stats(np.concatenate(state_rows))}
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = output_dir / "normalization_stats.npy"
    with (output_dir / "normalization_stats.tmp").open("wb") as fh:
        np.save(fh, stats, allow_pickle=True)
    (output_dir / "normalization_stats.tmp").replace(stats_path)
    manifest = {
        "schema_version": 1,
        "input_dir": str(input_dir),
        "active_indices": indices,
        "active_joint_names": names,
        "robot_key": reference[0],
        "camera_layout": list(CAMERAS),
        "num_frames": num_frames,
        "stats_path": str(stats_path),
        "allow_non_demo": allow_non_demo,
        "excluded": excluded,
        "episodes": episodes,
    }
    manifest_path = output_dir / "manifest.json"
    temp_path = output_dir / "manifest.tmp"
    temp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    temp_path.replace(manifest_path)
    return manifest


def _decode_rgb(value) -> Image.Image:
    if isinstance(value, bytes):
        encoded = np.frombuffer(value, dtype=np.uint8)
    else:
        encoded = np.asarray(value, dtype=np.uint8).reshape(-1)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode Bench2Dex camera frame")
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


class Bench2DexDataset(BaseDataset):
    def __init__(
        self,
        manifest_path: str,
        *,
        split: str = "train",
        num_frames: int = 33,
        video_stride: int = 4,
        window_stride: int = 1,
        height: int = 384,
        width: int = 320,
        normalize_mode: str = "min-max",
    ):
        manifest = json.loads(Path(manifest_path).read_text())
        if num_frames != manifest["num_frames"]:
            raise ValueError("num_frames differs from prepared manifest")
        if split not in ("train", "val") or video_stride < 1 or window_stride < 1:
            raise ValueError("Invalid split or stride")
        self._episodes = [ep for ep in manifest["episodes"] if ep["split"] == split]
        self._indices = np.asarray(manifest["active_indices"], dtype=np.intp)
        self.action_dim = len(self._indices)
        self._num_frames = num_frames
        self._video_stride = video_stride
        self._height, self._width = height, width
        self._camera_layout = manifest["camera_layout"]
        self._normalize_mode = normalize_mode
        from touchwam.data.utils.stats_io import load_stats_dict

        self.normalization_stats_path = manifest["stats_path"]
        raw_stats = load_stats_dict(self.normalization_stats_path)
        self._action_stats = {key: np.asarray(raw_stats["joint"][key], np.float32) for key in STAT_KEYS}
        self._state_stats = {key: np.asarray(raw_stats["joint_state"][key], np.float32) for key in STAT_KEYS}
        self._windows: list[tuple[int, int, int]] = []
        self._offsets = [0]
        for episode_idx, episode in enumerate(self._episodes):
            path = Path(episode["path"])
            if path.stat().st_size != episode["bytes"]:
                raise ValueError(f"{path} changed since manifest preparation")
            for start, end in episode["segments"]:
                count = max(0, (end - start - num_frames) // window_stride + 1)
                if count:
                    self._windows.append((episode_idx, start, window_stride))
                    self._offsets.append(self._offsets[-1] + count)
        if not self._windows:
            raise ValueError(f"No {split} windows in {manifest_path}")

    @classmethod
    def from_config(cls, config, split: str = "train") -> "Bench2DexDataset":
        return cls(
            manifest_path=get_cfg(config, "manifest_path"),
            split=split,
            num_frames=int(get_cfg(config, "num_frames", 33)),
            video_stride=int(get_cfg(config, "video_stride", 4)),
            window_stride=int(get_cfg(config, "window_stride", 1)),
            height=int(get_cfg(config, "height", 384)),
            width=int(get_cfg(config, "width", 320)),
            normalize_mode=get_cfg(config, "normalize_mode", "min-max"),
        )

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, idx: int) -> dict:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        segment_idx = bisect.bisect_right(self._offsets, idx) - 1
        episode_idx, first, stride = self._windows[segment_idx]
        start = first + (idx - self._offsets[segment_idx]) * stride
        episode = self._episodes[episode_idx]
        with h5py.File(episode["path"], "r") as h5:
            actions = h5["action/commanded"][start : start + self._num_frames - 1, self._indices]
            state = h5["robot/qpos"][start, self._indices][None, :]
            actions = apply_normalization(np.asarray(actions, np.float32), self._action_stats, self._normalize_mode)
            state = apply_normalization(np.asarray(state, np.float32), self._state_stats, self._normalize_mode)
            video = []
            for frame_idx in range(start, start + self._num_frames, self._video_stride):
                frames = {
                    camera: _decode_rgb(h5[f"cameras/{camera}/rgb"][frame_idx])
                    for camera in self._camera_layout
                }
                video.append(assemble_multiview_layout(frames, self._camera_layout, self._height, self._width))
        return {
            "video": video,
            "vace_video": None,
            "first_frame_image": [video[0]],
            "video_mask": torch.ones(len(video), dtype=torch.bool),
            "action": torch.from_numpy(actions),
            "action_mask": torch.ones_like(torch.from_numpy(actions), dtype=torch.bool),
            "proprio": torch.from_numpy(state),
            "proprio_mask": torch.ones_like(torch.from_numpy(state), dtype=torch.bool),
            "prompt": episode["prompt"],
        }
