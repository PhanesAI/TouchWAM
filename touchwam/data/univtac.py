"""UniVTAC LeRobot v2 RGB/action episodes and separate optical tactile RGB.

The native left/right tactile cameras are two faces of one right gripper.
Their rendered RGB channels remain appearance observations, never indentation.
"""

from __future__ import annotations

import bisect
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
import torch
from torch.nn import functional as F
from PIL import Image

from touchwam.data.bases import BaseDataset
from touchwam.data.univtac_actions import ACTION_MAP as PHASE2_ACTION_MAP, Phase2ActionTransform
from touchwam.data.transforms.multiview import assemble_multiview_layout, format_prompt_for_inference
from touchwam.data.utils.normalization import apply_normalization
from touchwam.data.utils.unify_action import map_to_unify, parse_unify_spec
from touchwam.data.utils.video_io import decode_video_frames

from touchwam.data.utils.franka_kinematics import FrankaKinematics

CAMERAS = (
    "observation.images.top",
    "observation.images.wrist_l",
)
CAMERA_LAYOUT = (CAMERAS[0], "__missing_left_wrist__", CAMERAS[1])
UNIFY_ACTION_MAP = ("34-43",)
TACTILE_CAMERAS = ("observation.images.tactile_a", "observation.images.tactile_b")
TACTILE_REGIONS = ("right.gripper.jaw_a.surface", "right.gripper.jaw_b.surface")
TACTILE_SENSOR = "univtac_isaac51"
TACTILE_ENCODER = "GelSightMini"
UNIFIED_TACTILE_ENCODER = "UniVTACSim"
TACTILE_CODEC = "tactile_rgb_v1"
CONTRACT_VERSION = "univtac_joint8_to_touchwam_right_eef80_rgb_v1"


def tactile_time_offsets(history=4, future_frames=8, future_stride=3, fps=30, *, dataset_fps=None):
    """History follows the encoder clock. Phase-2 futures follow the dataset video rows."""
    if any(type(v) is not int or v < 1 for v in (history, future_frames, future_stride)):
        raise ValueError("Tactile history, future_frames and future_stride must be positive integers")
    future_fps = fps if dataset_fps is None else dataset_fps
    if not np.isfinite([fps, future_fps]).all() or min(fps, future_fps) <= 0:
        raise ValueError("Tactile sampling fps must be positive and finite")
    return np.arange(1 - history, 1, dtype=np.float64) / fps, np.arange(1, future_frames + 1) * future_stride / future_fps


def _causal_tactile_rows(times, queries, max_age_s):
    """Latest measured row at each query, with episode bounds and staleness masked."""
    rows = np.searchsorted(times, queries + 1e-8, side="right") - 1
    indices = rows.clip(0, len(times) - 1)
    valid = (rows >= 0) & (queries <= times[-1] + 1e-8) & (queries - times[indices] <= max_age_s + 1e-8)
    return indices, valid


def select_tactile_times(reference_time, source_times, history_times, future_times, *, max_age_s, future_tolerance_s):
    """Return causal history indices/mask and nearest strictly future indices/mask."""
    times = np.asarray(source_times, dtype=np.float64)
    history_times = np.asarray(history_times, dtype=np.float64)
    future_times = np.asarray(future_times, dtype=np.float64)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any()
            or not np.isfinite(reference_time) or not times[0] - 1e-8 <= reference_time <= times[-1] + 1e-8):
        raise ValueError("Tactile source clock/reference time must lie within one ordered episode")
    for offsets, future in ((history_times, False), (future_times, True)):
        if (offsets.ndim != 1 or not len(offsets) or not np.isfinite(offsets).all()
                or (np.diff(offsets) <= 0).any()
                or ((offsets <= 0).any() if future else (offsets[-1] != 0 or (offsets > 0).any()))):
            raise ValueError("Tactile time offsets must be ordered history ending at zero or positive future times")
    if not np.isfinite([max_age_s, future_tolerance_s]).all() or min(max_age_s, future_tolerance_s) < 0:
        raise ValueError("Tactile time tolerances must be finite and nonnegative")
    ht, ft = reference_time + history_times, reference_time + future_times
    hc, hv = _causal_tactile_rows(times, ht, max_age_s)
    right = np.searchsorted(times, ft).clip(0, len(times) - 1)
    left = (right - 1).clip(0)
    fi = np.where(np.abs(times[left] - ft) <= np.abs(times[right] - ft), left, right)
    fv = ((times[fi] > reference_time + 1e-8) & (ft <= times[-1] + 1e-8)
          & (np.abs(times[fi] - ft) <= future_tolerance_s + 1e-8))
    return hc, hv, fi, fv


def build_tactile_frame(images, size=128, *, as_uint8=False):
    """Two RGB marker images -> [2,3,H,W], as float32 [0,1] or byte pixels.

    Mapping is fixed: tactile_a = left_tactile.rgb_marker = jaw A,
    tactile_b = right_tactile.rgb_marker = jaw B. Shared by data and live eval.
    """
    from touchwam.tactile.regions import observation_shape

    shape = observation_shape(size)
    frames = []
    for key in TACTILE_CAMERAS:
        if key not in images:
            raise ValueError(f"Missing optical tactile RGB stream: {key}")
        pixels = np.asarray(images[key])
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3 or min(pixels.shape[:2]) < 1:
            raise ValueError("Optical tactile images must be nonempty uint8 RGB; depth/grayscale is unsupported")
        tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float() / 255
        frames.append(F.interpolate(tensor[None], shape, mode="area")[0])
    result = torch.stack(frames)
    return result.mul_(255).round_().to(torch.uint8) if as_uint8 else result


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class EpisodeIndex:
    """Metadata and source integrity shared by preparation and training."""

    def __init__(self, dataset_dir):
        root = Path(dataset_dir).expanduser().resolve()
        if not (root / "meta/info.json").is_file():
            candidates = sorted(root.glob("*/meta/info.json"))
            if len(candidates) != 1:
                raise ValueError(f"Select one LeRobot dataset with meta/info.json under {root}")
            root = candidates[0].parents[1]
        self.root = root
        self.info = json.loads((root / "meta/info.json").read_text())
        if self.info.get("codebase_version") != "v2.1":
            raise ValueError("This reader requires the UniVTAC LeRobot v2.1 episode layout")
        if self.info.get("robot_type") != "univtac_sim_single_arm":
            raise ValueError("Expected robot_type=univtac_sim_single_arm with Franka joint8 data")
        for feature in ("action", "observation.state"):
            if self.info["features"][feature]["shape"] != [8]:
                raise ValueError(f"{feature} must contain seven arm joints and one finger position")
        for camera in CAMERAS:
            feature = self.info["features"].get(camera)
            if feature is None:
                raise ValueError(f"Missing required image stream in metadata: {camera}")
            shape = feature.get("shape", [])
            if feature.get("dtype") != "video" or len(shape) != 3 or shape[-1] != 3 or min(shape[:2]) <= 0:
                raise ValueError(f"Expected RGB video metadata with positive [height, width, 3] shape: {camera}")
        self.fps = float(self.info["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Dataset fps must be positive and finite")
        self.episodes = sorted(read_jsonl(root / "meta/episodes.jsonl"), key=lambda item: item["episode_index"])
        self.tasks = {int(item["task_index"]): str(item["task"]) for item in read_jsonl(root / "meta/tasks.jsonl")}
        identifiers = [int(item["episode_index"]) for item in self.episodes]
        if not identifiers or len(set(identifiers)) != len(identifiers):
            raise ValueError("Episode metadata is empty or contains duplicate episode indices")
        if len(self.episodes) != self.info["total_episodes"]:
            raise ValueError("Episode count disagrees with meta/info.json")
        if sum(int(item["length"]) for item in self.episodes) != self.info["total_frames"]:
            raise ValueError("Episode lengths disagree with total_frames")
        if any(int(item["length"]) < 2 for item in self.episodes):
            raise ValueError("Every episode must contain at least one state transition")
        self._cache = OrderedDict()
        self._tactile_valid_cache = OrderedDict()

    def tactile_validity(self, episode):
        """Complete source videos are observed; explicit packet flags can mask rows."""
        identifier = int(episode["episode_index"])
        if identifier not in self._tactile_valid_cache:
            table = parquet.read_table(self.path(episode))
            masks = []
            for camera in TACTILE_CAMERAS:
                column = camera + ".valid"
                if column in table.column_names:
                    values = np.asarray(table[column].fill_null(False))
                    if values.dtype != np.bool_ or values.shape != (int(episode["length"]),):
                        raise ValueError(f"{column} must be a scalar boolean packet validity flag")
                else:
                    values = np.ones(int(episode["length"]), dtype=bool)
                masks.append(values)
            self._tactile_valid_cache[identifier] = np.stack(masks, axis=-1)
            while len(self._tactile_valid_cache) > 4:
                self._tactile_valid_cache.popitem(last=False)
        return self._tactile_valid_cache[identifier]

    def validate_tactile_metadata(self):
        for camera in TACTILE_CAMERAS:
            feature = self.info["features"].get(camera, {})
            shape = feature.get("shape", [])
            if (feature.get("dtype") != "video" or len(shape) != 3 or shape[-1] != 3 or min(shape[:2]) <= 0):
                raise ValueError(f"Visuotactile mode requires uint8 RGB video metadata for {camera}")

    def path(self, episode: dict, camera: str | None = None) -> Path:
        episode_index = int(episode["episode_index"])
        template = self.info["video_path" if camera else "data_path"]
        relative = template.format(
            episode_chunk=episode_index // int(self.info["chunks_size"]),
            episode_index=episode_index,
            video_key=camera,
        )
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Dataset path escapes its root: {relative}")
        return path

    def split(self, split: str, train_ratio: float, seed: int) -> list[dict]:
        if split not in {"train", "val"} or not 0 < train_ratio <= 1:
            raise ValueError("split must be train/val and train_ratio must be in (0, 1]")
        count = len(self.episodes)
        if train_ratio < 1 and count < 2:
            raise ValueError("An episode-level train/val split needs at least two episodes")
        train_count = count if train_ratio == 1 else max(1, min(count - 1, int(count * train_ratio)))
        permutation = np.random.default_rng(seed).permutation(count)
        selected = permutation[:train_count] if split == "train" else permutation[train_count:]
        return [self.episodes[int(index)] for index in sorted(selected)]

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name in ("info.json", "episodes.jsonl", "tasks.jsonl"):
            digest.update((self.root / "meta" / name).read_bytes())
        for episode in self.episodes:
            path = self.path(episode)
            digest.update(str(path.relative_to(self.root)).encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def read(self, episode: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        identifier = int(episode["episode_index"])
        if identifier in self._cache:
            self._cache.move_to_end(identifier)
            return self._cache[identifier]
        table = parquet.read_table(self.path(episode))
        length = int(episode["length"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        task_indices = np.asarray(table["task_index"].to_numpy(), dtype=np.int64)
        for name, values in (("state", state), ("action", action)):
            if values.shape != (length, 8) or not np.isfinite(values).all():
                raise ValueError(f"Episode {identifier}: invalid {name} shape or nonfinite joint values")
        if not np.allclose(action[:-1], state[1:], atol=1e-6, rtol=0):
            raise ValueError(f"Episode {identifier}: expected action[t] = observation.state[t+1]")
        if not np.array_equal(table["frame_index"].to_numpy(), np.arange(length)):
            raise ValueError(f"Episode {identifier}: frame_index is not contiguous from zero")
        if not np.all(table["episode_index"].to_numpy() == identifier):
            raise ValueError(f"Episode {identifier}: parquet episode_index disagrees with metadata")
        if not np.allclose(table["timestamp"].to_numpy(), np.arange(length) / self.fps, atol=1e-4, rtol=0):
            raise ValueError(f"Episode {identifier}: timestamps disagree with fps")
        if any(int(task) not in self.tasks for task in task_indices):
            raise ValueError(f"Episode {identifier}: task_index is absent from meta/tasks.jsonl")
        values = state, action, task_indices
        self._cache[identifier] = values
        while len(self._cache) > 4:
            self._cache.popitem(last=False)
        return values


def source_contract(index: EpisodeIndex, kinematics: FrankaKinematics, train_ratio: float, seed: int,
                    action_mode: str = "eef") -> dict:
    contract = {
        "version": CONTRACT_VERSION,
        "source_sha256": index.fingerprint(),
        "source_fps": float(index.fps),
        "kinematics": kinematics.metadata(),
        "train_ratio": float(train_ratio),
        "seed": int(seed),
        "train_episodes": [int(item["episode_index"]) for item in index.split("train", train_ratio, seed)],
        "val_episodes": [int(item["episode_index"]) for item in index.split("val", train_ratio, seed)],
        "action_alignment": "action[t]=state[t+1]; final action excluded because its successor image is absent",
        "normalization": "train-only min-max; rot6d and canonical gripper retain identity",
        "unify_action_map": list(UNIFY_ACTION_MAP),
        "camera_layout": list(CAMERA_LAYOUT),
        "action_semantics": "future_state_target",
    }
    if action_mode == "eef_base_delta":
        contract.update(
            version="univtac_phase2_base_delta_v1", action_mode=action_mode,
            unify_action_map=list(PHASE2_ACTION_MAP), anchor="chunk_start", rotation="base_left_mul",
            action_steps=32, normalization="train-only phase-2 step-wise EEF quantiles",
        )
    elif action_mode != "eef":
        raise ValueError(f"Unsupported UniVTAC action mode: {action_mode}")
    return contract


def compose_observation(frames: dict[str, Image.Image], modality="vision", height=384, width=448) -> Image.Image:
    """Top RGB above the right wrist slot; tactile stays in its own stream."""
    if modality not in {"vision", "visuotactile"}:
        raise ValueError("modality must be vision or visuotactile")
    if height <= 0 or width <= 0 or height % 32 or width % 32:
        raise ValueError("Canvas height and width must be positive multiples of 32")
    for camera in CAMERAS:
        if camera not in frames:
            raise ValueError(f"Missing required image stream: {camera}")
    return assemble_multiview_layout(
        {camera: frames[camera].convert("RGB") for camera in CAMERAS},
        list(CAMERA_LAYOUT), out_h=height, out_w=width,
    )


class UniVTACDataset(BaseDataset):
    """Fixed α temporal contract, source-rate actions, and episode-local padding."""

    def __init__(
        self,
        dataset_dir,
        *,
        normalization_stats_path,
        urdf_path,
        ee_link="panda_hand",
        gripper_closed=0.0,
        gripper_open=0.039,
        split="train",
        train_ratio=0.9,
        seed=42,
        num_frames=33,
        video_stride=4,
        window_stride=1,
        height=384,
        width=448,
        modality="visuotactile",
        multiview=True,
        target_camera=CAMERAS[0],
        camera_layout=None,
        action_mode="eef",
        normalize_mode="min-max",
        unify_action=True,
        unify_action_map=None,
        unify_state_map=None,
        tactile_spec=None,
        text_cache_dir=None,
    ):
        if num_frames != 33 or video_stride != 4:
            raise ValueError("TouchWAM-α requires num_frames=33 and video_stride=4")
        if action_mode not in ("eef", "eef_base_delta") or not unify_action:
            raise ValueError("UniVTAC requires unified eef or eef_base_delta actions")
        phase2 = action_mode == "eef_base_delta"
        if normalize_mode != ("quantile" if phase2 else "min-max"):
            raise ValueError(f"Invalid UniVTAC normalize_mode={normalize_mode!r} for {action_mode!r}")
        if not isinstance(window_stride, int) or window_stride < 1:
            raise ValueError("window_stride must be a positive integer")
        if not multiview or target_camera != CAMERAS[0]:
            raise ValueError("UniVTAC requires multiview with top RGB above right wrist RGB")
        if camera_layout is not None and tuple(camera_layout) != CAMERA_LAYOUT:
            raise ValueError(f"UniVTAC requires camera_layout={list(CAMERA_LAYOUT)} with an unused left slot")
        expected_map = parse_unify_spec(list(PHASE2_ACTION_MAP if phase2 else UNIFY_ACTION_MAP))
        self.mapping = expected_map if unify_action_map is None else parse_unify_spec(unify_action_map)
        if (not np.array_equal(self.mapping, expected_map)
                or (unify_state_map is not None and not np.array_equal(parse_unify_spec(unify_state_map), expected_map))):
            raise ValueError(f"UniVTAC {action_mode} requires slots {expected_map[0]} through {expected_map[-1]} for actions and proprio")
        compose_observation({camera: Image.new("RGB", (1, 1)) for camera in CAMERAS}, modality, height, width)
        self.index = EpisodeIndex(dataset_dir)
        self.kinematics = FrankaKinematics(urdf_path, ee_link=ee_link, gripper_closed=gripper_closed, gripper_open=gripper_open)
        self.episodes = self.index.split(split, float(train_ratio), int(seed))
        if not self.episodes:
            raise ValueError(f"No episodes in {split} split")
        from touchwam.data.utils.stats_io import load_stats_dict, resolve_stats_file

        resolved_stats = resolve_stats_file(Path(normalization_stats_path).expanduser().resolve())
        self.normalization_stats_path = str(resolved_stats)
        if not resolved_stats.is_file():
            raise FileNotFoundError("Prepare train-only statistics first: python scripts/data/prepare_univtac.py")
        payload = load_stats_dict(self.normalization_stats_path)
        expected = source_contract(self.index, self.kinematics, float(train_ratio), int(seed), action_mode)
        if payload.get("univtac_metadata") != expected:
            raise ValueError("Statistics do not match this dataset, split, or kinematic contract; rerun prepare")
        self.phase2_transform = Phase2ActionTransform(payload) if phase2 else None
        if not phase2:
            for key in ("eef", "eef_state"):
                for field in ("min", "max", "mean", "std", "q01", "q99"):
                    values = np.asarray(payload[key][field])
                    if values.shape != (10,) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {key}/{field} normalization statistics")
                if not np.all(payload[key]["min"][3:] == -1) or not np.all(payload[key]["max"][3:] == 1):
                    raise ValueError("Rot6d and canonical gripper normalization must be identity")
                if np.any(payload[key]["max"] < payload[key]["min"]):
                    raise ValueError(f"Invalid {key} min/max bounds")
        self.normalization_stats = payload
        self.action_dim = 80
        self.state_dim = 80
        self.height, self.width, self.modality = int(height), int(width), modality
        self.window_stride = window_stride
        self.cameras = CAMERAS
        self.camera_layout = CAMERA_LAYOUT
        self.training_modality = "video_action_tactile" if modality == "visuotactile" else "video_action"
        self.tactile_codec = TACTILE_CODEC if modality == "visuotactile" else None
        self.tactile_observation_shape = None
        self.training_data_contract = {
            **expected, "dataset_dir": str(self.index.root), "training_modality": self.training_modality,
            "normalization_sha256": hashlib.sha256(Path(self.normalization_stats_path).read_bytes()).hexdigest(),
            "source_kind": "robot", "action_times_s": (np.arange(1, 33) / self.index.fps).tolist(),
            "video_times_s": (np.arange(0, 33, 4) / self.index.fps).tolist(),
            "height": self.height, "width": self.width, "window_stride": self.window_stride,
        }
        if modality == "visuotactile":
            from touchwam.tactile.regions import observation_shape

            self.index.validate_tactile_metadata()
            spec = {} if tactile_spec is None else dict(tactile_spec)
            encoder = spec.get("observation_encoder", {})
            self.streaming_touch = encoder.get("kind") == "unified_tactile_v1"
            self.tactile_encoder_name = UNIFIED_TACTILE_ENCODER if self.streaming_touch else TACTILE_ENCODER
            if self.streaming_touch:
                if (spec.get("future_clock"), spec.get("future_target"), spec.get("prediction")) != (
                    "dataset", "streaming", "latent"
                ) or (spec.get("future_frames"), spec.get("future_stride")) != (8, video_stride):
                    raise ValueError("UniVTAC unified tactile targets must be streaming latents on the eight future video rows")
                sensors = {entry["name"]: entry for entry in encoder.get("sensors", [])}
                pad = sensors.get(self.tactile_encoder_name, {})
                if pad.get("kind") != "image" or pad.get("input_representation") != "rgb":
                    raise ValueError(f"UniVTAC requires a registered {self.tactile_encoder_name} RGB encoder")
            self.history_times, self.future_times = tactile_time_offsets(
                spec.get("history", 4), spec.get("future_frames", 8), spec.get("future_stride", 3), spec.get("fps", 30),
                dataset_fps=self.index.fps if self.streaming_touch else None,
            )
            if spec.get("rgb_enabled", True) is not True:
                raise ValueError("Visuotactile UniVTAC needs the optical RGB tactile branch")
            self.tactile_map_size = spec.get("rgb_map_size", 128)
            observation_shape(self.tactile_map_size)
            if type(self.tactile_map_size) is not int:
                raise ValueError("RGB target map size must be an integer")
            self.tactile_observation_shape = observation_shape(encoder.get("image_size", 224))
            self.history_max_age_s = 1.5 / self.index.fps
            self.future_tolerance_s = .51 / self.index.fps
            self.training_data_contract["tactile"] = {
                "codec": self.tactile_codec, "regions": list(TACTILE_REGIONS),
                "sensor": TACTILE_SENSOR, "encoder": self.tactile_encoder_name,
                "video_keys": list(TACTILE_CAMERAS), "representation": "optical_rgb_marker_uint8_div_255",
                "history_times_s": self.history_times.tolist(), "future_times_s": self.future_times.tolist(),
                "history_max_age_s": self.history_max_age_s, "future_tolerance_s": self.future_tolerance_s,
                "rgb_map_size": self.tactile_map_size, "observation_shape": list(self.tactile_observation_shape),
                "packet_validity": "explicit scalar .valid column when present, otherwise complete row-aligned video",
            }
            if self.streaming_touch:
                self.training_data_contract["tactile"].update(future_target="streaming", future_clock="dataset")
        for episode in self.episodes:
            for camera in (*self.cameras, *(TACTILE_CAMERAS if modality == "visuotactile" else ())):
                path = self.index.path(episode, camera)
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty video: {path}")
        counts = [(int(episode["length"]) - 2) // window_stride + 1 for episode in self.episodes]
        self.cumulative_windows = np.cumsum(counts).tolist()
        # Post-training replaces the frozen UMT5 with the offline text cache
        # (scripts/precompute/build_text_cache.py). The prompts cover every task
        # of the dataset, so train and val readers share one cache.
        self._text_cache = None
        if text_cache_dir:
            from touchwam.data.utils.encode_cache import TextCache

            self._text_cache = TextCache(text_cache_dir, self)

    def encode_cache_prompts(self):
        return sorted({format_prompt_for_inference(task) for task in self.index.tasks.values()})

    def encode_cache_text_signature(self):
        from touchwam.data.utils.encode_cache import TEXT_MAX_LENGTH, digest

        return {"dataset": "UniVTACDataset", "source_sha256": self.training_data_contract["source_sha256"],
                "prompts_sha256": digest(self.encode_cache_prompts()), "max_length": TEXT_MAX_LENGTH}

    @classmethod
    def from_config(cls, config, split="train"):
        keys = (
            "dataset_dir", "normalization_stats_path", "urdf_path", "ee_link", "gripper_closed", "gripper_open",
            "train_ratio", "seed", "num_frames", "video_stride", "window_stride", "height", "width", "modality",
            "multiview", "target_camera", "camera_layout",
            "action_mode", "normalize_mode", "unify_action", "unify_action_map", "unify_state_map",
            "tactile_spec", "text_cache_dir",
        )
        return cls(**{key: config[key] for key in keys if key in config}, split=split)

    def __len__(self):
        return self.cumulative_windows[-1]

    def __getitem__(self, item):
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)
        episode_position = bisect.bisect_right(self.cumulative_windows, item)
        previous = self.cumulative_windows[episode_position - 1] if episode_position else 0
        start = (item - previous) * self.window_stride
        episode = self.episodes[episode_position]
        state, action, task_indices = self.index.read(episode)
        action_indices = start + np.arange(32)
        action_valid = action_indices < len(state) - 1
        raw_actions = self.kinematics.to_eef10(action[np.minimum(action_indices, len(state) - 2)])
        raw_state = self.kinematics.to_eef10(state[start : start + 1])
        if self.phase2_transform is not None:
            normalized_action = self.phase2_transform.normalize_actions(raw_actions, raw_state[0])
            normalized_action[~action_valid] = 0
            normalized_state = self.phase2_transform.normalize(raw_state)
        else:
            normalized_action = apply_normalization(raw_actions, self.normalization_stats["eef"], "min-max")
            normalized_state = apply_normalization(raw_state, self.normalization_stats["eef_state"], "min-max")
        unified_action, dimension_mask = map_to_unify(normalized_action, self.mapping)
        unified_state, _ = map_to_unify(normalized_state, self.mapping)
        video_indices = start + np.arange(0, 33, 4)
        video_valid = video_indices < len(state)
        clamped_indices = np.minimum(video_indices, len(state) - 1).tolist()
        videos = {
            camera: decode_video_frames(
                str(self.index.path(episode, camera)), clamped_indices,
                int(self.index.info["features"][camera]["shape"][0]),
                int(self.index.info["features"][camera]["shape"][1]),
            )
            for camera in self.cameras
        }
        video = [
            compose_observation({camera: videos[camera][position] for camera in self.cameras}, self.modality, self.height, self.width)
            for position in range(9)
        ]
        result = {
            "video": video,
            "first_frame_image": [video[0]],
            "prompt": format_prompt_for_inference(self.index.tasks[int(task_indices[start])]),
            "action": torch.from_numpy(unified_action),
            "action_mask": torch.from_numpy(action_valid[:, None] & dimension_mask[None, :]),
            "proprio": torch.from_numpy(unified_state),
            "proprio_mask": torch.from_numpy(dimension_mask[None, :].copy()),
            "video_mask": torch.from_numpy(video_valid),
            "training_modality": self.training_modality,
            "source_kind": "robot", "source_id": self.index.root.name,
            "episode_index": int(episode["episode_index"]), "episode_start_frame": int(start),
            "action_semantics": "future_state_target",
            "action_time_offsets_s": torch.arange(1, 33, dtype=torch.float32) / self.index.fps,
            "action_label_time_offsets_s": torch.arange(1, 33, dtype=torch.float32) / self.index.fps,
            "video_time_offsets_s": torch.arange(0, 33, 4, dtype=torch.float32) / self.index.fps,
        }
        if self._text_cache is not None:
            result["text_embed"], result["text_len"] = self._text_cache.get(result["prompt"])
        if self.modality == "visuotactile":
            result.update(self.tactile_window(episode, start))
        return result

    def tactile_window(self, episode, start):
        times = np.arange(int(episode["length"]), dtype=np.float64) / self.index.fps
        reference = start / self.index.fps
        hc, hv, fi, fv = select_tactile_times(
            reference, times, self.history_times, self.future_times,
            max_age_s=self.history_max_age_s, future_tolerance_s=self.future_tolerance_s,
        )
        indices, time_valid = np.r_[hc, fi], np.r_[hv, fv]
        packet_valid = self.index.tactile_validity(episode)
        valid = time_valid[:, None] & packet_valid[indices]
        obs_rows, obs_valid = hc, valid[:len(hc)]
        if self.streaming_touch:
            from touchwam.tactile.intensity_store import context_times

            queries = reference + context_times(self.future_times, self.history_times)
            context_rows, in_episode = _causal_tactile_rows(times, queries, self.history_max_age_s)
            context_valid = in_episode[:, None] & packet_valid[context_rows]
            obs_rows = np.r_[hc, context_rows]
            obs_valid = np.concatenate((obs_valid, context_valid))
            valid[len(hc):] &= context_valid.reshape(len(fi), len(hc), -1)[:, -1]
        wanted = np.union1d(indices[valid.any(axis=1)], obs_rows[obs_valid.any(axis=1)]).tolist()
        decoded = {
            camera: decode_video_frames(str(self.index.path(episode, camera)), wanted,
                                        *self.index.info["features"][camera]["shape"][:2])
            for camera in TACTILE_CAMERAS
        }
        h, f, n = len(hc), len(fi), len(TACTILE_CAMERAS)
        maps = torch.zeros(h + f, n, 3, self.tactile_map_size, self.tactile_map_size)
        observations = torch.zeros(len(obs_rows), n, 3, *self.tactile_observation_shape,
                                   dtype=torch.uint8 if self.streaming_touch else torch.float32)
        for position, frame_index in enumerate(wanted):
            frames = {camera: decoded[camera][position] for camera in TACTILE_CAMERAS}
            for rows, enabled, output, size in (
                (indices, valid, maps, self.tactile_map_size),
                (obs_rows, obs_valid, observations, self.tactile_observation_shape),
            ):
                matches = np.flatnonzero((rows == frame_index) & enabled.any(axis=1))
                if len(matches):
                    pixels = build_tactile_frame(frames, size, as_uint8=output.dtype == torch.uint8)
                    mask = torch.from_numpy(enabled[matches])[:, :, None, None, None]
                    output[matches] = pixels[None] * mask
        result = {
            "tactile_maps": maps[:h], "tactile_valid": torch.from_numpy(valid[:h].copy()),
            "future_tactile_maps": maps[h:], "future_tactile_valid": torch.from_numpy(valid[h:].copy()),
            "tactile_region_names": list(TACTILE_REGIONS), "tactile_sensor_names": [TACTILE_SENSOR] * n,
            "tactile_layout_present": torch.ones(n, dtype=torch.bool),
            "tactile_spatial_valid": torch.ones(n, 1, self.tactile_map_size, self.tactile_map_size, dtype=torch.bool),
            "tactile_query_mask": torch.ones(f, n, dtype=torch.bool), "tactile_codec": TACTILE_CODEC,
            "tactile_history_times_s": torch.tensor(self.history_times, dtype=torch.float32),
            "future_tactile_times_s": torch.tensor(self.future_times, dtype=torch.float32),
            "tactile_history_source_times_s": torch.tensor(np.where(hv, times[hc] - reference, np.nan), dtype=torch.float32),
            "future_tactile_source_times_s": torch.tensor(np.where(fv, times[fi] - reference, np.nan), dtype=torch.float32),
            "tactile_native_fps": self.index.fps, "tactile_observation_shape": self.tactile_observation_shape,
            "tactile_observation_maps": observations[:h],
            "tactile_observation_spatial_valid": torch.ones(n, 1, *self.tactile_observation_shape, dtype=torch.bool),
            "tactile_encoder_names": [self.tactile_encoder_name] * n,
        }
        if self.streaming_touch:
            result["future_tactile_observation_maps"] = observations[h:]
            result["future_tactile_context_valid"] = torch.from_numpy(context_valid)
        return result
