"""HandsOn v2.1 RGB + EEF52 reader for TouchWAM simulation fine-tuning.

The released HandsOn data is LeRobot v2.1: one parquet file and three MP4
streams per episode.  TouchWAM consumes the same 33-frame/32-action window as
Bench2Dex, so this adapter converts each world-palm EEF52 command to the
TouchWAM 58-D raw layout (left side first, then right), scatters it into
the canonical 80-D action space, and keeps only RGB/action supervision.
"""

from __future__ import annotations

import bisect
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from PIL import Image

from touchwam.data.bases import BaseDataset
from touchwam.data.transforms.multiview import assemble_multiview_layout
from touchwam.data.utils.encode_cache import digest
from touchwam.data.utils.handson_frame_cache import HandsOnFrameCache, frame_cache_identity
from touchwam.data.utils.normalization import apply_normalization
from touchwam.data.utils.unify_action import map_to_unify, parse_unify_spec
from touchwam.data.utils.video_io import decode_video_frames


CAMERAS = ("front", "wrist_left", "wrist_right")
UNIFY_MAP = ["0-8", "10-12", "14-26", "28-31", "34-42", "44-46", "48-60", "62-65"]
DST = parse_unify_spec(UNIFY_MAP)



def assemble_handson_layout(frames, height, width, resize_mode="stretch"):
    """Compose RGB views, including the released HandsOn letterbox transform."""
    if resize_mode == "stretch":
        return assemble_multiview_layout(frames, CAMERAS, height, width)
    if resize_mode != "letterbox":
        raise ValueError(f"Unknown HandsOn image resize mode: {resize_mode}")
    # Matches TsinghuaC3I/HandsOn policies/native/wam_images.py.
    top = int(round(height * 2 / 3))
    sizes = ((width, top), (width // 2, height - top), (width - width // 2, height - top))
    origins = ((0, 0), (0, top), (width // 2, top))
    canvas = Image.new("RGB", (width, height))
    for camera, (w, h), (x, y) in zip(CAMERAS, sizes, origins):
        image = frames[camera]
        factor = min(w / image.width, h / image.height)
        image = image.resize((max(1, round(image.width * factor)), max(1, round(image.height * factor))),
                             Image.Resampling.BILINEAR)
        canvas.paste(image, (x + (w - image.width) // 2, y + (h - image.height) // 2))
    return canvas


def eef52_to_unified58(values: np.ndarray) -> np.ndarray:
    """Convert HandsOn ``right,left`` EEF52 to TouchWAM ``left,right`` 58-D.

    Each EEF52 side is ``xyz(3), rotvec(3), joints(20)``.  TouchWAM stores
    ``xyz(3), rot6d(6), joints(20)`` per side.  Rotation columns are kept
    unnormalised; the canonical normalisation artifact pins them to identity
    statistics.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[-1] != 52 or not np.isfinite(values).all():
        raise ValueError(f"expected finite (T,52) EEF52 values, got {values.shape}")
    parts = []
    # HandsOn's policy schema is explicitly right then left.  TouchWAM's
    # canonical slots are left then right (the same order as Bench2Dex), so
    # reorder the two 26-D sides at this boundary.
    for offset in (26, 0):
        side = values[:, offset : offset + 26]
        matrix = Rotation.from_rotvec(side[:, 3:6]).as_matrix()
        parts.append(np.concatenate((side[:, :3], matrix[:, :, 0], matrix[:, :, 1], side[:, 6:]), axis=-1))
    return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)


def _validate_stats(raw: dict, dim: int = 58, *, require_minmax: bool = False) -> dict:
    if "norm_stats" in raw and isinstance(raw["norm_stats"], dict):
        raw = raw["norm_stats"]
    required = ("mean", "std", "min", "max", "q01", "q99")
    if require_minmax:
        required += ("min", "max")
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"HandsOn action stats missing {missing}; provide a converted 58-D stats artifact")
    out = {k: np.asarray(raw[k], dtype=np.float32) for k in required}
    out.setdefault("min", np.full(dim, -1.0, dtype=np.float32))
    out.setdefault("max", np.full(dim, 1.0, dtype=np.float32))
    if any(v.shape != (dim,) for v in out.values()):
        raise ValueError(f"HandsOn action stats must have shape ({dim},)")
    # Rotation6D is geometrically coupled and must pass through unchanged.
    rot = tuple(range(3, 9)) + tuple(range(32, 38))
    for key, neutral in (("mean", 0.0), ("std", 1.0), ("min", -1.0), ("max", 1.0), ("q01", -1.0), ("q99", 1.0)):
        if not np.allclose(out[key][list(rot)], neutral, atol=1e-5):
            raise ValueError(f"HandsOn stats distort rot6d in {key}; regenerate with identity-pinned dims")
    return out


def _convert_stats_52_to_58(raw: dict) -> dict:
    """Lift official HandsOn 52-D train statistics into TouchWAM's 58-D layout.

    Rotvec statistics cannot be converted to rot6d statistics by an affine
    transform.  The unified contract therefore pins both rot6d blocks to the
    pass-through identity, while positions and scalar finger joints are copied
    after the official right→left side reorder.
    """
    if "norm_stats" in raw and isinstance(raw["norm_stats"], dict):
        raw = raw["norm_stats"]
    required = ("mean", "std", "min", "max", "q01", "q99")
    if any(k not in raw for k in required):
        raise ValueError("HandsOn 52-D statistics require mean/std/q01/q99")
    src = {k: np.asarray(raw[k], dtype=np.float32) for k in required}
    src["min"] = np.asarray(raw.get("min", [-1.0] * 52), dtype=np.float32)
    src["max"] = np.asarray(raw.get("max", [1.0] * 52), dtype=np.float32)
    if any(v.shape != (52,) for v in src.values()):
        raise ValueError("HandsOn raw statistics must have shape (52,)")
    neutral = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0}
    output_keys = required
    dst = {k: np.empty(58, dtype=np.float32) for k in output_keys}
    for k in output_keys:
        dst[k][3:9] = neutral[k]
        dst[k][32:38] = neutral[k]
        dst[k][0:3] = src[k][26:29]
        dst[k][9:29] = src[k][32:52]
        dst[k][29:32] = src[k][0:3]
        dst[k][38:58] = src[k][6:26]
    return _validate_stats(dst)


def _load_stat_pair(path: Path) -> tuple[dict, dict]:
    raw = json.loads(path.read_text())
    nested = raw.get("norm_stats") if isinstance(raw, dict) else None
    if isinstance(nested, dict) and isinstance(nested.get("actions"), dict):
        action_raw = nested["actions"]
        state_raw = nested.get("state", action_raw)
    elif isinstance(raw, dict) and isinstance(raw.get("actions"), dict):
        action_raw = raw["actions"]
        state_raw = raw.get("state", action_raw)
    else:
        action_raw = state_raw = raw
    action = _convert_stats_52_to_58(action_raw) if len(action_raw.get("mean", [])) == 52 else _validate_stats(action_raw)
    state = _convert_stats_52_to_58(state_raw) if len(state_raw.get("mean", [])) == 52 else _validate_stats(state_raw)
    return action, state


class HandsOnStore:
    """Immutable index and path contract for one published HandsOn revision."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve(strict=True)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        if self.info.get("codebase_version") != "v2.1" or self.info.get("fps") != 30:
            raise ValueError("HandsOn reader expects the v2.1 30-Hz publication")
        schema_path = self.root / "meta/handson_policy_schema.json"
        if schema_path.exists():
            schema = json.loads(schema_path.read_text())
            expected = {"schema_id": "handson.policy.world_palm_command_eef52.v1",
                        "state_dim": 52, "action_dim": 52, "side_order": ["right", "left"],
                        "pose_frame": "simulation_world", "state_semantics": "current_measured",
                        "action_semantics": "absolute_controller_command",
                        "use_delta_state_actions": False, "fps": 30}
            if any(schema.get(key) != value for key, value in expected.items()):
                raise ValueError("HandsOn policy schema must use measured state and absolute world-palm EEF52 commands")
        manifest = self.root / "source_manifest.jsonl"
        self.manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        self._validate_rows()
        self.language = None

    def _validate_rows(self):
        if not self.rows:
            raise ValueError("HandsOn source manifest is empty")
        for row in self.rows:
            if row.get("representation") != "world_palm_command_eef52_v1":
                raise ValueError("HandsOn representation is not world_palm_command_eef52_v1")
            if row.get("fps") != 30 or int(row.get("frames", 0)) <= 0:
                raise ValueError(f"invalid HandsOn episode row: {row.get('episode_index')}")
            data = (self.root / row["data_path"]).resolve(strict=True)
            if not data.is_relative_to(self.root):
                raise ValueError("HandsOn data path escapes the publication root")
            for camera in CAMERAS:
                video = (self.root / row["video_paths"][camera]).resolve(strict=True)
                if not video.is_relative_to(self.root):
                    raise ValueError("HandsOn video path escapes the publication root")

    def configure_language(self, mode, seed):
        if mode not in ("canonical", "train"):
            raise ValueError(f"Unknown HandsOn language mode: {mode}")
        if mode == "canonical":
            return
        sampler_path = self.root / "code/prompt_sampler.py"
        spec = importlib.util.spec_from_file_location("handson_published_prompt_sampler", sampler_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        bank_path = self.root / "language/prompt_paraphrases.json"
        self.language = module.PromptSampler(bank_path, seed=int(seed))
        self.language_contract = {
            "mode": mode, "seed": int(seed),
            "bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
            "sampler_sha256": hashlib.sha256(sampler_path.read_bytes()).hexdigest(),
        }

    def prompts(self):
        prompts = {r["prompt"] for r in self.rows}
        if self.language is not None:
            for row in self.rows:
                _, entry = self.language.by_task_prompt[(row["source_task"], row["prompt"])]
                prompts.update(entry["train"])
        return sorted(prompts)

    def encode_cache_prompts(self):
        return self.prompts()

    def encode_cache_text_signature(self):
        signature = {"dataset": "HandsOnV21", "manifest_sha256": self.manifest_sha256,
                     "prompts_sha256": digest(self.prompts()), "max_length": 512}
        if self.language is not None:
            signature["language"] = self.language_contract
        return signature


class HandsOnDataset(BaseDataset):
    training_modality = "video_action"
    tactile_observation_shape = None
    action_dim = 80

    def __init__(self, store: HandsOnStore, *, split="train", height=384, width=320,
                 window_stride=1, normalize_mode="min-max", action_stats_path=None,
                 text_cache_dir=None, horizon=32, video_stride=4, frame_cache_dir=None, latent_cache_dir=None,
                 image_resize_mode="stretch", language_mode="canonical", language_seed=0):
        if split not in ("train", "validation", "val"):
            raise ValueError(f"unknown HandsOn split {split!r}")
        if int(horizon) != 32 or int(video_stride) != 4:
            raise ValueError("TouchWAM HandsOn windows require horizon=32 and video_stride=4")
        self.store, self.height, self.width = store, int(height), int(width)
        if image_resize_mode not in ("stretch", "letterbox"):
            raise ValueError(f"Unknown HandsOn image resize mode: {image_resize_mode}")
        self.image_resize_mode = image_resize_mode
        self.epoch = 0
        store.configure_language(language_mode, language_seed)
        self.normalize_mode = normalize_mode
        self.horizon, self.video_stride = 32, 4
        self.split = "validation" if split == "val" else split
        stats_path = Path(action_stats_path) if action_stats_path else None
        if stats_path is None:
            raise ValueError("HandsOn requires action_stats_path containing converted 58-D stats")
        self.normalization_stats_path = str(stats_path.resolve(strict=True))
        self.action_stats, self.state_stats = self._load_normalization(stats_path)
        self.stats = self.action_stats
        self._text_cache = None
        if text_cache_dir:
            from touchwam.data.utils.encode_cache import TextCache
            self._text_cache = TextCache(text_cache_dir, store)
        self.episodes = [(i, row) for i, row in enumerate(store.rows) if row["split"] == self.split]
        self.windows, self.offsets = [], [0]
        for i, row in self.episodes:
            count = max(0, (int(row["frames"]) - 33) // int(window_stride) + 1)
            if count:
                self.windows.append((i, row, int(window_stride)))
                self.offsets.append(self.offsets[-1] + count)
        if not self.windows:
            raise ValueError(f"HandsOn {self.split} has no 33-frame windows")
        self._frame_cache = None
        if frame_cache_dir and self.split == "train":
            count = sum(int(row["frames"]) >= 33 for _, row in self.episodes)
            identity = frame_cache_identity(store.manifest_sha256, self.split, self.height, self.width,
                                            CAMERAS, count, image_resize_mode=self.image_resize_mode)
            self._frame_cache = HandsOnFrameCache(frame_cache_dir, identity)
        self._latent_cache = None
        if latent_cache_dir and self.split == "train":
            from touchwam.data.utils.encode_cache import LatentCache

            self._latent_cache = LatentCache(latent_cache_dir, self)
        self.dst = DST
        self.training_data_contract = {
            "dataset_type": "handson_v21", "split": self.split,
            "manifest_sha256": self.store.manifest_sha256,
            "normalization_sha256": hashlib.sha256(Path(self.normalization_stats_path).read_bytes()).hexdigest(),
            "training_modality": self.training_modality, "fps": 30,
            "horizon": 32, "video_frames": 9, "video_stride": 4,
             "action_representation": "eef52_right_left_to_unified58_to_unified80",
            "action_semantics": "absolute_controller_command",
            "state_semantics": "current_measured",
            "pose_frame": "simulation_world",
            "hand_slot_layout": "wuji20_unified_slots_v1",
            "image_resize_mode": self.image_resize_mode,
            "language": getattr(store, "language_contract", {"mode": "canonical"}),
        }

    def _load_normalization(self, path):
        return _load_stat_pair(path)

    def _normalize_chunk(self, action, state):
        return (apply_normalization(action, self.action_stats, self.normalize_mode),
                apply_normalization(state, self.state_stats, self.normalize_mode))

    @classmethod
    def from_config(cls, config, split="train"):
        def get(k, d=None):
            try:
                return config.get(k, d)
            except AttributeError:
                return config[k] if k in config else d
        if get("action_mode", "eef") != "eef" or not get("unify_action", True):
            raise ValueError("HandsOn requires absolute EEF actions in the unified action space")
        for key in ("unify_action_map", "unify_state_map"):
            mapping = get(key)
            if mapping is not None and not np.array_equal(parse_unify_spec(mapping), DST):
                raise ValueError(f"HandsOn {key} differs from its Wuji20 unified hand-slot contract")
        return cls(HandsOnStore(get("data_root")), split=split,
                   height=get("height", 384), width=get("width", 320),
                   window_stride=get("window_stride", 1), normalize_mode=get("normalize_mode", "min-max"),
                   action_stats_path=get("action_stats_path"), text_cache_dir=get("text_cache_dir"),
                   horizon=get("horizon", 32), video_stride=get("video_stride", 4),
                   frame_cache_dir=get("frame_cache_dir"), latent_cache_dir=get("latent_cache_dir"),
                   image_resize_mode=get("image_resize_mode", "stretch"),
                   language_mode=get("language_mode", "canonical"), language_seed=get("language_seed", 0))

    @property
    def normalization_sources(self):
        return {"handson": {"training_modality": "video_action",
                "config": {"action_mode": "eef", "normalize_mode": self.normalize_mode,
                           "unify_action": True, "unify_action_map": UNIFY_MAP,
                           "unify_state_map": UNIFY_MAP, "camera_layout": list(CAMERAS),
                           "image_resize_mode": self.image_resize_mode},
                "stats_payload": {"eef": self.action_stats, "eef_state": self.state_stats}}}

    def encode_cache_prompts(self):
        return self.store.prompts()

    def encode_cache_text_signature(self):
        return self.store.encode_cache_text_signature()

    def __len__(self):
        return self.offsets[-1]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def encode_cache_latent_signature(self):
        signature = {
            'dataset': 'HandsOnV21',
            'manifest_sha256': self.store.manifest_sha256,
            'split': self.split,
            'height': self.height,
            'width': self.width,
            'video_stride': self.video_stride,
            'video_frames': 9,
            'window_stride': self.windows[0][2],
            'camera_layout': list(CAMERAS),
            'num_windows': len(self),
            'window_index_order': 'source_manifest_episode_then_start',
            'rgb_rendering': 'handson-rgb-episode-zip-v1',
            'vae_batch': 48,
            'vae_encode_options': {'channels_last': True, 'fused_norm': True, 'cudnn_benchmark': True},
        }
        if self.image_resize_mode != "stretch":
            signature['image_resize_mode'] = self.image_resize_mode
            signature['rgb_rendering'] = 'handson-rgb-letterbox-episode-zip-v1'
        return signature

    def encode_cache_window_table(self):
        result = np.empty((len(self), 3), np.int32)
        for seg, (episode, _, stride) in enumerate(self.windows):
            lo, hi = self.offsets[seg : seg + 2]
            result[lo:hi, 0] = 0
            result[lo:hi, 1] = episode
            result[lo:hi, 2] = np.arange(hi - lo, dtype=np.int32) * stride
        return result

    @staticmethod
    @lru_cache(maxsize=16)
    def _numeric(path: str):
        import pyarrow.parquet as pq
        table = pq.read_table(path, columns=["observation.state", "action", "timestamp", "frame_index"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if state.shape != action.shape or state.ndim != 2 or state.shape[1] != 52:
            raise ValueError(f"HandsOn parquet has invalid state/action shape: {path}")
        return state, action, table["timestamp"].to_numpy(), table["frame_index"].to_numpy()

    def _video(self, row, frame_indices):
        if self._frame_cache is not None:
            return self._frame_cache.read(row["episode_index"], frame_indices)
        decoded = {}
        for camera in CAMERAS:
            video_path = str((self.store.root / row["video_paths"][camera]).resolve(strict=True))
            height, width = self.height, self.width
            if self.image_resize_mode == "letterbox":
                height, width = self.store.info["features"][f"observation.images.{camera}"]["shape"][:2]
            decoded[camera] = decode_video_frames(video_path, frame_indices, height, width)
            if len(decoded[camera]) != len(frame_indices):
                raise ValueError(f"HandsOn video stream is shorter than the parquet episode: {video_path}")
        return [assemble_handson_layout(dict(zip(CAMERAS, frames)), self.height, self.width, self.image_resize_mode)
                for frames in zip(*(decoded[camera] for camera in CAMERAS))]

    def __getitem__(self, index):
        if not 0 <= int(index) < len(self):
            raise IndexError(index)
        seg = bisect.bisect_right(self.offsets, int(index)) - 1
        ep_index, row, stride = self.windows[seg]
        start = (int(index) - self.offsets[seg]) * stride
        data_path = (self.store.root / row["data_path"]).resolve(strict=True)
        state52, action52, timestamps, frames = self._numeric(str(data_path))
        if start + 32 >= len(action52):
            raise ValueError("HandsOn window crosses episode boundary")
        raw_action = eef52_to_unified58(action52[start : start + 32])
        raw_state = eef52_to_unified58(state52[start : start + 1])
        action, state = self._normalize_chunk(raw_action, raw_state)
        action, action_mask = map_to_unify(action, self.dst, unify_dim=80)
        state, state_mask = map_to_unify(state, self.dst, unify_dim=80)
        frame_indices = [int(frames[start + t]) for t in range(0, 33, 4)]
        if self._latent_cache is None:
            video = self._video(row, frame_indices)
            visual = {"video": video, "first_frame_image": [video[0]]}
        else:
            visual = {"video": None, "first_frame_image": None,
                      "video_latents": self._latent_cache.get(int(index)),
                      "video_shape": (9, self.height, self.width)}
        prompt = row["prompt"]
        if self.store.language is not None:
            mode = "train" if self.split == "train" else "canonical"
            prompt = self.store.language.sample(row["source_task"], prompt, row["episode_uid"],
                                                int(frames[start]), epoch=self.epoch, split=mode)["prompt"]
        cached = {}
        if self._text_cache is not None:
            cached["text_embed"], cached["text_len"] = self._text_cache.get(prompt)
        am = np.broadcast_to(action_mask, action.shape).copy()
        sm = np.broadcast_to(state_mask, state.shape).copy()
        return {**cached, **visual, "training_modality": "video_action", "vace_video": None,
                "video_mask": torch.ones(9, dtype=torch.bool),
                "action": torch.from_numpy(action.astype(np.float32)), "action_mask": torch.from_numpy(am),
                "proprio": torch.from_numpy(state.astype(np.float32)), "proprio_mask": torch.from_numpy(sm),
                "prompt": prompt, "episode_index": int(row["episode_index"]),
                "frame_index": int(frames[start]), "timestamp": float(timestamps[start])}


from touchwam.data.bench2dex_tactile import Bench2DexTactileMixture


class HandsOnMixture(Bench2DexTactileMixture):
    training_modality = "video_action"
    tactile_observation_shape = None
    dataset_class = HandsOnDataset

    @property
    def normalization_sources(self):
        return self.datasets[0].normalization_sources

    def encode_cache_prompts(self):
        return self.datasets[0].encode_cache_prompts()

    def encode_cache_text_signature(self):
        return self.datasets[0].encode_cache_text_signature()

    def set_epoch(self, epoch):
        for dataset in self.datasets:
            dataset.set_epoch(epoch)
        super().set_epoch(epoch)

    @classmethod
    def from_config(cls, config, split="train"):
        dataset = cls.dataset_class.from_config(config, split=split)
        result = cls([dataset], ["handson"], seed=int(config.get("seed", 42)), split=split)
        result.training_data_contract = dataset.training_data_contract
        return result


__all__ = ["HandsOnStore", "HandsOnDataset", "HandsOnMixture", "eef52_to_unified58", "UNIFY_MAP", "assemble_handson_layout"]
