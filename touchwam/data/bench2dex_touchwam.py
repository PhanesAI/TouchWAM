"""TouchWAM native Bench2Dex data adapter; no expanded tactile cache.

Import this module before build_dataset to register bench2dex_touchwam_native.
All tensors follow the regional tactile contract used by the pretrained model.
"""
import bisect
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.nn import functional as F

from touchwam.data.bases import BaseDataset
from touchwam.data.bench2dex_tactile import Bench2DexTactileMixture, CAMERAS, _decode_rgb
from touchwam.data.transforms.multiview import assemble_multiview_layout
from touchwam.data.utils.normalization import apply_normalization
from touchwam.data.utils.unify_action import map_to_unify, parse_unify_spec

from touchwam.data.bench2dex_embodiment import REGION_ORDER
from touchwam.data.bench2dex_touchwam_view import REGIONS, SCHEMA, SITES, UNIFY, sha256

# Per-task releases of any Bench2Dex robot (scripts/data/bench2dex/build_pertask.py):
# the manifest names its fingertip sites, regions and 80-D slot map.
SCHEMA_V3 = "bench2dex_touchwam_native_v3"


class NativeTactileStore:
    def __init__(self, manifest_path, *, require_ready=True, source_root=None):
        """``source_root`` reads the raw HDF5 from a copy (e.g. /dev/shm) instead of the
        published root; every file must still carry the published size and mtime."""
        path = Path(manifest_path).resolve(strict=True)
        self.digest = sha256(path)
        self.root = path.parent
        self.meta = json.loads(path.read_text())
        m = self.meta
        self.schema = m.get("schema")
        if self.schema == SCHEMA_V3:
            self.sites, self.regions = list(m.get("site_names", [])), list(m.get("region_names", []))
            self.unify_map = list(m.get("unify_action_map", []))
        else:
            self.sites, self.regions, self.unify_map = list(SITES), list(REGIONS), list(UNIFY)
        n = len(self.sites)
        if require_ready:
            ready = json.loads((self.root / "READY.json").read_text())
            for name, digest in ready["files"].items():
                if sha256(self.root / name) != digest:
                    raise ValueError(f"Publication identity changed: {name}")
        if (self.schema not in (SCHEMA, SCHEMA_V3) or m.get("codec") != "tactile_intensity_v1"
                or not 0 < n <= len(REGION_ORDER) or len(set(self.sites)) != n
                or len(self.regions) != n or not set(self.regions) <= set(REGION_ORDER)
                or len(set(self.regions)) != n
                or m.get("site_names") != self.sites or m.get("region_names") != self.regions
                or m.get("sensor_names") != ["bench2dex_sim"] * n
                or m.get("encoder_names") != ["SharpaWave"] * n
                or m.get("fps") != 20 or m.get("history_rows") != [-3, -2, -1, 0]
                or m.get("future_rows") != list(range(2, 17, 2))
                or m.get("unify_action_map") != self.unify_map):
            raise ValueError("Bench2Dex publication contract mismatch")
        self.source_root = Path(source_root or m["source_root"]).resolve(strict=True)
        self.prepared_root = self.resolve(m["prepared_root"])
        self.action_stats = self.resolve(m["action_stats"])
        self.episodes = m["episodes"]
        for source in self.episodes:
            self.source_path(source)
        if sha256(self.resolve(m["source_manifest"])) != m["source_manifest_sha256"]:
            raise ValueError("Original split/action manifest changed")
        if sha256(self.action_stats) != m["action_stats_sha256"]:
            raise ValueError("Original action statistics changed")

    def resolve(self, value):
        """Absolute paths or paths relative to the manifest (per-task releases)."""
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def encode_cache_prompts(self):
        # Prompts are task instructions, not held-out observations/labels.
        return sorted({e["prompt"] for e in self.episodes.values()})

    def encode_cache_text_signature(self):
        from touchwam.data.utils.encode_cache import digest, TEXT_MAX_LENGTH
        return {"dataset": "Bench2DexTouchWAMNative", "manifest_sha256": self.digest,
                "prompts_sha256": digest(self.encode_cache_prompts()), "max_length": TEXT_MAX_LENGTH}

    def source_path(self, source):
        p = (self.source_root / source).resolve(strict=True)
        if not p.is_relative_to(self.source_root):
            raise ValueError("Source path escapes published root")
        st = p.stat()
        if {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns} != self.episodes[source]["stamp"]:
            raise ValueError(f"Source changed: {source}")
        return p

    def window(self, source, start, *, h5=None):
        ep = self.episodes[source]
        if type(start) is not int:
            raise ValueError("Source row must be an integer")
        segment = next(((a, b) for a, b in ep["segments"] if a <= start and start + 16 < b), None)
        if segment is None:
            raise ValueError("Future tactile window crosses a valid segment boundary")
        p = self.source_path(source)
        if h5 is None:
            with h5py.File(p, "r") as h:
                return self._read(h, start, *segment)
        if Path(h5.filename).resolve() != p:
            raise ValueError("Wrong HDF5 episode supplied for tactile window")
        return self._read(h5, start, *segment)

    def _read(self, h, start, first, end):
        n = len(self.sites)
        hi = np.arange(start - 3, start + 1)
        fi = start + np.arange(2, 17, 2)
        hv = np.broadcast_to((hi >= first)[:, None], (4, n)).copy()
        raw_h = np.zeros((4, n, 240, 240), dtype=np.uint8)
        raw_f = np.empty((8, n, 240, 240), dtype=np.uint8)
        rows = np.unique(np.r_[hi[hi >= first], fi])
        for i, site in enumerate(self.sites):
            ds = h[f"robot/tactile/tacmap/{site}"]
            if ds.dtype != np.uint8 or ds.shape[1:] != (240, 240):
                raise ValueError("Native tacmap schema changed")
            # Read each requested gzip frame once, including overlapping rows.
            # h5py fancy indexing builds expensive scattered hyperslabs for
            # [T,240,240]. Native storage is chunked one frame at a time.
            raw = np.stack([ds[int(row)] for row in rows])
            raw_h[hi >= first, i] = raw[np.searchsorted(rows, hi[hi >= first])]
            raw_f[:, i] = raw[np.searchsorted(rows, fi)]
        def labels(raw):
            t, n = raw.shape[:2]
            return F.interpolate(torch.from_numpy(raw).reshape(t*n, 1, 240, 240).float() / 255,
                                 (32, 32), mode="area").reshape(t, n, 1, 32, 32)
        obs = np.zeros((4, n, 1, 224, 224), dtype=np.float32)
        for t, i in np.argwhere(hv):
            obs[t, i, 0] = cv2.resize(raw_h[t, i], (224,224), interpolation=cv2.INTER_AREA)
        obs *= 1 / 255
        ht = np.arange(-3, 1, dtype=np.float32) / 20
        ft = np.arange(2, 17, 2, dtype=np.float32) / 20
        return {
            "training_modality": "video_action_tactile",
            "tactile_maps": labels(raw_h), "tactile_valid": torch.from_numpy(hv),
            "future_tactile_maps": labels(raw_f), "future_tactile_valid": torch.ones(8,n,dtype=torch.bool),
            "tactile_observation_maps": torch.from_numpy(obs),
            "tactile_observation_shape": (224,224),
            "tactile_observation_spatial_valid": torch.ones(n,1,224,224,dtype=torch.bool),
            "tactile_spatial_valid": torch.ones(n,1,32,32,dtype=torch.bool),
            "tactile_query_mask": torch.ones(8,n,dtype=torch.bool),
            "tactile_layout_present": torch.ones(n,dtype=torch.bool),
            "tactile_region_names": list(self.regions), "tactile_sensor_names": ["bench2dex_sim"]*n,
            "tactile_encoder_names": ["SharpaWave"]*n, "tactile_codec": "tactile_intensity_v1",
            "tactile_fps": 20, "tactile_native_fps": 20,
            "tactile_history_times_s": torch.from_numpy(ht), "future_tactile_times_s": torch.from_numpy(ft),
            "tactile_history_source_times_s": torch.from_numpy(np.where(hi >= first, ht, np.nan)),
            "future_tactile_source_times_s": torch.from_numpy(ft.copy()),
            "future_tactile_offsets": torch.arange(2,17,2),
        }


class Bench2DexTouchWAMDataset(BaseDataset):
    training_modality = "video_action_tactile"
    tactile_observation_shape = (224, 224)
    action_dim = 80

    def __init__(self, store, *, split, task_name=None, height=384, width=320, normalize_mode="min-max", text_cache_dir=None):
        if split not in ("train", "val"):
            raise ValueError("Unknown split")
        self.store, self.height, self.width, self.normalize_mode = store, height, width, normalize_mode
        self._text_cache = None
        if text_cache_dir:
            from touchwam.data.utils.encode_cache import TextCache
            self._text_cache = TextCache(text_cache_dir, store)
        from touchwam.data.utils.stats_io import load_stats_dict

        self.normalization_stats_path = str(store.action_stats)
        self.stats = load_stats_dict(self.normalization_stats_path)
        self.episodes = [(source, e) for source, e in store.episodes.items()
                         if e["split"] == split and (task_name is None or e["task_name"] == task_name)]
        self.numeric, self.windows, self.offsets = [], [], [0]
        for idx, (source, e) in enumerate(self.episodes):
            p = store.prepared_root / e["numeric"]
            if sha256(p) != e["numeric_sha256"]:
                raise ValueError(f"Action/state values changed: {p}")
            with np.load(p, allow_pickle=False) as z:
                self.numeric.append((z["action"], z["state"]))
            for a,b in e["segments"]:
                count = max(0,b-a-32)
                if count:
                    self.windows.append((idx, a))
                    self.offsets.append(self.offsets[-1] + count)
        if len(self) == 0:
            raise ValueError("Empty task/split")
        self.dst = parse_unify_spec(store.unify_map)
        if len(self.dst) != self.numeric[0][0].shape[1]:
            raise ValueError("Unify map width differs from the label sidecars")
        self.training_data_contract = {"dataset_type": "bench2dex_touchwam_native", "split": split,
            "task_name": task_name, "manifest_sha256": store.digest,
            "normalization_sha256": store.meta["action_stats_sha256"], "unify_action_map": store.unify_map,
            "tactile_normalization_sha256": sha256(store.root / "normalization.json"),
            "training_modality": self.training_modality, "tactile_fps": 20,
            "tactile_observation_shape": [224,224]}

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        seg = bisect.bisect_right(self.offsets, index)-1
        idx, first = self.windows[seg]
        start = first + index-self.offsets[seg]
        source, ep = self.episodes[idx]
        actions, states = self.numeric[idx]
        action = apply_normalization(actions[start:start+32], self.stats["eef"], self.normalize_mode)
        state = apply_normalization(states[start:start+1], self.stats["eef_state"], self.normalize_mode)
        action, am = map_to_unify(action, self.dst, unify_dim=80)
        state, sm = map_to_unify(state, self.dst, unify_dim=80)
        with h5py.File(self.store.source_path(source), "r") as h:
            video = [assemble_multiview_layout(
                {c: _decode_rgb(h[f"cameras/{c}/rgb"][t]) for c in CAMERAS},
                CAMERAS, self.height, self.width) for t in range(start,start+33,4)]
            touch = self.store.window(source,start,h5=h)
        cached = {}
        if self._text_cache is not None:
            cached["text_embed"], cached["text_len"] = self._text_cache.get(ep["prompt"])
        return {**touch, **cached, "video": video, "vace_video": None, "first_frame_image": [video[0]],
            "video_mask": torch.ones(9,dtype=torch.bool), "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(np.broadcast_to(am,action.shape).copy()),
            "proprio": torch.from_numpy(state), "proprio_mask": torch.from_numpy(np.broadcast_to(sm,state.shape).copy()),
            "prompt": ep["prompt"]}


class Bench2DexTouchWAMMixture(Bench2DexTactileMixture):
    training_modality = "video_action_tactile"
    tactile_observation_shape = (224,224)

    def encode_cache_prompts(self):
        return self.datasets[0].store.encode_cache_prompts()

    def encode_cache_text_signature(self):
        return self.datasets[0].store.encode_cache_text_signature()

    @classmethod
    def from_config(cls, config, split="train"):
        store = NativeTactileStore(config["manifest_path"], source_root=config.get("source_root"))
        names = sorted({e["task_name"] for e in store.episodes.values()})
        if config.get("task_name") is not None:
            names = [config["task_name"]]
        datasets = [Bench2DexTouchWAMDataset(store,split=split,task_name=n,
            height=config.get("height",384),width=config.get("width",320),
            normalize_mode=config.get("normalize_mode","min-max"),
            text_cache_dir=config.get("text_cache_dir")) for n in names]
        result = cls(datasets,names,seed=config.get("seed",42),split=split)
        result.training_data_contract = {"dataset_type": "bench2dex_touchwam_native", "split": split,
            "manifest_sha256": store.digest, "task_contracts": [d.training_data_contract for d in datasets],
            "source_root": str(store.source_root),
            "sampling_algorithm": "equal_task_full_permutations_v1", "seed": config.get("seed",42)}
        return result


from touchwam.data.registry import register_dataset
register_dataset("bench2dex_touchwam_native")(Bench2DexTouchWAMMixture)
