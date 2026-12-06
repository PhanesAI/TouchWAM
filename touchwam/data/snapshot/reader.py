"""Snapshot support for native ``LeRobotV3Reader`` subclasses.

Mix :class:`SnapshotReaderMixin` in *before* ``LeRobotV3Reader``.  Everything
that defines a training sample (window starts, tail padding/masks, decode,
multiview layout, color jitter, normalization, unify scatter) stays the native
reader code; the mixin only changes where the episode rows, legal spans and
language come from:

``snapshot_mode: build`` (used only by ``scripts/data/build_snapshot.py``)
    rows come from raw ``meta/episodes`` as usual; ``_filter_episodes`` applies
    the sidecar + span policy (one row per legal span, ``_valid_start/_valid_end``).
``snapshot_mode: load`` (training)
    rows, spans, labels and stats come from the frozen snapshot; raw
    ``meta/episodes`` tables are not read.  Each bucket's ``meta/info.json``
    hash and the reader configuration must match the snapshot.

Language: each window's prompt is chosen by the configured prompt policy from
the episode's task and subtask labels over the window's supervised frames,
with an RNG keyed by (seed, epoch, source/bucket, index).
"""
from __future__ import annotations

import glob
import os
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from touchwam.data.snapshot.prompt_policy import build_prompt_policy, window_rng
from touchwam.data.snapshot.sidecar import load_sidecar, sha256_file
from touchwam.data.snapshot.spans import episode_spans, plain, resolve_span_policy
from touchwam.data.snapshot.store import load_snapshot, shared_text_cache, stream_id
from touchwam.data.utils.lerobotv3 import DataContractError

SNAPSHOT_KEYS = ("snapshot_mode", "snapshot_dir", "snapshot_source", "sidecar_dir", "span_policy",
                 "prompt_policy", "bucket_root", "video_root")


def _normalize_reader_config(cfg: dict) -> dict:
    """Normalize equivalent snapshot reader-config representations before strict equality check.

    Published snapshots may store ``hand_slots[*].spec`` as a relative path (e.g.
    ``../specs/hand_slots/<spec_id>``) while the reader emits the canonical ``spec_id``.
    ``sha256``, ``features``, and ``buckets`` are always compared verbatim.
    """
    out = dict(cfg)
    slots = out.get("hand_slots")
    if isinstance(slots, list):
        norm_slots = []
        for entry in slots:
            if isinstance(entry, dict) and "spec" in entry:
                item = dict(entry)
                item["spec"] = Path(str(item["spec"])).name
                norm_slots.append(item)
            else:
                norm_slots.append(entry)
        out["hand_slots"] = norm_slots
    return out


class SnapshotReaderMixin:
    # Snapshot statistics follow each reader's native stats script (touchwam/data/snapshot/stats.py).
    # Readers that compute their own snapshot stats (RW-RL) set SNAPSHOT_GENERIC_STATS = False.
    SNAPSHOT_GENERIC_STATS = True
    SNAPSHOT_STATS_FLOOR_STD = True  # native _finalize: std < 1e-8 -> 1 (OXE/DROID keeps the raw std)
    SNAPSHOT_EXTRA_KEYS: tuple = ()

    def __init__(self, dataset_dir, *, snapshot_mode: str = "load", snapshot_dir: Optional[str] = None,
                 snapshot_source: Optional[str] = None, sidecar_dir: Optional[str] = None, span_policy=None,
                 prompt_policy=None, bucket_root: Optional[str] = None, video_root: Optional[str] = None,
                 seed: int = 42, text_cache_dir: Optional[str] = None, **kwargs):
        if snapshot_mode not in ("load", "build"):
            raise ValueError(f"snapshot_mode must be load or build, got {snapshot_mode!r}")
        if not snapshot_source:
            raise ValueError(f"{type(self).__name__}: snapshot_source is required")
        self._snap_mode = snapshot_mode
        self._snap_source = str(snapshot_source)
        root = Path(bucket_root) if bucket_root else Path(dataset_dir).parent
        self._snap_bucket = os.path.relpath(os.path.abspath(dataset_dir), os.path.abspath(root))
        self._snap_seed = int(seed)
        self._snap_epoch = 0
        self._snap_stream = stream_id(self._snap_source, self._snap_bucket)
        self._snap_video_root = Path(video_root) if video_root else None
        if self._snap_video_root is not None and not (self._snap_video_root / "COMPLETE.json").is_file():
            # A partial tree would turn missing head videos into silent retries on other
            # windows and missing wrist videos into black slots.
            raise DataContractError(f"video_root {video_root} has no COMPLETE.json; only finalized trees can be read")
        self._prompt_policy = build_prompt_policy(plain(prompt_policy))
        self._labels = None
        self._snapshot = None
        self._sidecar = None
        self.snapshot_build_report = None
        if snapshot_mode == "load":
            if not snapshot_dir:
                raise ValueError(f"{type(self).__name__}: snapshot_dir is required in load mode")
            self._snapshot = load_snapshot(str(snapshot_dir))
            self._snap_src = self._snapshot.source(self._snap_source)
            self._span_policy = self._snap_src.meta["span_policy"]
            if getattr(self._prompt_policy, "needs_concat_texts", False):
                concat = self._snap_src.meta.get("prompt_concat")
                need = self._prompt_policy.min_overlap_frames
                if not concat or need > int(concat["max_min_overlap_frames"]):
                    raise DataContractError(
                        f"{self._snap_source}: prompt_policy crossing_mode concat with min_overlap_frames={need} "
                        f"needs concatenated texts the snapshot {self._snapshot.snapshot_id} does not hold "
                        f"(prompt_concat: {concat}); derive one with scripts/data/derive_snapshot.py --concat-crossing")
            if span_policy is not None and resolve_span_policy(plain(span_policy)) != self._span_policy:
                raise DataContractError(
                    f"{self._snap_source}: configured span_policy differs from snapshot {self._snapshot.snapshot_id}; "
                    "spans are frozen in the snapshot, build a new snapshot to change them")
        else:
            if text_cache_dir:
                raise ValueError("build-mode readers do not serve samples; text_cache_dir must be unset")
            if not sidecar_dir:
                raise ValueError(f"{type(self).__name__}: sidecar_dir is required in build mode")
            self._sidecar = load_sidecar(str(sidecar_dir))
            self._span_policy = resolve_span_policy(plain(span_policy))
        self._snap_text_cache_dir = text_cache_dir
        # The configured mode identifies the training transform. Build mode reads raw payloads
        # (statistics are computed from them), so the native readers run with normalization off.
        self._snap_cfg_normalize = kwargs.get("normalize_mode", getattr(self, "DEFAULT_NORMALIZE_MODE", None))
        if snapshot_mode == "build":
            kwargs["normalize_mode"] = None
        super().__init__(dataset_dir, text_cache_dir=None, **kwargs)
        if snapshot_mode == "load":
            stored = (self._snap_src.meta.get("bucket_reader_config") or {}).get(self._snap_bucket,
                                                                                 self._snap_src.meta["reader_config"])
            mine = self.snapshot_reader_config()
            norm_stored = _normalize_reader_config(stored)
            norm_mine = _normalize_reader_config(mine)
            if norm_stored != norm_mine:
                diff = sorted(k for k in set(norm_stored) | set(norm_mine) if norm_stored.get(k) != norm_mine.get(k))
                raise DataContractError(f"{self._snap_source}/{self._snap_bucket}: reader config differs from "
                                        f"snapshot {self._snapshot.snapshot_id} in {diff}")

    # ----- identity -------------------------------------------------------

    def snapshot_reader_config(self) -> dict:
        """Everything that determines the frozen rows and windows (not resolution / augmentation)."""
        min_len = self._num_frames if self._split == "val" else self._train_min_window_len()
        return {"reader": type(self).__name__, "split": self._split, "num_frames": self._num_frames,
                "video_stride": self._video_stride, "window_stride": self._window_stride, "min_window_len": int(min_len),
                "cameras": list(self._video_cameras()), "normalize_mode": self._snap_cfg_normalize, "unify": self._unify}

    # ----- statistics ------------------------------------------------------
    # A reader with a native stats script implements the four hooks below with that script's rules.

    def _snapshot_stats_group(self) -> str:
        """Statistics group of this bucket (one native stats file / transform per group)."""
        raise NotImplementedError

    def _snapshot_stat_columns(self) -> tuple:
        return tuple(self.NEEDED_COLS)

    def _snapshot_stat_blocks(self, df: pd.DataFrame, lengths: np.ndarray) -> dict:
        """Named (rows, dim) blocks of the concatenated legal spans ``df`` (span lengths ``lengths``)."""
        raise NotImplementedError

    @classmethod
    def _snapshot_finalize_stats(cls, group: str, blocks: dict, buckets: list) -> dict:
        """Native post-processing of a finalized group (rot6d / padding pins, layout records)."""
        return blocks

    def _snapshot_materialize(self, group_stats):
        """Install the training transform from the group's stats (None = normalization off).

        The return value becomes ``_normalization_stats`` (what the native ``_load_stats`` returns).
        """
        if group_stats is None:
            self._action_norm_stats = None
            self._proprio_norm_stats = None
            return None
        raise NotImplementedError(f"{type(self).__name__} has no snapshot statistics transform")

    def _load_stats(self, info: dict):
        if not self.SNAPSHOT_GENERIC_STATS:
            return super()._load_stats(info)
        mode = self._normalize_mode
        if self._snap_mode == "build" or not mode or mode in ("none", "null"):
            return self._snapshot_materialize(None)
        stats = self._snap_src.stats
        if not stats or "groups" not in stats:
            raise DataContractError(f"snapshot source {self._snap_source} has no grouped stats.json")
        group = stats["bucket_group"].get(self._snap_bucket)
        if group != self._snapshot_stats_group():
            raise DataContractError(f"{self._snap_source}/{self._snap_bucket}: stats group {group!r} in the snapshot "
                                    f"!= reader group {self._snapshot_stats_group()!r}")
        return self._snapshot_materialize(stats["groups"][group])

    @property
    def snapshot_bucket(self) -> str:
        return self._snap_bucket

    def set_epoch(self, epoch: int) -> None:
        self._snap_epoch = int(epoch)

    # ----- episode rows ---------------------------------------------------

    def _build_episode_index(self, info: dict) -> pd.DataFrame:
        if self._snap_mode == "build":
            return super()._build_episode_index(info)
        want = self._snap_src.meta["bucket_info_sha256"][self._snap_bucket]
        if sha256_file(self._dataset_dir / "meta" / "info.json") != want:
            raise DataContractError(f"{self._dataset_dir}/meta/info.json changed since snapshot "
                                    f"{self._snapshot.snapshot_id} was built")
        return self._snap_src.bucket_episodes(self._snap_bucket)

    def _load_excluded_episode_indices(self) -> set:
        # Applied (and hashed) when the snapshot was built; the stored rows already exclude them.
        return super()._load_excluded_episode_indices() if self._snap_mode == "build" else set()

    def _filter_episodes(self, eps_df: pd.DataFrame) -> pd.DataFrame:
        eps_df = super()._filter_episodes(eps_df)
        if self._snap_mode == "load":
            return eps_df
        native = None
        if "_valid_start" in eps_df.columns:
            # A native trim (e.g. AgiBot segment annotations) further restricts the sidecar spans.
            native = (eps_df["_valid_start"].to_numpy(), eps_df["_valid_end"].to_numpy())
            eps_df = eps_df.drop(columns=["_valid_start", "_valid_end"])
        for cam in self._video_cameras():
            ts, off = f"videos/{cam}/from_timestamp", self._video_offset_col(cam)
            if ts in eps_df.columns and off in eps_df.columns:
                bad = np.round(eps_df[ts].to_numpy() * self._fps).astype(np.int64) != eps_df[off].to_numpy()
                if bad.any():
                    raise DataContractError(f"{self._snap_bucket}/{cam}: {int(bad.sum())} episodes whose video "
                                            "from_timestamp disagrees with the cumulative frame offset")
        side = self._sidecar.bucket_episodes(self._snap_bucket)
        iv = {ep: g for ep, g in self._sidecar.bucket_intervals(self._snap_bucket).groupby("episode_index")}
        empty = self._sidecar.intervals.iloc[:0]
        min_len = self._num_frames if self._split == "val" else self._train_min_window_len()
        take, starts, ends = [], [], []
        report = defaultdict(lambda: {"episodes": 0, "frames": 0})
        legal = 0
        for i, (ep, length) in enumerate(zip(eps_df["episode_index"].to_numpy(), eps_df["length"].to_numpy())):
            ep, length = int(ep), int(length)
            if ep not in side.index:
                raise DataContractError(f"{self._snap_bucket}: episode {ep} missing from sidecar {self._sidecar.path}")
            row = side.loc[ep]
            if int(row["length"]) != length:
                raise DataContractError(f"{self._snap_bucket}: episode {ep} length {length} != sidecar {row['length']}")
            spans, reason = episode_spans(row, iv.get(ep, empty), self._span_policy, self._fps)
            if native is not None:
                ns, ne = int(native[0][i]), int(native[1][i])
                spans = [(max(s, ns), min(e, ne)) for s, e in spans]
            spans = [(s, e) for s, e in spans if e - s >= min_len]
            if not spans and reason == "ok":
                reason = "shorter_than_window"
            report[reason]["episodes"] += 1
            report[reason]["frames"] += length
            for s, e in spans:
                take.append(i)
                starts.append(s)
                ends.append(e)
                legal += e - s
        out = eps_df.iloc[take].reset_index(drop=True).copy()
        out["_valid_start"] = np.asarray(starts, dtype=np.int64)
        out["_valid_end"] = np.asarray(ends, dtype=np.int64)
        excluded = self._dataset_dir / "meta" / "excluded_episodes.json"
        self.snapshot_build_report = {"by_reason": dict(report), "spans": len(out), "legal_frames": int(legal),
                                      "fps": self._fps,
                                      "excluded_episodes_sha256": sha256_file(excluded) if excluded.exists() else None}
        return out

    # ----- language -------------------------------------------------------

    def _load_prompts(self) -> None:
        self._task_idx_to_text = {}
        if self._snap_mode == "load":
            self._labels = self._snap_src.bucket_labels(self._snap_bucket)

    def _resolve_window_prompt(self, row, win, *, offset: int, length: int, idx: int) -> str:
        if self._snap_mode != "load":
            raise RuntimeError("build-mode snapshot readers do not serve samples")
        labels = self._labels.get(int(row["episode_index"]))
        rng = window_rng(self._snap_seed, self._snap_epoch, self._snap_stream, idx)
        choice = self._prompt_policy.choose(labels, int(offset), int(offset) + int(length), rng)
        return self._snapshot.text(choice.text_id)

    def encode_cache_prompts(self) -> list:
        if self._snapshot is None:
            raise RuntimeError("text-cache prompts come from a loaded snapshot")
        return self._snapshot.text_list

    def encode_cache_text_signature(self) -> dict:
        if self._snapshot is None:
            raise RuntimeError("text-cache signature comes from a loaded snapshot")
        return self._snapshot.text_signature()

    def _post_init(self, info: dict) -> None:
        super()._post_init(info)
        if self._snap_text_cache_dir:
            self._text_cache = shared_text_cache(str(self._snap_text_cache_dir), str(self._snapshot.path))

    # ----- media ----------------------------------------------------------

    def _video_file_path(self, camera: str, chunk_index: int, file_index: int) -> Path:
        if self._snap_video_root is None:
            return super()._video_file_path(camera, chunk_index, file_index)
        return self._snap_video_root / self._snap_bucket / self._video_path_template.format(
            video_key=camera, chunk_index=chunk_index, file_index=file_index)

    # ----- construction ---------------------------------------------------

    @classmethod
    def from_config(cls, config, split: str = "train"):
        from touchwam.data.utils import get_cfg as _get
        from touchwam.data.utils.lerobotv3 import build_multibucket

        missing = object()
        dataset_dir = _get(config, "dataset_dir")
        if dataset_dir is None:
            raise ValueError(f"{cls.__name__}: missing dataset_dir")
        if _get(config, "total_hours") is not None or _get(config, "max_hours") is not None:
            raise ValueError(f"{cls.__name__}: hour budgets are applied when the snapshot is built (selection)")
        root = Path(dataset_dir)
        common = {"split": split, "seed": int(_get(config, "seed", 42))}
        for key in tuple(cls.CONFIG_KEYS) + SNAPSHOT_KEYS + tuple(cls.SNAPSHOT_EXTRA_KEYS):
            value = _get(config, key, missing)
            if value is missing or (value is None and key != "normalize_mode"):
                continue
            common[key] = plain(value)
        common.setdefault("bucket_root", str(root))
        bucket_root = Path(common["bucket_root"])
        if common.get("snapshot_mode", "load") == "load":
            snap = load_snapshot(str(common.get("snapshot_dir")))
            names = snap.source(str(common.get("snapshot_source"))).buckets
            sub_dirs = [bucket_root / b for b in names]
        else:
            found = [Path(p).parent.parent for depth in range(4)
                     for p in glob.glob(str(root.joinpath(*(["*"] * depth), "meta", "info.json")))]
            sub_dirs = sorted(d for d in found if not cls._snapshot_skip_bucket(d))
            includes = _get(config, "include_buckets")
            if includes is not None:
                wanted = {str(x) for x in includes}
                rel = {d: os.path.relpath(d, bucket_root) for d in sub_dirs}
                sub_dirs = [d for d in sub_dirs if rel[d] in wanted or d.name in wanted]
                if len(sub_dirs) != len(wanted):
                    raise ValueError("include_buckets names absent buckets")
        return build_multibucket(cls, sub_dirs, common, base_seed=common["seed"], total_hours=None,
                                 wrapper_cls=cls._multibucket_wrapper(), source_name=cls.__name__, strict=True)

    @classmethod
    def _snapshot_skip_bucket(cls, path: Path) -> bool:
        """Buckets a reader never reads (e.g. a repository denylist); skipped before construction."""
        return False


class SnapshotMultiMixin:
    """For the ``MultiLeRobotV3Reader`` wrapper of snapshot buckets."""

    def _snapshot_normalizer_path(self):
        b = self._buckets[0]
        if b._snap_mode != "load":
            return None
        from touchwam.data.utils.stats_io import resolve_normalization_stats_path

        path = resolve_normalization_stats_path(b._snapshot.path / "sources" / b._snap_source)
        return str(path) if path is not None else None

    def compute_snapshot_stats(self):
        """Grouped normalization stats; None for video-only sources (no action / proprio payload)."""
        if getattr(self, "training_modality", "video_action") == "video_only":
            return None
        from touchwam.data.snapshot.stats import compute_group_stats

        return compute_group_stats(self._buckets)

    @staticmethod
    def snapshot_normalizer_artifact(stats: dict):
        return None  # checkpoints export the readers' own transforms (normalization_sources_for_config)

    def set_epoch(self, epoch: int) -> None:
        for b in self._buckets:
            b.set_epoch(epoch)

    def encode_cache_prompts(self) -> list:
        return self._buckets[0].encode_cache_prompts()

    def encode_cache_text_signature(self) -> dict:
        return self._buckets[0].encode_cache_text_signature()

    @property
    def training_data_contract(self) -> dict:
        b = self._buckets[0]
        out = {"dataset_type": "touchwam_snapshot_source", "reader": type(b).__name__,
               "source": b._snap_source, "mode": b._snap_mode, "buckets": len(self._buckets), "windows": len(self),
               "reader_config": b.snapshot_reader_config(), "span_policy": b._span_policy,
               "prompt_policy": b._prompt_policy.describe(),
               "video_root": str(b._snap_video_root) if b._snap_video_root else None}
        if b._snapshot is not None:
            out["snapshot_id"] = b._snapshot.snapshot_id
            out["snapshot_dir"] = str(b._snapshot.path)
        return out
