"""Frozen training-data snapshot: the exact episodes, legal spans and texts a run trains on.

``scripts/data/build_snapshot.py`` builds a snapshot from an experiment config
by running the native readers in *build* mode (raw metadata + sidecar + span
policy + selection), then writes what the readers computed.  Training readers
run in *load* mode: they read the stored episode rows instead of the raw
``meta/episodes`` tables, check every bucket's ``meta/info.json`` hash, and
refuse a snapshot whose reader configuration differs from theirs.

Layout::

    SNAPSHOT.json                   schema, id, config, per-source summary, file sha256
    texts.arrow                     sorted unique texts (Arrow IPC; row = text id)
    sources/<name>/episodes.parquet one row per legal span: bucket + native reader columns
    sources/<name>/labels.parquet   bucket, episode_index, task_text_id, seg_start/end/text (lists);
                                    optional cat_key/cat_text (lists): concatenations for crossing windows
    sources/<name>/stats.json       normalization stats (robot sources)
    sources/<name>/REPORT.json      episodes / hours per status, selection, windows

The snapshot directory is immutable once published; a run records its id.
Snapshots are kept outside the code release (``./data/datasets``):
the release stays a pure code snapshot and the run references data by id.
"""
from __future__ import annotations

import functools
import json
import threading
import zlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from touchwam.data.snapshot.prompt_policy import EpisodeLabels
from touchwam.data.snapshot.sidecar import sha256_file

SCHEMA = "touchwam_snapshot_v1"


class SnapshotSource:
    """One source's frozen tables, split per bucket."""

    def __init__(self, root: Path, name: str, meta: dict):
        self.name = name
        self.meta = meta
        d = root / "sources" / name
        eps = pd.read_parquet(d / "episodes.parquet")
        # Plain Python labels: every frame derived from this one gets a new column Index, and pandas
        # rebuilds the lookup engine of an Arrow-backed string Index (a conversion to objects) each time,
        # which was most of the 12 ms a bucket took to open.
        eps.columns = pd.Index([str(c) for c in eps.columns], dtype=object)
        self._int_columns = frozenset(
            c for c in eps.columns if c in ("episode_index", "length", "_data_row_offset", "_valid_start", "_valid_end")
            or c.startswith(("data/", "videos/", "_video_frame_offset/")))
        self.buckets: List[str] = list(meta["buckets"])
        self._eps = {b: g.drop(columns=["bucket"]).reset_index(drop=True) for b, g in eps.groupby("bucket", sort=False)}
        lab = pq.read_table(d / "labels.parquet")
        self._labels: Dict[str, tuple] = {}
        buckets = lab.column("bucket").to_numpy(zero_copy_only=False)
        order = np.argsort(buckets, kind="stable")
        bounds = np.flatnonzero(np.r_[True, buckets[order][1:] != buckets[order][:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            part = lab.take(pa.array(order[a:b]))
            ep = part.column("episode_index").to_numpy()
            srt = np.argsort(ep, kind="stable")
            part = part.take(pa.array(srt))
            starts = part.column("seg_start").combine_chunks()
            cat = ()
            if "cat_key" in part.column_names:
                keys = part.column("cat_key").combine_chunks()
                cat = (keys.offsets.to_numpy().astype(np.int64), keys.values.to_numpy().astype(np.int64),
                       part.column("cat_text").combine_chunks().values.to_numpy().astype(np.int64))
            self._labels[str(buckets[order[a]])] = (
                part.column("episode_index").to_numpy().astype(np.int64),
                part.column("task_text_id").to_numpy().astype(np.int64),
                starts.offsets.to_numpy().astype(np.int64),
                starts.values.to_numpy().astype(np.int64),
                part.column("seg_end").combine_chunks().values.to_numpy().astype(np.int64),
                part.column("seg_text").combine_chunks().values.to_numpy().astype(np.int64),
                *cat,
            )
        stats = d / "stats.json"
        self.stats: Optional[dict] = json.loads(stats.read_text()) if stats.is_file() else None

    def bucket_episodes(self, bucket: str) -> pd.DataFrame:
        if bucket not in self._eps:
            raise KeyError(f"snapshot source {self.name!r} has no bucket {bucket!r}")
        eps = self._eps[bucket].dropna(axis=1, how="all").copy()
        # Columns of cameras this bucket does not have were NaN-filled (float) by the concat.
        return eps.astype({c: "int64" for c in eps.columns if c in self._int_columns and eps[c].dtype != "int64"})

    def bucket_labels(self, bucket: str) -> "BucketLabels":
        if bucket not in self._labels:
            raise KeyError(f"snapshot source {self.name!r} has no labels for bucket {bucket!r}")
        return BucketLabels(*self._labels[bucket])


class BucketLabels:
    """CSR view: episode_index -> EpisodeLabels."""

    def __init__(self, episodes, tasks, offsets, starts, ends, texts, cat_offsets=None, cat_keys=None, cat_texts=None):
        self.episodes, self.tasks, self.offsets = episodes, tasks, offsets
        self.starts, self.ends, self.texts = starts, ends, texts
        self.cat_offsets, self.cat_keys, self.cat_texts = cat_offsets, cat_keys, cat_texts

    def get(self, episode_index: int) -> EpisodeLabels:
        i = int(np.searchsorted(self.episodes, episode_index))
        if i >= len(self.episodes) or self.episodes[i] != episode_index:
            raise KeyError(f"episode {episode_index} has no labels in the snapshot")
        a, b = self.offsets[i], self.offsets[i + 1]
        if self.cat_offsets is None:
            return EpisodeLabels(int(self.tasks[i]), self.starts[a:b], self.ends[a:b], self.texts[a:b])
        c, d = self.cat_offsets[i], self.cat_offsets[i + 1]
        return EpisodeLabels(int(self.tasks[i]), self.starts[a:b], self.ends[a:b], self.texts[a:b],
                             self.cat_keys[c:d], self.cat_texts[c:d])


class Snapshot:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "SNAPSHOT.json").read_text())
        if self.meta.get("schema") != SCHEMA:
            raise ValueError(f"{path}: not a {SCHEMA} snapshot")
        for rel, want in self.meta["files"].items():
            if sha256_file(self.path / rel) != want:
                raise ValueError(f"{path}/{rel}: sha256 differs from SNAPSHOT.json; snapshots are immutable")
        reader = pa.ipc.open_file(pa.memory_map(str(self.path / "texts.arrow"), "r"))
        self._texts = reader.read_all().column("text").combine_chunks()
        self._sources: Dict[str, SnapshotSource] = {}
        self._lock = threading.Lock()

    def __getstate__(self):
        # A built dataset is pickled to share it between the ranks (touchwam/data/index_cache.py):
        # the lock is recreated and the text table is mapped again instead of being copied.
        state = dict(self.__dict__)
        for key in ("_lock", "_texts", "text_list"):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        reader = pa.ipc.open_file(pa.memory_map(str(self.path / "texts.arrow"), "r"))
        self._texts = reader.read_all().column("text").combine_chunks()
        self._lock = threading.Lock()

    @property
    def snapshot_id(self) -> str:
        return self.meta["snapshot_id"]

    def __len__(self) -> int:
        return len(self._texts)

    def text(self, text_id: int) -> str:
        return self._texts[int(text_id)].as_py()

    def index_of(self, text: str) -> int:
        """Row of ``text`` in the sorted text table (binary search, no per-process dict)."""
        lo, hi = 0, len(self._texts)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._texts[mid].as_py() < text:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(self._texts) or self._texts[lo].as_py() != text:
            raise KeyError(f"text not in snapshot {self.snapshot_id}: {text!r}")
        return lo

    @functools.cached_property
    def text_list(self) -> List[str]:
        return self._texts.to_pylist()

    def text_signature(self) -> dict:
        from touchwam.data.utils.encode_cache import TEXT_MAX_LENGTH

        return {"dataset": "touchwam_snapshot_texts", "texts": len(self._texts),
                "prompts_sha256": self.meta["texts_digest"], "max_length": TEXT_MAX_LENGTH}

    def source(self, name: str) -> SnapshotSource:
        if name not in self.meta["sources"]:
            raise KeyError(f"snapshot {self.snapshot_id} has no source {name!r}; has {sorted(self.meta['sources'])}")
        with self._lock:
            if name not in self._sources:
                self._sources[name] = SnapshotSource(self.path, name, self.meta["sources"][name])
            return self._sources[name]


_LOCK = threading.Lock()


def load_snapshot(path: str) -> Snapshot:
    """One verified Snapshot per path and process (bucket readers are built from 16 threads)."""
    with _LOCK:
        return _load_snapshot(str(Path(path)))


@functools.lru_cache(maxsize=4)
def _load_snapshot(path: str) -> Snapshot:
    return Snapshot(path)


def stream_id(source: str, bucket: str) -> int:
    return zlib.crc32(f"{source}/{bucket}".encode())


class SnapshotTextCache:
    """Offline text-cache rows addressed by snapshot text, shared by every bucket of a process.

    The cache must have been built for exactly this snapshot's sorted text table
    (signature check), so cache row == snapshot text id.
    """

    def __init__(self, cache_dir: str, snapshot: Snapshot):
        from touchwam.data.utils import encode_cache as ec

        meta = ec.load_verified_meta(cache_dir, "text")
        ec.check_signature(meta, snapshot.text_signature(), "text")
        self._seq_lens = np.load(Path(cache_dir) / "seq_lens.npy")
        if len(self._seq_lens) != len(snapshot):
            raise ValueError(f"{cache_dir}: {len(self._seq_lens)} rows for {len(snapshot)} snapshot texts")
        self._rows = ec._ShardedRows(cache_dir, meta, row_tokens=self._seq_lens)
        self._snapshot = snapshot
        self.meta = meta

    def get(self, prompt: str):
        row = self._snapshot.index_of(prompt)
        n = int(self._seq_lens[row])
        return self._rows.row(row, prefix=n), n


def shared_text_cache(cache_dir: str, snapshot_path: str) -> SnapshotTextCache:
    with _LOCK:
        return _shared_text_cache(str(cache_dir), str(Path(snapshot_path)))


@functools.lru_cache(maxsize=4)
def _shared_text_cache(cache_dir: str, snapshot_path: str) -> SnapshotTextCache:
    return SnapshotTextCache(cache_dir, _load_snapshot(snapshot_path))
