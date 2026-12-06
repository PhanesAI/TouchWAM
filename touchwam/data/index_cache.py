"""Build the training dataset once and share it between the ranks (``training.dataset_index_cache_dir``).

Opening a snapshot source builds one reader per bucket, and every reader reads a few small files of
its bucket (``meta/info.json`` for the identity check, tactile manifests, ...). 96 ranks x 10 000
buckets are millions of small reads on the shared file system: multi-node pretraining runs
spent 7 to 20 minutes there with 0.3 CPU cores busy per node. With a cache directory, rank 0 builds
the dataset and pickles it under a key of everything that defines it; the other ranks wait for the
file and load it, and so does every later launch with the same key (the training phase after the
smoke phase, a restart, the next smoke).

Key: the resolved dataloader config, the split, the sha256 of ``SNAPSHOT.json`` when the config names
a snapshot, and the contents of the reader code (``touchwam/data``, ``touchwam/tactile``). The
datasets' own identity checks (``meta/info.json`` against the snapshot, publication manifests) run
when the file is built, not when it is loaded: a raw dataset changed afterwards needs a new key
(delete the file). The files are pickles: point the option at a directory only you write to.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import socket
import time
from pathlib import Path

logger = logging.getLogger(__name__)

FORMAT = "touchwam_dataset_index_cache_v1"
_PACKAGES = ("touchwam/data", "touchwam/tactile")


def _code_digest() -> str:
    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for package in _PACKAGES:
        for path in sorted((root / package).rglob("*.py")):
            h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def cache_identity(config, split: str) -> dict:
    """Everything the built dataset depends on, as a JSON-serialisable dict."""
    from omegaconf import OmegaConf

    resolved = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else dict(config)
    identity = {"format": FORMAT, "split": split, "config": resolved, "code": _code_digest()}
    snapshot = resolved.get("snapshot_dir") if isinstance(resolved, dict) else None
    if snapshot and (Path(snapshot) / "SNAPSHOT.json").is_file():
        identity["snapshot_sha256"] = hashlib.sha256((Path(snapshot) / "SNAPSHOT.json").read_bytes()).hexdigest()
    return identity


def cache_key(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _load(path: Path):
    start = time.time()
    with open(path, "rb") as f:
        dataset = pickle.load(f)
    logger.info("dataset index cache: loaded %s (%.1f GiB) in %.1f s", path, path.stat().st_size / 2**30,
                time.time() - start)
    return dataset


def build_dataset_shared(config, split: str, cache_dir, *, build=None, rank=None, wait_s: float = 7200.0,
                         poll_s: float = 2.0):
    """``build(config, split)`` on rank 0 (once per key), the pickled result everywhere else."""
    if build is None:
        from touchwam.data.registry import build_dataset as build
    if rank is None:
        rank = int(os.environ.get("RANK", 0))
    identity = cache_identity(config, split)
    key = cache_key(identity)
    directory = Path(cache_dir)
    path = directory / f"{key}.pkl"
    if rank != 0:
        deadline, announced = time.time() + wait_s, 0.0
        while not path.is_file():
            if time.time() > deadline:
                raise TimeoutError(f"dataset index cache {path} was not written by rank 0 within {wait_s:.0f} s")
            if time.time() - announced > 300 and rank % 8 == 0:
                logger.info("dataset index cache: rank %d waits for rank 0 to write %s", rank, path)
                announced = time.time()
            time.sleep(poll_s)
        return _load(path)
    if path.is_file():
        try:
            return _load(path)
        except Exception as error:  # a file of an interrupted or incompatible writer: build again
            logger.warning("dataset index cache: %s is unreadable (%s); rebuilding", path, error)
    directory.mkdir(parents=True, exist_ok=True)
    start = time.time()
    dataset = build(config, split)
    built = time.time() - start
    tmp = directory / f".{key}.{socket.gethostname()}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    size = tmp.stat().st_size
    (directory / f"{key}.json").write_text(json.dumps(
        {**identity, "key": key, "built_unix": time.time(), "build_seconds": round(built, 1), "bytes": size,
         "host": socket.gethostname()}, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)  # atomic: a waiting rank never sees a partial file
    logger.info("dataset index cache: built in %.1f s, wrote %s (%.1f GiB) in %.1f s", built, path, size / 2**30,
                time.time() - start - built)
    return dataset
