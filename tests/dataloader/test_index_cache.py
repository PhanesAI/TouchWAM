"""training.dataset_index_cache_dir: one dataset build per key, shared by the ranks (index_cache.py)."""
import os
import pickle
import threading
import time

import pytest
from omegaconf import OmegaConf

from touchwam.data import index_cache
from touchwam.data.eef_base_delta import _export_root_types, _export_roots, robot_type_of
from touchwam.data.index_cache import build_dataset_shared, cache_identity, cache_key


class Tiny:
    def __init__(self, config, split):
        self.rows, self.split, self.lock = list(range(int(config["rows"]))), split, threading.Lock()

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "lock"}


def test_rank_zero_builds_once_and_the_other_ranks_load_the_file(tmp_path):
    config, calls = OmegaConf.create({"type": "tiny", "rows": 5, "nested": {"a": "${rows}"}}), []

    def build(c, split):
        calls.append(split)
        return Tiny(c, split)
    first = build_dataset_shared(config, "train", tmp_path, build=build, rank=0)
    assert calls == ["train"] and first.rows == [0, 1, 2, 3, 4]
    key = cache_key(cache_identity(config, "train"))
    assert (tmp_path / f"{key}.pkl").is_file() and (tmp_path / f"{key}.json").is_file()
    assert not list(tmp_path.glob(".*.tmp"))
    for rank in (0, 5):                                   # a later launch, and another rank: no build
        again = build_dataset_shared(config, "train", tmp_path, build=build, rank=rank)
        assert calls == ["train"] and again.rows == first.rows and again.split == "train"
    # Whatever defines the dataset is in the key: config values (resolved), the split.
    other = OmegaConf.create({"type": "tiny", "rows": 6, "nested": {"a": "${rows}"}})
    assert cache_key(cache_identity(other, "train")) != key != cache_key(cache_identity(config, "val"))
    assert cache_identity(config, "train")["config"]["nested"]["a"] == 5
    build_dataset_shared(other, "train", tmp_path, build=build, rank=0)
    assert calls == ["train", "train"] and len(list(tmp_path.glob("*.pkl"))) == 2


def test_other_ranks_wait_for_rank_zero_and_time_out_without_it(tmp_path):
    config = {"type": "tiny", "rows": 3}
    with pytest.raises(TimeoutError, match="not written by rank 0"):
        build_dataset_shared(config, "train", tmp_path, build=Tiny, rank=3, wait_s=0.2, poll_s=0.05)
    result = {}

    def waiter():
        result["dataset"] = build_dataset_shared(config, "train", tmp_path, build=None, rank=7, wait_s=20, poll_s=0.05)
    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.3)
    assert thread.is_alive()                              # nothing to load yet
    build_dataset_shared(config, "train", tmp_path, build=Tiny, rank=0)
    thread.join(20)
    assert not thread.is_alive() and result["dataset"].rows == [0, 1, 2]


def test_an_unreadable_file_is_rebuilt_by_rank_zero_and_the_reader_code_is_in_the_key(tmp_path, monkeypatch):
    config = {"type": "tiny", "rows": 2}
    key = cache_key(cache_identity(config, "train"))
    (tmp_path / f"{key}.pkl").write_bytes(b"half a file")
    assert build_dataset_shared(config, "train", tmp_path, build=Tiny, rank=0).rows == [0, 1]
    assert pickle.loads((tmp_path / f"{key}.pkl").read_bytes()).rows == [0, 1]
    monkeypatch.setattr(index_cache, "_code_digest", lambda: "another reader")
    assert cache_key(cache_identity(config, "train")) != key


def test_snapshot_dir_binds_the_key_to_the_snapshot_file(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "SNAPSHOT.json").write_text("{}")
    config = {"type": "mixture", "snapshot_dir": str(snapshot)}
    first = cache_key(cache_identity(config, "train"))
    (snapshot / "SNAPSHOT.json").write_text('{"changed": true}')
    assert cache_key(cache_identity(config, "train")) != first


def test_robot_type_lookup_equals_the_longest_prefix_scan(tmp_path):
    import json
    roots = [{"root": "a/b", "robot_type": "ab"}, {"root": "a", "robot_type": "a"}, {"root": "a/b/c", "robot_type": "abc"},
             {"root": "x/y", "robot_type": "xy"}, {"root": "a/b", "robot_type": "duplicate"}]
    cases = ["a/b/c/d/e", "a/b/c", "a/b/x", "a/b", "a/q", "a", "ab", "x/y/z", "x", "q/a/b", "./a/b/c", "a//b"]

    def scan(version_root, bucket):                      # the implementation this lookup replaced
        b = os.path.normpath(bucket)
        for root, rt in _export_roots(str(version_root)):
            if root == "." or b == root or b.startswith(root + "/"):
                return rt
        return None
    for name, extra in (("plain", []), ("dot_last", [{"root": ".", "robot_type": "all"}]),
                        ("dot_first", [{"root": ".", "robot_type": "all"}, {"root": "x", "robot_type": "x"}])):
        version = tmp_path / name
        version.mkdir()
        listed = (extra + roots) if name == "dot_first" else (roots + extra)
        (version / "EXPORT.json").write_text(json.dumps({"roots": listed}))
        for bucket in cases:
            assert robot_type_of(version, bucket) == scan(version, bucket), (name, bucket)
    assert robot_type_of(tmp_path / "missing", "a/b") is None
    assert _export_root_types(str(tmp_path / "plain"))["a/b"][0] == "ab"      # the first of equal roots
