"""Tests for pickle-free JSON normalization statistics I/O."""

from __future__ import annotations

import json

import numpy as np

from touchwam.data.utils.stats_io import (
    from_jsonable_stats,
    load_stats_dict,
    resolve_normalization_stats_path,
    save_stats_dict,
    to_jsonable_stats,
)
from touchwam.serving.contract import load_normalization_stats


def test_json_round_trip_preserves_arrays_and_metadata(tmp_path):
    payload = {
        "eef": {
            "q01": np.linspace(-1.0, 0.0, 32 * 50, dtype=np.float32).reshape(32, 50),
            "q99": np.linspace(0.0, 1.0, 32 * 50, dtype=np.float32).reshape(32, 50),
            "min": np.full((32, 50), -2.0, dtype=np.float32),
            "max": np.full((32, 50), 2.0, dtype=np.float32),
            "mean": np.zeros((32, 50), dtype=np.float32),
            "std": np.ones((32, 50), dtype=np.float32),
        },
        "eef_state": {
            "q01": np.full((50,), -0.5, dtype=np.float32),
            "q99": np.full((50,), 0.5, dtype=np.float32),
        },
        "dexjoco_phase2": {
            "schema": "dexjoco_phase2_stats_v1",
            "tasks": ["bimanual_assembly", "water_plant"],
            "steps": 32,
            "raw_dim": 50,
            "clip": [2.0] * 9 + [1.0] * 41,
        },
    }
    dst = tmp_path / "normalization_stats.json"
    save_stats_dict(dst, payload)

    # Pure UTF-8 JSON with no pickle
    raw_json = json.loads(dst.read_text(encoding="utf-8"))
    assert isinstance(raw_json["eef"]["q01"], list)
    assert raw_json["dexjoco_phase2"]["tasks"] == ["bimanual_assembly", "water_plant"]

    loaded = load_normalization_stats(dst)
    assert isinstance(loaded["eef"]["q01"], np.ndarray)
    assert loaded["eef"]["q01"].shape == (32, 50)
    assert loaded["eef"]["q01"].dtype == np.float32
    np.testing.assert_allclose(loaded["eef"]["q01"], payload["eef"]["q01"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(loaded["eef_state"]["q99"], payload["eef_state"]["q99"], rtol=1e-6, atol=1e-7)
    assert loaded["dexjoco_phase2"]["tasks"] == ["bimanual_assembly", "water_plant"]
    assert isinstance(loaded["dexjoco_phase2"]["clip"], list)


def test_resolve_prefers_json_over_legacy_npy(tmp_path):
    npy_path = tmp_path / "normalization_stats.npy"
    np.save(npy_path, {"eef": {"q01": np.zeros(4, dtype=np.float32)}}, allow_pickle=True)
    assert resolve_normalization_stats_path(tmp_path) == npy_path

    json_path = tmp_path / "normalization_stats.json"
    save_stats_dict(json_path, {"eef": {"q01": np.ones(4, dtype=np.float32)}})
    assert resolve_normalization_stats_path(tmp_path) == json_path
    loaded = load_stats_dict(resolve_normalization_stats_path(tmp_path))
    np.testing.assert_array_equal(loaded["eef"]["q01"], np.ones(4, dtype=np.float32))


def test_sibling_json_fallback_when_npy_path_requested(tmp_path):
    json_path = tmp_path / "normalization_stats.json"
    save_stats_dict(json_path, {"eef": {"mean": np.array([1.5, -2.5], dtype=np.float32)}})
    loaded = load_stats_dict(tmp_path / "normalization_stats.npy")
    np.testing.assert_allclose(loaded["eef"]["mean"], np.array([1.5, -2.5], dtype=np.float32))


def test_jsonable_scalar_conversion():
    out = to_jsonable_stats({"i": np.int64(7), "f": np.float32(1.25), "b": np.bool_(True)})
    assert out == {"i": 7, "f": 1.25, "b": True}
    assert from_jsonable_stats({"q01": [1.0, 2.0]})["q01"].dtype == np.float32
