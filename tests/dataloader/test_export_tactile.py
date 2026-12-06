"""scripts/data/export_tactile.py on synthetic LeRobot v3 buckets: encoder array formats, episode index, scaling."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
FPS = 30


def _exporter():
    spec = importlib.util.spec_from_file_location("export_tactile", ROOT / "scripts/data/export_tactile.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_tactile"] = mod  # worker processes unpickle its functions by module name
    spec.loader.exec_module(mod)
    return mod


def _bucket(path: Path, lengths, features: dict, rows):
    """A v3 bucket with one data file; ``rows(episode, length)`` -> {column: list of per-frame values}."""
    (path / "meta/episodes/chunk-000").mkdir(parents=True)
    (path / "data/chunk-000").mkdir(parents=True)
    (path / "meta/info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": FPS, "features": features}))
    pq.write_table(pa.Table.from_pylist([{"episode_index": i, "length": n} for i, n in enumerate(lengths)]),
                   path / "meta/episodes/chunk-000/file-000.parquet")
    table = []
    for e, n in enumerate(lengths):
        cols = rows(e, n)
        for f in range(n):
            table.append({"episode_index": e, "frame_index": f, **{k: v[f] for k, v in cols.items()}})
    pq.write_table(pa.Table.from_pylist(table[::-1]), path / "data/chunk-000/file-000.parquet")  # rows out of order


def _run(mod, family, raw, out):
    import sys
    argv = sys.argv
    sys.argv = ["export_tactile.py", family, str(raw), str(out), "--workers", "1"]
    try:
        mod.main()
    finally:
        sys.argv = argv
    return json.loads((out / "manifest.json").read_text()), json.loads((out / "INDEX.json").read_text())


def test_pressure_arrays_keep_raw_readings_and_episode_index(tmp_path):
    mod = _exporter()
    raw = tmp_path / "raw"
    feats = {"observation.native.touch": {"dtype": "int64", "shape": [60]},
             "observation.native.touch.valid": {"dtype": "bool", "shape": [1]}}
    _bucket(raw / "jobs/a/main", [5, 3], feats, lambda e, n: {
        "observation.native.touch": [[e * 100 + f] * 60 for f in range(n)],
        "observation.native.touch.valid": [[f != 1] for f in range(n)]})
    manifest, index = _run(mod, "hato", raw, tmp_path / "out")
    assert manifest["schema"] == "tactile_pressure_arrays_v1" and manifest["sensor"] == "PsyonicAbilityTouch"
    assert manifest["scale"] == 2655.0 and len(manifest["pads"]) == 10 and index["encoder_contract"]["commit"]
    shard = manifest["shards"][0]
    assert shard["episodes"] == [0, 1] and shard["frames"] == 8
    values = np.load(tmp_path / "out" / shard["values"])
    valid = np.load(tmp_path / "out" / shard["valid"])
    assert values[:, 0].tolist() == [0, 1, 2, 3, 4, 100, 101, 102]  # raw readings in frame order
    assert valid[:, 0].tolist() == [1, 0, 1, 1, 1, 1, 0, 1]
    assert np.load(tmp_path / "out" / shard["ends"]).tolist() == [5, 8]


def test_point_arrays_are_scaled_force_vectors(tmp_path):
    mod = _exporter()
    raw = tmp_path / "raw"
    feats = {f"observation.native.{s}_tactile_data_fingertips{x}": {"dtype": "float32" if not x else "bool",
                                                                    "shape": [15] if not x else [1]}
             for s in ("left", "right") for x in ("", ".valid")}
    force = [0.0, 0.0, -4.0] + [0.0] * 12  # thumb pushed 4 N along -z
    _bucket(raw / "jobs/w/main", [2], feats, lambda e, n: {
        **{f"observation.native.{s}_tactile_data_fingertips": [force] * n for s in ("left", "right")},
        **{f"observation.native.{s}_tactile_data_fingertips.valid": [[True]] * n for s in ("left", "right")}})
    manifest, _ = _run(mod, "wuji", raw, tmp_path / "out")
    values = np.load(tmp_path / "out" / manifest["shards"][0]["values"]).astype(np.float32)
    assert values.shape == (2, 10, 6) and manifest["regions"][0] == "right.thumb.tip"
    assert values[0, 0, 0] == pytest.approx(0.5, abs=1e-3)  # |F| / (|F| + 4 N)
    assert values[0, 1].tolist() == [0.0] * 6


def test_three_axis_pads_remove_the_resting_value(tmp_path):
    mod = _exporter()
    raw = tmp_path / "raw"
    col = "observation.native.touch_sensor_values.sensor_values"
    feats = {col: {"dtype": "float32", "shape": [720]}, f"{col}.valid": {"dtype": "bool", "shape": [1]}}

    def rows(e, n):
        base = np.full((n, 15, 16, 3), 50.0)
        base[25:, 0, 0, 2] += 204.78280639648438  # a press on the thumb tip's first taxel after the rest
        return {col: base.reshape(n, -1).tolist(), f"{col}.valid": [[True]] * n}
    _bucket(raw / "jobs/x/main", [30], feats, rows)
    manifest, _ = _run(mod, "xela", raw, tmp_path / "out")
    values = np.load(tmp_path / "out" / manifest["shards"][0]["values"]).astype(np.float32)
    assert manifest["channels"] == 3 and values.shape == (30, 240, 3)
    assert values[0].max() == 0 and values[29, 0, 0] == pytest.approx(0.5, abs=1e-3)


def test_incomplete_episodes_are_rejected(tmp_path):
    mod = _exporter()
    raw = tmp_path / "raw"
    feats = {"observation.native.touch": {"dtype": "int64", "shape": [60]},
             "observation.native.touch.valid": {"dtype": "bool", "shape": [1]}}
    _bucket(raw / "b", [4], feats, lambda e, n: {"observation.native.touch": [[0] * 60] * n,
                                                 "observation.native.touch.valid": [[True]] * n})
    info = json.loads((raw / "b/meta/info.json").read_text())
    pq.write_table(pa.Table.from_pylist([{"episode_index": 0, "length": 5}]), raw / "b/meta/episodes/chunk-000/file-000.parquet")
    (raw / "b/meta/info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="frames 0..length-1"):
        list(mod.conv_hato(raw / "b"))


def test_listed_episodes_without_data_stay_in_the_index_unmeasured(tmp_path):
    mod = _exporter()
    raw = tmp_path / "raw"
    feats = {"observation.native.touch": {"dtype": "int64", "shape": [60]},
             "observation.native.touch.valid": {"dtype": "bool", "shape": [1]}}
    _bucket(raw / "b", [3], feats, lambda e, n: {"observation.native.touch": [[7] * 60] * n,
                                                 "observation.native.touch.valid": [[True]] * n})
    pq.write_table(pa.Table.from_pylist([{"episode_index": 0, "length": 3}, {"episode_index": 1, "length": 2}]),
                   raw / "b/meta/episodes/chunk-000/file-000.parquet")
    manifest, _ = _run(mod, "hato", raw, tmp_path / "out")
    shard = manifest["shards"][0]
    assert shard["episodes"] == [0, 1] and shard["episodes_without_data"] == [1] and shard["frames"] == 5
    assert np.load(tmp_path / "out" / shard["valid"])[:, 0].tolist() == [1, 1, 1, 0, 0]
