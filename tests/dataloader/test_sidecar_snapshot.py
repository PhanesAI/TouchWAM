"""scripts/data/build_sidecar_snapshot.py: a reader-free snapshot of sidecar spans, labels and texts."""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
FPS = 30.0
CAM = "observation.images.head"


def _module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sidecar(tmp_path, lengths, statuses):
    from touchwam.data.snapshot.sidecar import SCHEMA, sha256_file

    raw = tmp_path / "raw/task"
    (raw / "meta").mkdir(parents=True)
    (raw / "meta/info.json").write_text(json.dumps({"fps": FPS, "features": {CAM: {"dtype": "video"}}}))
    side = tmp_path / "side"
    side.mkdir()
    texts = ["do the task", "first", "second"]
    eps = pd.DataFrame([dict(bucket="task", episode_index=i, length=n, fps=FPS, status=s, record_id=f"r{i}",
                             qc_status="PASS", head_status="CHECKED", tail_status="NOT_EVALUATED",
                             motion_start_frame=10, motion_end_frame=-1, n_subtasks=2, task_text=0,
                             record_start_frame=-1, record_end_frame=-1)
                        for i, (n, s) in enumerate(zip(lengths, statuses))])
    lab = pd.DataFrame([dict(bucket="task", episode_index=i, seg=k, start_frame=a, end_frame=b, text_id=k + 1)
                        for i, n in enumerate(lengths) for k, (a, b) in enumerate([(0, n // 2), (n // 2, n)])])
    tables = {"episodes.parquet": eps, "labels.parquet": lab,
              "intervals.parquet": pd.DataFrame(columns=["bucket", "episode_index", "kind", "start_frame", "end_frame",
                                                         "start_s", "end_s"]),
              "texts.parquet": pd.DataFrame({"text_id": list(range(3)), "text": texts})}
    for n, df in tables.items():
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), side / n)
    (side / "SIDECAR.json").write_text(json.dumps({
        "schema": SCHEMA, "dataset": "toy", "annotation_version": "t",
        "raw": {"root": str(tmp_path / "raw"), "buckets": {"task": {"fps": FPS}}},
        "tables": {n: sha256_file(side / n) for n in tables}}))
    return side, tmp_path / "raw"


def test_sidecar_snapshot_spans_labels_and_text_table(tmp_path):
    from touchwam.data.snapshot.store import Snapshot

    side, raw = _sidecar(tmp_path, [100, 60, 12], ["ok", "no_numeric_qc", "ok"])
    mod = _module("build_sidecar_snapshot", "scripts/data/build_sidecar_snapshot.py")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"window": {"num_frames": 33, "video_stride": 4, "window_stride": 1, "min_window_len": 5},
                                "span_policy": {"allowed_status": ["ok"]},
                                "sources": {"toy": {"sidecar": str(side), "raw_root": str(raw)}}}))
    argv, sys.argv = sys.argv, ["x", "--spec", str(spec), "--out", str(tmp_path / "snap")]
    try:
        mod.main()
    finally:
        sys.argv = argv
    snap = Snapshot(tmp_path / "snap")
    meta = snap.meta["sources"]["toy"]
    assert meta["reader"] is None and meta["reader_config"]["min_window_len"] == 5
    eps = pd.read_parquet(tmp_path / "snap/sources/toy/episodes.parquet")
    # episode 0: head trimmed to frame 10; 1: not allowed; 2: shorter than a window
    assert eps[["episode_index", "_valid_start", "_valid_end"]].values.tolist() == [[0, 10, 100]]
    assert meta["windows"] == 90 - 5 + 1
    assert snap.text_list == ["do the task", "first", "second"]
    report = json.loads((tmp_path / "snap/sources/toy/REPORT.json").read_text())
    assert set(report["episodes_by_reason"]) == {"ok", "no_numeric_qc", "shorter_than_window"}
    cache = _module("build_text_cache", "scripts/precompute/build_text_cache.py")
    texts = cache.SnapshotTexts(tmp_path / "snap")
    assert texts.encode_cache_prompts() == snap.text_list
    assert texts.encode_cache_text_signature() == snap.text_signature()
