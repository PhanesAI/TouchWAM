"""Sidecar builder: LeRobot v2.x raw, multi-job v3 buckets, QC references and manifest_record_v1 deliveries.

Synthetic raw trees and deliveries; no media is decoded.
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from touchwam.data.snapshot.sidecar import (
    _portable_qc,
    build_sidecar,
    discover_buckets,
    raw_episodes,
    resolve_qc_reference,
    split_video_path,
)
from touchwam.data.snapshot.spans import episode_spans, resolve_span_policy

FPS = 30.0
CAM = "observation.images.head"
QC_OK = {"status": "PASS", "hard_checks": {"motion_spike": "CHECKED"}, "hard_failures": [],
         "episode_boundary_static": {"head_boundary_status": "CHECKED", "tail_boundary_status": "CHECKED",
                                     "first_motion_seconds": 0.5, "last_motion_seconds": 2.5}}


def _info(path: Path, version: str):
    (path / "meta").mkdir(parents=True, exist_ok=True)
    (path / "meta/info.json").write_text(json.dumps({"codebase_version": version, "fps": FPS, "features": {
        CAM: {"dtype": "video", "shape": [8, 8, 3]}, "action": {"dtype": "float32", "shape": [2]}}}))


def _v2_bucket(path: Path, lengths):
    _info(path, "v2.1")
    (path / "meta/episodes.jsonl").write_text("".join(json.dumps({"episode_index": i, "length": n}) + "\n"
                                                      for i, n in enumerate(lengths)))


def _v3_bucket(path: Path, lengths):
    """All episodes of the bucket concatenated in one camera file."""
    _info(path, "v3.0")
    (path / "meta/episodes/chunk-000").mkdir(parents=True)
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    pq.write_table(pa.Table.from_pylist([
        {"episode_index": i, "length": n, f"videos/{CAM}/chunk_index": 0, f"videos/{CAM}/file_index": 0,
         f"videos/{CAM}/from_timestamp": s / FPS} for i, (n, s) in enumerate(zip(lengths, starts))]),
        path / "meta/episodes/chunk-000/file-000.parquet")


def test_video_paths_v2_and_v3():
    assert split_video_path("t/videos/chunk-001/observation.images.front/episode_000020.mp4") == \
        ("t", "observation.images.front", -1, 20)
    assert split_video_path("videos/cam/chunk-000/file-003.mp4") == ("", "cam", 0, 3)
    with pytest.raises(ValueError):
        split_video_path("t/videos/cam/episode_000001.mp4")


def test_v2_raw_episodes_and_bucket_discovery(tmp_path):
    _v2_bucket(tmp_path / "raw/task_a", [10, 20])
    _v3_bucket(tmp_path / "raw/jobs/x/part-0000/bucket", [5])
    (tmp_path / "raw/.snapshot/meta").mkdir(parents=True)
    assert discover_buckets(tmp_path / "raw") == ["jobs/x/part-0000/bucket", "task_a"]
    eps = raw_episodes(tmp_path / "raw/task_a")
    assert eps.attrs["layout"] == "lerobot_v2"
    assert eps[f"videos/{CAM}/file_index"].tolist() == [0, 1]
    assert eps[f"videos/{CAM}/from_frame"].tolist() == [0, 0]
    (tmp_path / "raw/dataset_index.json").write_text(json.dumps({"buckets": [{"path": "task_a"}]}))
    assert discover_buckets(tmp_path / "raw") == ["task_a"]


def test_qc_reference_and_not_applicable(tmp_path):
    (tmp_path / "quality_checks").mkdir()
    (tmp_path / "quality_checks/a.json").write_text(json.dumps(QC_OK))
    record = {"status": "PASS", "numeric": {}, "latest_episode_qc": {"path": "quality_checks/a.json"}}
    full, state = resolve_qc_reference(record, tmp_path)
    assert state is True and _portable_qc(full, FPS)["status"] == "ok"
    full, state = resolve_qc_reference({**record, "episode_selection": {"exclude_episode": True}}, tmp_path)
    assert _portable_qc(full, FPS)["status"] == "excluded_qc_fail"
    assert resolve_qc_reference({"status": "PASS", "episode_quality_check": "quality_checks/none.json"}, tmp_path)[1] is False
    assert resolve_qc_reference({"status": "PASS"}, tmp_path)[1] is None
    human = _portable_qc({"status": "PASS", "numeric": {"status": "NOT_APPLICABLE"}}, FPS)
    assert human["status"] == "ok" and human["head_status"] == "NOT_APPLICABLE"
    assert _portable_qc({"status": "PASS", "numeric": {"status": "NOT_EVALUATED"}}, FPS)["qc_codes"] == "numeric_NOT_EVALUATED"
    nested = {"status": "PASS", "numeric": {"status": "PASS", "hard_checks": {"motion_spike": "NOT_REQUESTED"}}}
    assert _portable_qc(nested, FPS)["qc_codes"] == "motion_spike_NOT_REQUESTED"
    no_top = {"original": {"status": "PASS"}, "numeric": {"status": "PASS", "hard_checks": {"motion_spike": "CHECKED"}}}
    assert _portable_qc(no_top, FPS)["status"] == "ok"
    assert _portable_qc({"original": {"status": "FAIL"}}, FPS)["status"] == "excluded_qc_fail"


def _manifest_record(root: Path, rid: str, video: str, start_s: float, end_s: float, windows, receipt=None, origin=None):
    d = root / "annotations" / rid
    d.mkdir(parents=True)
    (d / "annotation_record_v1.json").write_text(json.dumps({
        "fps": FPS, "task_instruction": {"text": f"task {rid}"}, "qc": {"status": "PASS", "source_receipt": receipt},
        "source_annotation": {"time_axis": "clip_local", "source_interval_start_s": start_s, "source_interval_end_s": end_s},
        "action_windows": [{"start_s": s, "end_s": e, "action_description": t} for s, e, t in windows]}))
    src = {"camera": {"path": video}}
    if origin:
        src["original_record_id"] = origin
    (d / "source.json").write_text(json.dumps(src))
    return {"id": rid, "relative_directory": f"annotations/{rid}",
            "sha256": {"annotation_record_v1.json": "-", "source.json": "-"}}


def test_manifest_delivery_clips_inside_concatenated_v3_files(tmp_path):
    raw = tmp_path / "raw"
    _v3_bucket(raw / "task", [90, 120, 60])  # episodes start at frames 0, 90, 210 of file-000
    video = str(raw / f"task/videos/{CAM}/chunk-000/file-000.mp4")
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "BINDING.json").write_text(json.dumps({"dataset": "toy"}))
    (ann / "qc").mkdir()
    (ann / "qc/r1.json").write_text(json.dumps(QC_OK))
    man = [
        # whole episode 0
        _manifest_record(ann, "r0", video, 0.0, 3.0, [(0.0, 1.0, "first"), (1.0, 3.0, "second")], receipt="qc/r1.json"),
        # clip of episode 1: frames 100..190 of the file = episode frames 10..100; named by original_record_id
        _manifest_record(ann, "r1", video, 100 / FPS, 190 / FPS, [(0.0, 3.0, "middle")], receipt=str(ann / "qc/r1.json"),
                         origin=f"{raw / 'task'}:episode:1"),
    ]
    (ann / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    meta = build_sidecar(ann, tmp_path / "side", raw_root=raw, log=lambda m: None)
    assert meta["delivery_format"] == "manifest_record_v1" and meta["partial_record_episodes"] == 1
    eps = pd.read_parquet(tmp_path / "side/episodes.parquet").set_index("episode_index")
    assert eps.status.tolist() == ["ok", "ok", "not_delivered"]
    assert (eps.loc[0, "record_start_frame"], eps.loc[1, "record_start_frame"], eps.loc[1, "record_end_frame"]) == (-1, 10, 100)
    labels = pd.read_parquet(tmp_path / "side/labels.parquet")
    texts = pd.read_parquet(tmp_path / "side/texts.parquet").text.tolist()
    ep1 = labels[labels.episode_index == 1].iloc[0]
    assert (ep1.start_frame, ep1.end_frame, texts[ep1.text_id]) == (10, 100, "middle")
    # QC receipt times are episode-relative: head static to 0.5 s -> frame 15, tail from 2.5 s -> 75
    assert (eps.loc[1, "motion_start_frame"], eps.loc[1, "motion_end_frame"]) == (15, 75)
    spans, _ = episode_spans(eps.loc[1].to_dict() | {"episode_index": 1}, labels.iloc[:0], resolve_span_policy({}), FPS)
    assert spans == [(15, 75)]
    row = eps.loc[1].to_dict()
    spans, _ = episode_spans(row | {"motion_start_frame": 2, "motion_end_frame": 115}, labels.iloc[:0],
                             resolve_span_policy({}), FPS)
    assert spans == [(10, 100)]  # never outside the delivered clip


def test_portable_v2_delivery_with_qc_reference(tmp_path):
    raw = tmp_path / "raw"
    _v2_bucket(raw / "task", [40, 50])
    ann = tmp_path / "ann"
    (ann / "quality_checks").mkdir(parents=True)
    (ann / "quality_checks/q.json").write_text(json.dumps(QC_OK))
    (ann / "BINDING.json").write_text(json.dumps({"dataset": "toy", "delivery_root": ".", "raw_video_root": str(raw)}))
    man = []
    for i, n in enumerate([40, 50]):
        d = ann / f"annotations/p{i}"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"task": {"text": "do", "status": "AVAILABLE"},
                                                   "events": [{"start_s": 0.0, "end_s": n / FPS, "description": "all"}]}))
        (d / "quality_check.json").write_text(json.dumps({"status": "PASS", "numeric": {},
                                                          "latest_episode_qc": {"path": "quality_checks/q.json"}}))
        # p0 states its frames; p1 has a null interval (whole per-episode file)
        vi = ({"start_seconds": 0.0, "end_seconds": n / FPS, "frame_interval": {"start_frame": 0, "end_frame": n, "fps": FPS}}
              if i == 0 else {"start_seconds": None, "end_seconds": None, "frame_interval": None})
        man.append({"id": f"p{i}", "relative_directory": f"annotations/p{i}", "video_interval": vi,
                    "video": {"path": f"task/videos/chunk-000/head/episode_{i:06d}.mp4"}})
    (ann / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    meta = build_sidecar(ann, tmp_path / "side", log=lambda m: None)
    assert meta["delivery_format"] == "portable_task_json_v1" and meta["raw"]["layouts"] == ["lerobot_v2"]
    eps = pd.read_parquet(tmp_path / "side/episodes.parquet")
    assert eps.status.tolist() == ["ok", "ok"] and eps.record_start_frame.tolist() == [-1, -1]
    # a second copy of p1 (same facts) is not a conflicting duplicate; a different task is
    import shutil
    for rid, task in (("p1copy", "do"), ("p1other", "something else")):
        shutil.copytree(ann / "annotations/p1", ann / f"annotations/{rid}")
        (ann / f"annotations/{rid}/result.json").write_text(json.dumps(
            {"task": {"text": task, "status": "AVAILABLE"}, "events": [{"start_s": 0.0, "end_s": 50 / FPS, "description": "all"}]}))
        rows = man + [dict(man[1], id=rid, relative_directory=f"annotations/{rid}")]
        (ann / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in rows))
        meta = build_sidecar(ann, tmp_path / f"side_{rid}", log=lambda m: None)
        assert (meta["redundant_copies"], meta["duplicates"]) == ((1, 0) if rid == "p1copy" else (0, 1))


def test_rebind_v2_annotations_to_renumbered_conversion(tmp_path):
    """Annotations on v2 episode files, raw = an eef-style v3 conversion with renamed buckets and renumbered episodes."""
    raw = tmp_path / "eef"
    _v3_bucket(raw / "tasks/task", [50, 40])  # converted episode 0 <- source 1, 1 <- source 0
    (raw / "tasks/task/data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"episode_index": e, "source.episode_index": 1 - e} for e in (0, 0, 1, 1)]),
                   raw / "tasks/task/data/chunk-000/file-000.parquet")
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "BINDING.json").write_text(json.dumps({"dataset": "toy", "delivery_root": "."}))
    man = []
    for i, n in ((0, 40), (1, 50)):
        d = ann / f"annotations/p{i}"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"task": {"text": f"t{i}", "status": "AVAILABLE"}, "events": []}))
        (d / "quality_check.json").write_text(json.dumps(QC_OK))
        man.append({"id": f"p{i}", "relative_directory": f"annotations/p{i}",
                    "video_interval": {"frame_interval": {"start_frame": 0, "end_frame": n, "fps": FPS}},
                    "video": {"path": f"task/videos/chunk-000/{CAM}/episode_{i:06d}.mp4"}})
    (ann / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    with pytest.raises(ValueError, match="match no raw episode"):
        build_sidecar(ann, tmp_path / "plain", raw_root=raw, log=lambda m: None)
    meta = build_sidecar(ann, tmp_path / "side", raw_root=raw, bucket_map=["tasks/="],
                         source_episode_column="source.episode_index", log=lambda m: None)
    assert meta["rebind"]["records"] == 2
    eps = pd.read_parquet(tmp_path / "side/episodes.parquet")
    assert eps.record_id.tolist() == ["p1", "p0"] and eps.status.tolist() == ["ok", "ok"]


def test_record_map_binds_native_clips_and_primary_buckets_only(tmp_path):
    """Records on native media (outside the raw root) are bound by an explicit map; aux buckets are no episodes."""
    raw = tmp_path / "raw"
    _v3_bucket(raw / "jobs/a/main", [100])
    _v3_bucket(raw / "jobs/a/independent-cam", [100])
    (raw / "dataset_index.json").write_text(json.dumps({"buckets": [
        {"path": "jobs/a/main", "role": "primary"}, {"path": "jobs/a/independent-cam", "role": "independent_camera"}]}))
    assert discover_buckets(raw) == ["jobs/a/main"]
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "BINDING.json").write_text(json.dumps({"dataset": "toy"}))
    (ann / "qc").mkdir()
    (ann / "qc/r.json").write_text(json.dumps(QC_OK))  # motion 0.5 .. 2.5 s on the camera axis
    man = [_manifest_record(ann, "r0", "/native/cam0.avi", 1.0, 3.0, [(0.0, 1.0, "first"), (1.0, 2.0, "second")],
                            receipt="qc/r.json"),
           _manifest_record(ann, "gone", "/native/cam1.avi", 0.0, 1.0, [(0.0, 1.0, "x")], receipt="qc/r.json")]
    (ann / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    rmap = tmp_path / "map.jsonl"
    # clip second t -> frame 10 + 20 t (a 20 Hz camera recorded into a 30 Hz bucket starting 10 frames in)
    rmap.write_text(json.dumps({"record_id": "r0", "bucket": "jobs/a/main", "episode_index": 0,
                                "clip_s": [0.0, 4.0], "frame": [10.0, 90.0]}) + "\n")
    with pytest.raises(ValueError, match="match no raw episode"):
        build_sidecar(ann, tmp_path / "strict", raw_root=raw, record_map=rmap, log=lambda m: None)
    meta = build_sidecar(ann, tmp_path / "side", raw_root=raw, record_map=rmap, allow_unmatched=True, log=lambda m: None)
    assert meta["record_map"]["bindings"] == 1 and meta["records_without_raw"]["no_episode"] == 1
    ep = pd.read_parquet(tmp_path / "side/episodes.parquet").iloc[0]
    assert (ep.status, ep.record_start_frame, ep.record_end_frame) == ("ok", 10, 50)
    labels = pd.read_parquet(tmp_path / "side/labels.parquet")
    assert labels[["start_frame", "end_frame"]].values.tolist() == [[10, 30], [30, 50]]
    # camera-axis QC 0.5 s / 2.5 s = clip -0.5 s / 1.5 s -> frames 10 (clamped to the clip start) and 40
    assert (ep.motion_start_frame, ep.motion_end_frame) == (10, 40)


def test_manifest_qc_prefers_the_receipt_that_checked_motion(tmp_path):
    from touchwam.data.snapshot.sidecar import manifest_qc

    video = {"status": "PASS", "hard_checks": {"motion_spike": "NOT_APPLICABLE"}}
    (tmp_path / "v.json").write_text(json.dumps(video))
    (tmp_path / "n.json").write_text(json.dumps(QC_OK))
    src = {"qc_receipts": [{"path": "v.json"}, {"path": "n.json"}]}
    qc = manifest_qc({"qc": {"status": "PASS"}}, src, tmp_path, FPS)
    assert qc["status"] == "ok" and qc["motion_start_frame"] == 15
    (tmp_path / "v.json").write_text(json.dumps(dict(video, status="FAIL")))
    assert manifest_qc({"qc": {"status": "PASS"}}, src, tmp_path, FPS)["status"] == "excluded_qc_fail"


def test_native_spike_review_and_current_receipt(tmp_path):
    from touchwam.data.snapshot.sidecar import manifest_qc

    native = dict(QC_OK, hard_checks={"motion_spike": "UNASSESSABLE"},
                  motion_spike_native={"status": "CHECKED_NO_CANDIDATES"})
    qc = _portable_qc(native, FPS)
    assert qc["status"] == "ok" and qc["qc_codes"] == "motion_spike_native_CHECKED_NO_CANDIDATES"
    review = dict(native, motion_spike_native={"status": "REVIEW", "review_status": "NEEDS_REVIEW"})
    assert _portable_qc(review, FPS)["status"] == "no_numeric_qc"
    explained = dict(native, motion_spike_native={"status": "REVIEW", "review_status": "EXPLAINED_CANDIDATE"})
    assert _portable_qc(explained, FPS)["status"] == "ok"
    assert _portable_qc(dict(native, status="FAIL"), FPS)["status"] == "excluded_qc_fail"
    # the current merged QC (source.json) wins over the stale receipt the annotation names
    (tmp_path / "old.json").write_text(json.dumps(dict(QC_OK, hard_checks={"motion_spike": "UNASSESSABLE"})))
    (tmp_path / "cur.json").write_text(json.dumps(native))
    ann = {"qc": {"status": "PASS", "source_receipt": str(tmp_path / "old.json")}}
    assert manifest_qc(ann, {"qc_receipt": str(tmp_path / "cur.json")}, tmp_path, FPS)["status"] == "ok"
    (tmp_path / "cur.json").write_text(json.dumps(dict(native, status="FAIL")))
    assert manifest_qc(ann, {"qc_receipt": str(tmp_path / "cur.json")}, tmp_path, FPS)["status"] == "excluded_qc_fail"
