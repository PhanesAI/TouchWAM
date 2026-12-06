"""Sidecar -> snapshot -> native reader path (touchwam/data/snapshot).

Synthetic RW-RL-style bucket + hand-written sidecar; video decode is replaced by
frame-index images so alignment of spans, actions and frames is checkable.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from touchwam.data.snapshot.prompt_policy import EpisodeLabels, HierarchicalPromptPolicy, build_prompt_policy, window_rng
from touchwam.data.snapshot.sidecar import SCHEMA as SIDECAR_SCHEMA, sha256_file
from touchwam.data.snapshot.spans import episode_spans, resolve_span_policy
from touchwam.data.utils.lerobotv3 import DataContractError

ROOT = Path(__file__).resolve().parents[2]
FPS = 15.0
CAMS = ("observation.images.camera_top", "observation.images.camera_wrist_left", "observation.images.camera_wrist_right")


# --------------------------------------------------------------------------- prompt policy


def _labels():
    return EpisodeLabels(task=7, starts=np.array([0, 40, 80]), ends=np.array([40, 80, 120]), texts=np.array([1, 2, 3]))


def _freq(policy, labels, start, end, n=4000):
    out = {}
    for i in range(n):
        c = policy.choose(labels, start, end, window_rng(0, 0, 0, i))
        out[c.text_id] = out.get(c.text_id, 0) + 1
    return {k: v / n for k, v in out.items()}


def test_inside_window_samples_task_or_its_subtask():
    f = _freq(HierarchicalPromptPolicy(inside={"task": 0.25, "subtask": 0.75}), _labels(), 45, 70)
    assert set(f) == {7, 2} and abs(f[7] - 0.25) < 0.03


def test_crossing_window_samples_task_current_or_next():
    p = HierarchicalPromptPolicy(crossing={"task": 0.2, "current": 0.5, "next": 0.3})
    f = _freq(p, _labels(), 30, 63)
    assert set(f) == {7, 1, 2} and abs(f[1] - 0.5) < 0.03 and abs(f[2] - 0.3) < 0.03


def test_crossing_without_next_renormalizes():
    labels = EpisodeLabels(task=7, starts=np.array([0]), ends=np.array([40]), texts=np.array([1]))
    f = _freq(HierarchicalPromptPolicy(crossing={"task": 0.2, "current": 0.4, "next": 0.4}), labels, 30, 63)
    assert set(f) == {7, 1} and abs(f[1] - 2 / 3) < 0.03


def test_by_overlap_and_uncovered():
    p = HierarchicalPromptPolicy(crossing_mode="by_overlap", crossing={"task": 0.0, "subtask": 1.0})
    f = _freq(p, _labels(), 30, 70)  # 10 frames of seg 0, 30 of seg 1
    assert abs(f[1] - 0.25) < 0.03 and abs(f[2] - 0.75) < 0.03
    gap = EpisodeLabels(task=7, starts=np.array([100]), ends=np.array([120]), texts=np.array([3]))
    assert _freq(HierarchicalPromptPolicy(), gap, 0, 33) == {7: 1.0}


def test_policy_is_deterministic_per_window_and_validates():
    p = build_prompt_policy({"type": "hierarchical_v1"})
    a = [p.choose(_labels(), 30, 63, window_rng(1, 2, 3, i)).text_id for i in range(50)]
    b = [p.choose(_labels(), 30, 63, window_rng(1, 2, 3, i)).text_id for i in range(50)]
    assert a == b
    with pytest.raises(ValueError):
        build_prompt_policy({"inside": {"task": 0, "subtask": 0}})
    with pytest.raises(ValueError):
        build_prompt_policy({"type": "nope"})


# --------------------------------------------------------------------------- span policy


def _ep(**kw):
    base = dict(status="ok", length=300, head_status="CHECKED", tail_status="CHECKED", motion_start_frame=20,
                motion_end_frame=280)
    return pd.Series({**base, **kw})


EMPTY_IV = pd.DataFrame(columns=["kind", "start_frame", "end_frame"])


def test_spans_trim_checked_boundaries_only():
    pol = resolve_span_policy({})
    assert episode_spans(_ep(), EMPTY_IV, pol, FPS) == ([(20, 280)], "ok")
    assert episode_spans(_ep(head_status="UNASSESSABLE", tail_status="UNASSESSABLE"), EMPTY_IV, pol, FPS) == ([(0, 300)], "ok")
    assert episode_spans(_ep(status="no_numeric_qc"), EMPTY_IV, pol, FPS) == ([], "no_numeric_qc")
    assert episode_spans(_ep(status="excluded_qc_fail"), EMPTY_IV, pol, FPS)[0] == []


def test_middle_static_keep_or_split():
    iv = pd.DataFrame({"kind": ["middle_static", "middle_static"], "start_frame": [100, 200], "end_frame": [140, 210]})
    assert episode_spans(_ep(), iv, resolve_span_policy({}), FPS)[0] == [(20, 280)]
    split = resolve_span_policy({"middle_static": "split", "middle_static_min_seconds": 2.0})
    # 40 frames = 2.67 s is cut; 10 frames = 0.67 s is kept.
    assert episode_spans(_ep(), iv, split, FPS)[0] == [(20, 100), (140, 280)]
    with pytest.raises(ValueError):
        resolve_span_policy({"middle_static": "drop"})


# --------------------------------------------------------------------------- end to end


def _write_bucket(root: Path, name: str, lengths):
    b = root / name
    (b / "meta/episodes/chunk-000").mkdir(parents=True)
    (b / "data/chunk-000").mkdir(parents=True)
    feats = {c: {"dtype": "video", "shape": [64, 64, 3]} for c in CAMS}
    for s in ("action", "observation.state"):
        feats |= {f"{s}.ee_base": {"dtype": "float32", "shape": [18]}, f"{s}.ee_base_valid": {"dtype": "bool", "shape": [2]},
                  f"{s}.gripper_open": {"dtype": "float32", "shape": [2]},
                  f"{s}.gripper_open_valid": {"dtype": "bool", "shape": [2]}}
    info = {"codebase_version": "v3.0", "fps": FPS, "splits": {"train": f"0:{len(lengths)}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "features": feats}
    (b / "meta/info.json").write_text(json.dumps(info))
    eps, rows, start = [], [], 0
    for ep, n in enumerate(lengths):
        rec = {"episode_index": ep, "length": n, "data/chunk_index": 0, "data/file_index": 0, "tasks": ["raw task"],
               "dataset_from_index": start, "dataset_to_index": start + n}
        for c in CAMS:
            rec |= {f"videos/{c}/chunk_index": 0, f"videos/{c}/file_index": 0, f"videos/{c}/from_timestamp": start / FPS}
        eps.append(rec)
        for t in range(n):
            g = start + t  # global frame number, encoded in x of both arms
            ee = np.zeros(18, np.float32)
            ee[0] = ee[9] = g
            ee[3:9] = ee[12:18] = [1, 0, 0, 0, 1, 0]
            valid = [True, True]
            if ep == 1 and t == 5:
                valid = [False, True]  # left arm invalid at one row
            act = ee.copy()
            if not valid[0]:
                act[:9] = np.nan
            rows.append({"frame_index": t, "episode_index": ep, "index": g, "task_index": 0,
                         "action.ee_base": act.tolist(), "action.ee_base_valid": valid,
                         "action.gripper_open": [0.25, 0.75], "action.gripper_open_valid": [t < n - 1, t < n - 1],
                         "observation.state.ee_base": ee.tolist(), "observation.state.ee_base_valid": [True, True],
                         "observation.state.gripper_open": [0.25, 0.75], "observation.state.gripper_open_valid": [True, True]})
        start += n
    pq.write_table(pa.Table.from_pylist(eps), b / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist(rows), b / "data/chunk-000/file-000.parquet")
    return b


def _write_sidecar(path: Path, bucket: str, lengths, statuses, labels):
    path.mkdir(parents=True)
    texts = sorted({t for _, _, _, t in labels} | {"the whole task"})
    tid = {t: i for i, t in enumerate(texts)}
    eps = pd.DataFrame([dict(bucket=bucket, episode_index=i, length=n, fps=FPS, status=s, record_id=f"r{i}", qc_status="PASS",
                             head_status="CHECKED", tail_status="CHECKED", motion_start_frame=10, motion_end_frame=n - 10,
                             n_subtasks=sum(1 for e, *_ in labels if e == i), task_text=tid["the whole task"])
                        for i, (n, s) in enumerate(zip(lengths, statuses))])
    lab = pd.DataFrame([dict(bucket=bucket, episode_index=e, seg=k, start_frame=s, end_frame=f, text_id=tid[t])
                        for k, (e, s, f, t) in enumerate(labels)])
    iv = pd.DataFrame(columns=["bucket", "episode_index", "kind", "start_frame", "end_frame", "start_s", "end_s"])
    tables = {"episodes.parquet": eps, "intervals.parquet": iv, "labels.parquet": lab,
              "texts.parquet": pd.DataFrame({"text_id": np.arange(len(texts), dtype=np.int32), "text": texts})}
    for name, df in tables.items():
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path / name)
    meta = {"schema": SIDECAR_SCHEMA, "annotation_version": "synthetic", "tables": {n: sha256_file(path / n) for n in tables}}
    (path / "SIDECAR.json").write_text(json.dumps(meta))


def _builder():
    spec = importlib.util.spec_from_file_location("build_snapshot", ROOT / "scripts/data/build_snapshot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_decode(monkeypatch):
    import touchwam.data.bases.lerobot_v3_reader as base

    def decode(path, indices, h, w):
        return [Image.new("RGB", (w, h), (i % 256, i // 256, 0)) for i in indices]

    monkeypatch.setattr(base, "_decode_video_frames", decode)


def _source_cfg(raw: Path, sidecar: Path, **kw):
    return {"type": "rwrl_eef", "source_kind": "robot", "expected_modalities": ["video_action"], "snapshot_source": "rwrl",
            "sidecar_dir": str(sidecar), "dataset_dir": str(raw), "num_frames": 33, "video_stride": 4, "window_stride": 1,
            "height": 384, "width": 320, "multiview": True, "unify_action": True, "normalize_mode": "quantile", **kw}


def test_snapshot_end_to_end(tmp_path, fake_decode):
    from touchwam.data.registry import build_dataset

    lengths = [120, 90, 60]
    raw = tmp_path / "raw"
    _write_bucket(raw, "sub_a", lengths)
    labels = [(0, 10, 60, "pick"), (0, 60, 110, "place"), (1, 10, 80, "push")]
    _write_sidecar(tmp_path / "sidecar", "sub_a", lengths, ["ok", "ok", "no_numeric_qc"], labels)
    b = _builder()
    built = {"rwrl": b.build_source("rwrl", _source_cfg(raw, tmp_path / "sidecar"), seed=3)}
    rep = built["rwrl"]["report"]
    assert rep["episodes_by_reason"]["no_numeric_qc"]["episodes"] == 1 and rep["episodes"] == 2
    snap = tmp_path / "snap"
    body = b.write_snapshot(snap, built, {"experiment": "test"})
    assert body["texts"] == 4  # task + pick/place/push

    cfg = _source_cfg(raw, tmp_path / "sidecar", snapshot_dir=str(snap), seed=3)
    ds = build_dataset(cfg)
    bucket = ds.buckets[0]
    assert list(bucket._ep_valid_start) == [10, 10] and list(bucket._ep_valid_end) == [110, 80]
    # train windows start at every legal frame that leaves 2 rows: (100-1) + (70-1)
    assert len(ds) == 99 + 69
    seen_prompts = set()
    for idx in range(len(ds)):
        s = ds[idx]
        ep_local = int(np.searchsorted(bucket._cum_n_starts, idx, side="right") - 1)
        offset = 10 + idx - int(bucket._cum_n_starts[ep_local])
        start_global = [0, 120][ep_local] + offset
        # head frame 0 of the canvas encodes the decoded frame index (red channel, mod 256)
        assert s["action"].shape == (32, 80) and s["action_mask"].shape == (32, 80)
        n_rows = min(33, int(bucket._ep_valid_end[ep_local]) - offset)
        assert s["video_mask"].sum() == len(range(0, n_rows, 4))
        mask = s["action_mask"].numpy()
        assert not mask[:, 20:34].any() and not mask[:, 44:].any()
        # a truncated tail window masks its final step; full windows supervise all 32
        assert mask[:, 0].sum() <= (32 if n_rows == 33 else n_rows - 1)
        seen_prompts.add(s["prompt"])
    assert seen_prompts <= {"the whole task", "pick", "place", "push"} and "place" in seen_prompts
    # the invalid left-arm row (episode 1, frame 5) is outside the legal span [10, 80): nothing to check;
    # validity masking is exercised directly below.
    ee = np.zeros(18, np.float32)
    ee[:9] = np.nan
    win = pd.DataFrame({"action.ee_base": [ee], "action.ee_base_valid": [np.array([False, True])],
                        "action.gripper_open": [np.array([0.5, np.nan], np.float32)],
                        "action.gripper_open_valid": [np.array([True, False])]})
    a, m = bucket._finalize_action(bucket._action_20d(win), 33)
    assert not m[0, 0:9].any() and m[0, 9] and m[0, 34:43].all() and not m[0, 43]
    assert not m[1:].any()  # rows beyond the one given row carry no target
    assert np.isfinite(a).all() and (a[0, 0:9] == 0).all()
    from touchwam.data.utils.normalization_package import build_normalization_manifest

    entry = {"config": dict(cfg, action_mode="eef"), "training_modality": ds.training_modality,
             "stats_path": ds.normalization_stats_path}
    assert ds.normalization_stats_path and build_normalization_manifest({"rwrl": entry})["sources"]["rwrl"]["stats_sha256"]
    from touchwam.data.utils.stats_io import load_stats_dict

    artifact = load_stats_dict(ds.normalization_stats_path)
    assert set(artifact) == {"eef", "eef_state"} and len(artifact["eef"]["q01"]) == 20
    stats = json.loads((snap / "sources/rwrl/stats.json").read_text())
    assert stats["action"]["q01"][3] == -1.0 and stats["action"]["q99"][3] == 1.0  # rot6d pinned

    # frozen: a span-policy change or a modified info.json is refused
    with pytest.raises(DataContractError):
        build_dataset(dict(cfg, span_policy={"middle_static": "split"}))
    with pytest.raises(DataContractError):
        build_dataset(dict(cfg, num_frames=17, video_stride=4))
    info = raw / "sub_a/meta/info.json"
    info.write_text(info.read_text() + " ")
    with pytest.raises(Exception, match="info.json changed"):
        build_dataset(cfg)


def test_snapshot_dataset_is_shared_between_ranks_through_the_index_cache(tmp_path, fake_decode):
    """training.dataset_index_cache_dir: rank 0 builds and pickles, another rank loads the same dataset."""
    import torch

    from touchwam.data.index_cache import build_dataset_shared

    lengths = [120, 90]
    raw = tmp_path / "raw"
    _write_bucket(raw, "sub_a", lengths)
    _write_sidecar(tmp_path / "sidecar", "sub_a", lengths, ["ok", "ok"], [(0, 10, 60, "pick"), (1, 10, 80, "push")])
    b = _builder()
    snap = tmp_path / "snap"
    b.write_snapshot(snap, {"rwrl": b.build_source("rwrl", _source_cfg(raw, tmp_path / "sidecar"), seed=3)},
                     {"experiment": "test"})
    cfg = _source_cfg(raw, tmp_path / "sidecar", snapshot_dir=str(snap), seed=3)
    built = build_dataset_shared(cfg, "train", tmp_path / "cache", rank=0)
    loaded = build_dataset_shared(cfg, "train", tmp_path / "cache", rank=1, wait_s=5)
    assert loaded is not built and len(loaded) == len(built) > 0
    assert loaded.buckets[0]._snapshot.snapshot_id == built.buckets[0]._snapshot.snapshot_id
    assert loaded.buckets[0]._snapshot.text(0) == built.buckets[0]._snapshot.text(0)     # the text table is mapped again
    for index in (0, len(built) // 2, len(built) - 1):
        one, two = built[index], loaded[index]
        assert sorted(one) == sorted(two)
        for key, value in one.items():
            if torch.is_tensor(value):
                assert torch.equal(value, two[key]), key
            elif isinstance(value, (str, int, float, bool)):
                assert value == two[key], key


def test_snapshot_files_are_verified(tmp_path, fake_decode):
    from touchwam.data.snapshot.store import Snapshot

    lengths = [80]
    raw = tmp_path / "raw"
    _write_bucket(raw, "sub_a", lengths)
    _write_sidecar(tmp_path / "sidecar", "sub_a", lengths, ["ok"], [(0, 0, 80, "do it")])
    b = _builder()
    snap = tmp_path / "snap"
    b.write_snapshot(snap, {"rwrl": b.build_source("rwrl", _source_cfg(raw, tmp_path / "sidecar"), seed=0)}, {})
    Snapshot(snap)
    labels = snap / "sources/rwrl/labels.parquet"
    labels.write_bytes(labels.read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        Snapshot(snap)


# Input-pipeline, host-sync and recompute switches the pretraining entry turns on. They change how fast a
# step runs and its memory (5.26 -> 4.92 s/step with identical losses), not the model,
# optimizer or schedule.
_PRETRAIN_SPEED_SETTINGS = {
    "training.action_block_fusion": True,
    "training.dataloader_prefetch_factor": 4,
    "training.dataloader_worker_nice": 10,
    "training.dataset_num_workers": 12,
    "training.gc_every_steps": 50,
    "training.gradient_checkpointing_layers": list(range(16)),
    "training.gradient_checkpointing_layers_video_only": list(range(15)),
    "training.numa_bind": True,
    "training.pinned_input_h2d": True,
    "training.rope_impl": "fp32",
    "training.tactile_fast_path.deferred_modality_sync": True,
    "training.tactile_fast_path.input_validation_steps": 20,
    "training.video_decode_threads": 1,
    "training.video_encode_first": True,
}


def test_video_root_must_be_a_finalized_tree(tmp_path, fake_decode):
    from touchwam.data.registry import build_dataset

    raw = tmp_path / "raw"
    _write_bucket(raw, "sub_a", [80])
    _write_sidecar(tmp_path / "sidecar", "sub_a", [80], ["ok"], [(0, 0, 80, "do it")])
    b = _builder()
    snap = tmp_path / "snap"
    b.write_snapshot(snap, {"rwrl": b.build_source("rwrl", _source_cfg(raw, tmp_path / "sidecar"), seed=0)}, {})
    tree = tmp_path / "reencoded.inprogress"
    tree.mkdir()
    cfg = _source_cfg(raw, tmp_path / "sidecar", snapshot_dir=str(snap), video_root=str(tree))
    with pytest.raises(DataContractError, match="COMPLETE.json"):
        build_dataset(cfg)
    (tree / "COMPLETE.json").write_text("{}")
    bucket = build_dataset(cfg).buckets[0]
    assert bucket._video_file_path(CAMS[0], 0, 3) == tree / "sub_a/videos" / CAMS[0] / "chunk-000/file-003.mp4"


def test_media_unreadable_episodes_are_dropped(tmp_path):
    from touchwam.data.snapshot.sidecar import STATUSES, load_media_reports

    report = tmp_path / "media.json"
    report.write_text(json.dumps({"episodes": [{"bucket": "sub_a", "episode_index": 3, "rel": "sub_a/videos/x.mp4",
                                                "reason": "source_video_undecodable"}]}))
    assert load_media_reports([report]) == {("sub_a", 3): "source_video_undecodable: sub_a/videos/x.mp4"}
    assert "media_unreadable" in STATUSES
    assert episode_spans(_ep(status="media_unreadable"), EMPTY_IV, resolve_span_policy({}), FPS) == ([], "media_unreadable")


def test_full_qc_schema_and_video_paths():
    from touchwam.data.snapshot.sidecar import _portable_qc, split_video_path

    assert split_video_path("videos/observation.images.primary/chunk-000/file-078.mp4") == ("", "observation.images.primary", 0, 78)
    assert split_video_path("a/b/c/videos/cam/chunk-001/file-002.mp4") == ("a/b/c", "cam", 1, 2)
    base = {"status": "PASS", "hard_checks": {"motion_spike": "CHECKED"}, "hard_failures": [],
            "episode_boundary_static": {"head_boundary_status": "CHECKED", "tail_boundary_status": "UNASSESSABLE",
                                        "first_motion_seconds": 1.0, "last_motion_seconds": None},
            "middle_action_static": {"intervals": [{"start_seconds": 4.0, "end_seconds": 6.5}]}}
    qc = _portable_qc(base, 30.0)
    assert qc["status"] == "ok" and qc["motion_start_frame"] == 30 and qc["motion_end_frame"] == -1
    assert qc["intervals"][0][:3] == ("middle_static", 120, 195)
    fail = dict(base, status="FAIL", hard_failures=[{"code": "flash"}, {"code": "MOTION_SPIKE", "intervals": []}],
                episode_selection={"exclude_episode": True})
    assert _portable_qc(fail, 30.0)["status"] == "excluded_qc_fail"
    assert _portable_qc(fail, 30.0)["qc_codes"] == "MOTION_SPIKE,flash"
    assert _portable_qc(dict(base, hard_checks={"motion_spike": "UNASSESSABLE"}), 30.0)["status"] == "no_numeric_qc"
    assert _portable_qc(dict(base, status="INCOMPLETE"), 30.0)["qc_codes"] == "qc_INCOMPLETE"
    old = {"status": "PASS", "numeric": {"motion_spike_status": "CHECKED", "episode_selection": {"exclude_episode": False}}}
    assert _portable_qc(old, 15.0)["status"] == "ok"


def test_concat_crossing_policy():
    from touchwam.data.snapshot.prompt_policy import concat_key, join_texts

    assert join_texts(["pick up the cup", "Pick up the cup.", "place it"]) == "Pick up the cup. Place it."
    labels = _labels()
    keys = np.array(sorted([concat_key([0, 1]), concat_key([1, 2]), concat_key([0, 1, 2])]))
    text_of = {concat_key([0, 1]): 12, concat_key([1, 2]): 23, concat_key([0, 1, 2]): 123}
    labels = EpisodeLabels(labels.task, labels.starts, labels.ends, labels.texts, keys,
                           np.array([text_of[k] for k in keys]))
    p = HierarchicalPromptPolicy(crossing_mode="concat", crossing={"task": 0.25, "concat": 0.75})
    f = _freq(p, labels, 30, 63)
    assert set(f) == {7, 12} and abs(f[12] - 0.75) < 0.03
    assert set(_freq(p, labels, 45, 70)) == {7, 2}  # inside: unchanged
    assert set(_freq(p, labels, 30, 130, n=200)) == {7, 123}  # every overlapped segment
    thin = HierarchicalPromptPolicy(crossing_mode="concat", min_overlap_frames=5)
    assert set(_freq(thin, labels, 37, 70, n=500)) == {7, 2}  # 3 frames of segment 0 do not count
    assert set(_freq(thin, labels, 30, 63, n=500)) == {7, 12}
    with pytest.raises(KeyError, match="min_overlap_frames"):
        p.choose(EpisodeLabels(7, labels.starts, labels.ends, labels.texts), 30, 63, window_rng(0, 0, 0, 0))
    with pytest.raises(ValueError, match="concat only"):
        HierarchicalPromptPolicy(min_overlap_frames=3)
    assert thin.describe()["min_overlap_frames"] == 5 and thin.needs_concat_texts


def test_finished_sources_are_checkpointed_and_reused(tmp_path, fake_decode, monkeypatch):
    lengths = [120, 90]
    raw = tmp_path / "raw"
    _write_bucket(raw, "sub_a", lengths)
    _write_sidecar(tmp_path / "sidecar", "sub_a", lengths, ["ok", "ok"], [(0, 10, 60, "pick")])
    b = _builder()
    ck = tmp_path / "ck"
    state = b.prepare_source("rwrl", _source_cfg(raw, tmp_path / "sidecar"), seed=3)
    assert b.load_checkpoint(ck, state, trust=False) is None
    built = b.finish_source(state)
    b.save_checkpoint(ck, state, built)
    again = b.load_checkpoint(ck, b.prepare_source("rwrl", _source_cfg(raw, tmp_path / "sidecar"), seed=3), trust=False)
    assert again["report"] == built["report"] and again["episodes"].equals(built["episodes"])
    assert again["meta"]["checkpoint"]["reused"]
    # another seed or config is never reused; changed reader code only with trust
    assert b.load_checkpoint(ck, b.prepare_source("rwrl", _source_cfg(raw, tmp_path / "sidecar"), seed=4), trust=False) is None
    monkeypatch.setattr(b, "reader_code_digest", lambda s: "0" * 64)
    assert b.load_checkpoint(ck, state, trust=False) is None
    assert b.load_checkpoint(ck, state, trust=True) is not None
