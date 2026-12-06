"""Per-dataset sidecar: the facts a published annotation delivery states about each raw episode.

A sidecar binds one annotation version to one raw LeRobot version (v3, or v2.x with
one file per episode) and lists **every** raw episode with an explicit status, so
nothing is excluded by mere absence.  It records facts only (QC outcome,
static/spike intervals, task and subtask labels in episode frames); what to do with
them is the span policy applied when a training snapshot is built
(``touchwam.data.snapshot.spans``).

Deliveries understood (``DELIVERY_READERS``):

``portable_task_json_v1``  manifest.jsonl + result.json / quality_check.json per record
                           (annotation).  The v3 records may carry only a reference
                           to the full QC (``latest_episode_qc`` / ``episode_quality_check``);
                           the referenced file is read.
``seven_file_episode_v1``  delivery_index.sqlite + task.json / events.json.
``manifest_record_v1``       manifest.jsonl + annotation_record_v1.json / source.json per
                           record; times are clip-local seconds, the clip is
                           ``source_interval_start_s .. end_s`` of the camera file, QC is
                           the referenced receipt(s).

A record may cover only part of its raw episode (a trimmed clip); its range is kept as
``record_start_frame`` / ``record_end_frame`` and frames outside it are never legal.

Layout of ``<sidecar_dir>/``::

    SIDECAR.json        schema, bindings, counts/hours per status, table sha256s
    episodes.parquet    one row per raw episode
    intervals.parquet   middle_static / motion_spike intervals in episode frames
    labels.parquet      subtask segments: bucket, episode_index, seg, start_frame, end_frame, text
    texts.parquet       text_id -> text (sorted, unique; task and subtask texts)

``bucket`` is the bucket directory relative to the raw version root
(``r1lite_fold_clothes``, ``train/add_remove_lid``).  Frames are episode-relative
and half-open.  Second->frame conversion rounds static and spike intervals
outward (never shrinks an excluded interval).
"""
from __future__ import annotations

import bisect
import functools
import glob
import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = "touchwam_sidecar_v1"
STATUSES = (
    "ok",                  # delivered, QC passed (or numeric QC not applicable to the source)
    "excluded_qc_fail",    # QC FAIL / episode_selection.exclude_episode (motion spike)
    "no_numeric_qc",       # robot data whose numeric QC did not run or could not assess motion
    "static_whole",        # numeric QC found no motion at all
    "not_delivered",       # raw episode without a delivered annotation record
    "alignment_mismatch",  # record interval disagrees with the raw episode length / fps
    "duplicate_record",    # more than one delivered record maps to this episode
    "media_unreadable",    # a camera file of the episode cannot be decoded (media report)
    "raw_task_only",       # QC passed but no formal annotation caption/subtasks (task text is the raw source task)
)
EPS = 1e-3  # seconds*fps tolerance for float32 clocks
V2_FILE = -1  # chunk marker of a v2.x per-episode video file (file index = episode index)
_SKIP_DIRS = {"data", "videos", "images", "meta", "provenance", "evidence"}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_video_path(rel: str):
    """Relative camera file -> (bucket, camera, chunk, file).

    v3: ``<bucket>/videos/<camera>/chunk-XXX/file-YYY.mp4``;
    v2.x: ``<bucket>/videos/chunk-XXX/<camera>/episode_NNNNNN.mp4`` -> (bucket, camera, -1, episode).
    A root-level bucket (``videos/...``, DROID) gives bucket ``""``.
    """
    head, sep, tail = ("/" + rel).partition("/videos/")
    head = head[1:]
    parts = tail.split("/")
    if sep and len(parts) == 3 and parts[1].startswith("chunk-") and parts[2].startswith("file-"):
        return head, parts[0], int(parts[1][6:]), int(parts[2][5:].split(".")[0])
    if sep and len(parts) == 3 and parts[0].startswith("chunk-") and parts[2].startswith("episode_"):
        return head, parts[1], V2_FILE, int(parts[2][8:].split(".")[0])
    raise ValueError(f"unexpected video path layout: {rel}")


def raw_layout(bucket_dir: Path) -> str:
    if (bucket_dir / "meta/episodes").is_dir():
        return "lerobot_v3"
    if (bucket_dir / "meta/episodes.jsonl").is_file():
        return "lerobot_v2"
    info_path = bucket_dir / "meta/info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text())
        if "{chunk_index" in str(info.get("data_path", "")) and glob.glob(str(bucket_dir / "data/chunk-*/file-*.parquet")):
            return "lerobot_v3"
    raise ValueError(f"{bucket_dir}: neither meta/episodes/ (v3) nor meta/episodes.jsonl (v2)")


def _v3_episodes_from_data(bucket_dir: Path, info: dict, cams: List[str], fps: float) -> pd.DataFrame:
    """Reconstruct episode lengths (and single-file camera offsets) from v3 data parquets when meta/episodes is absent."""
    files = sorted(glob.glob(str(bucket_dir / "data/chunk-*/file-*.parquet")))
    if not files:
        raise ValueError(f"{bucket_dir}: no data/chunk-*/file-*.parquet files")
    counts: Dict[int, int] = {}
    first_index: Dict[int, int] = {}
    has_index = "index" in set(pq.read_schema(files[0]).names)
    cols = ["episode_index", "index"] if has_index else ["episode_index"]
    for f in files:
        tb = pq.read_table(f, columns=cols)
        ep = tb["episode_index"].to_numpy()
        if not len(ep):
            continue
        uniq, idx, cnt = np.unique(ep, return_index=True, return_counts=True)
        gidx = tb["index"].to_numpy() if has_index else None
        for u, pos, c in zip(uniq.tolist(), idx.tolist(), cnt.tolist()):
            ei = int(u)
            counts[ei] = counts.get(ei, 0) + int(c)
            if gidx is not None:
                v = int(gidx[pos])
                if ei not in first_index or v < first_index[ei]:
                    first_index[ei] = v
    ep_ids = sorted(counts)
    lengths = [counts[e] for e in ep_ids]
    eps = pd.DataFrame({"episode_index": ep_ids, "length": lengths})
    if has_index:
        offsets = np.asarray([first_index[e] for e in ep_ids], dtype=np.int64)
    else:
        offsets = np.concatenate([[0], np.cumsum(lengths[:-1], dtype=np.int64)]) if lengths else np.zeros(0, dtype=np.int64)
    total_frames = int(sum(lengths))
    for c in cams:
        vfiles = sorted(glob.glob(str(bucket_dir / f"videos/{c}/chunk-*/file-*.mp4")))
        if len(vfiles) == 1:
            rel = os.path.relpath(vfiles[0], bucket_dir)
            _, _, chunk_idx, file_idx = split_video_path(rel)
            eps[f"videos/{c}/chunk_index"] = int(chunk_idx)
            eps[f"videos/{c}/file_index"] = int(file_idx)
            eps[f"videos/{c}/from_timestamp"] = offsets.astype(np.float64) / fps
    if total_frames != int(info.get("total_frames", total_frames)):
        raise ValueError(f"{bucket_dir}: data rows {total_frames} != meta/info.json total_frames {info.get('total_frames')}")
    return eps


def raw_episodes(bucket_dir: Path) -> pd.DataFrame:
    """episode_index, length and every camera's (chunk, file, from_frame) of one raw bucket.

    v2.x buckets keep one video file per episode: chunk ``V2_FILE``, file = episode index,
    from_frame 0.
    """
    info = json.loads((bucket_dir / "meta/info.json").read_text())
    fps = float(info["fps"])
    cams = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    layout = raw_layout(bucket_dir)
    if layout == "lerobot_v3":
        ep_files = sorted(glob.glob(str(bucket_dir / "meta/episodes/*/*.parquet")))
        if ep_files:
            want = ["episode_index", "length"] + [f"videos/{c}/{f}" for c in cams for f in ("chunk_index", "file_index", "from_timestamp")]
            frames = []
            for p in ep_files:
                have = set(pq.read_schema(p).names)
                frames.append(pq.read_table(p, columns=[w for w in want if w in have]).to_pandas())
            eps = pd.concat(frames, ignore_index=True)
        else:
            eps = _v3_episodes_from_data(bucket_dir, info, cams, fps)
    else:
        rows = [json.loads(line) for line in open(bucket_dir / "meta/episodes.jsonl") if line.strip()]
        eps = pd.DataFrame({"episode_index": [int(r["episode_index"]) for r in rows],
                            "length": [int(r["length"]) for r in rows]})
        for c in cams:
            eps[f"videos/{c}/chunk_index"] = V2_FILE
            eps[f"videos/{c}/file_index"] = eps.episode_index
            eps[f"videos/{c}/from_timestamp"] = 0.0
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    if eps.episode_index.duplicated().any():
        raise ValueError(f"{bucket_dir}: duplicate episode_index")
    for c in cams:
        col = f"videos/{c}/from_timestamp"
        if col in eps:
            eps[f"videos/{c}/from_frame"] = np.round(eps[col].to_numpy() * fps).astype(np.int64)
    eps.attrs.update(fps=fps, cameras=cams, layout=layout, info_sha256=sha256_file(bucket_dir / "meta/info.json"))
    return eps


def discover_buckets(raw_root: Path) -> List[str]:
    """Bucket directories (with meta/info.json) relative to the raw root; ``.`` is the root itself.

    Multi-job conversions list their buckets in ``dataset_index.json``; otherwise the tree
    is walked (hidden, data and video directories are not entered).
    """
    raw_root = Path(raw_root)
    index = raw_root / "dataset_index.json"
    if index.is_file():
        # Auxiliary buckets (independent camera clocks) are not episodes of their own.
        paths = [b["path"] for b in json.loads(index.read_text())["buckets"] if b.get("role", "primary") == "primary"]
        missing = [p for p in paths if not (raw_root / p / "meta/info.json").is_file()]
        if missing:
            raise ValueError(f"{index}: {len(missing)} listed buckets have no meta/info.json, e.g. {missing[:3]}")
        return sorted(str(Path(p)) for p in paths)
    found = []
    for dirpath, dirnames, filenames in os.walk(raw_root):
        d = Path(dirpath)
        if (d / "meta/info.json").is_file():
            found.append(str(d.relative_to(raw_root)))
            dirnames[:] = []
            continue
        if len(d.relative_to(raw_root).parts) >= 6:
            dirnames[:] = []
        dirnames[:] = sorted(x for x in dirnames if not x.startswith(".") and x not in _SKIP_DIRS)
    return sorted(found)


def _frames_floor(seconds, fps):
    return int(math.floor(float(seconds) * fps + EPS))


def _frames_ceil(seconds, fps):
    return int(math.ceil(float(seconds) * fps - EPS))


def segments_to_frames(events, fps: float, length: int, offset: int = 0):
    """[(start_s, end_s, text)] relative to frame ``offset`` -> sorted [(start_frame, end_frame, text)] in the episode."""
    out = []
    for start_s, end_s, text in events:
        text = (text or "").strip()
        if not text:
            continue
        s = max(0, min(length, offset + int(round(float(start_s) * fps))))
        e = max(0, min(length, offset + int(round(float(end_s) * fps))))
        if e > s:
            out.append((s, e, text))
    return sorted(out)


# --------------------------------------------------------------------------- QC


def _portable_qc(q: dict, fps: float) -> dict:
    """A full QC report (quality_check.json / QC receipt) -> sidecar QC facts.

    Schemas: the supplemental v1 one (``numeric`` block with
    ``episode_selection`` / ``motion_spike_status``), the full-QC v2 one
    (top-level ``episode_selection``, ``hard_checks.motion_spike``; also the receipts of
    manifest deliveries) and the numeric summary v3 (``numeric.status`` /
    ``numeric.hard_checks``).  Any hard failure is FAIL and excludes the whole episode;
    QC that is INCOMPLETE or could not assess motion spikes counts as no numeric QC;
    numeric QC that is NOT_APPLICABLE (no robot state or action) with a passing
    record counts as passed.  A native-frame spike review (``motion_spike_native``)
    that found no candidate, or whose candidates were explained, counts as a
    motion-spike check where the original one was UNASSESSABLE; it never overrides a FAIL.
    """
    if q.get("status") is None and isinstance(q.get("original"), dict) and q["original"].get("status"):
        # Records without a top-level outcome keep it nested under ``original``.
        q = dict(q, status=q["original"]["status"])
    numeric = q.get("numeric") or {}
    sel = q.get("episode_selection") or numeric.get("episode_selection") or {}
    spike = ((q.get("hard_checks") or {}).get("motion_spike") or numeric.get("motion_spike_status")
             or (numeric.get("hard_checks") or {}).get("motion_spike"))
    codes = sorted({str(h.get("code") or h.get("check")) for h in q.get("hard_failures") or [] if isinstance(h, dict)})
    native = q.get("motion_spike_native") if isinstance(q.get("motion_spike_native"), dict) else {}
    native_ok = native.get("status") == "CHECKED_NO_CANDIDATES" or (
        native.get("status") == "REVIEW" and native.get("review_status") == "EXPLAINED_CANDIDATE")
    by_native = spike != "CHECKED" and native_ok
    if by_native:
        spike = "CHECKED"
    not_applicable = spike is None and numeric.get("status") == "NOT_APPLICABLE"
    if q.get("status") == "FAIL" or sel.get("exclude_episode"):
        status = "excluded_qc_fail"
    elif q.get("status") == "PASS" and not_applicable:
        status, codes = "ok", ["numeric_NOT_APPLICABLE"]
    elif q.get("status") != "PASS" or spike != "CHECKED":
        status = "no_numeric_qc"
        if q.get("status") != "PASS":
            codes = [f"qc_{q.get('status')}"]
        elif spike is None and numeric.get("status"):
            codes = [f"numeric_{numeric['status']}"]
        else:
            codes = [f"motion_spike_{spike}"]
    else:
        status = "ok"
        if by_native:
            codes = [f"motion_spike_native_{native.get('review_status') if native.get('status') == 'REVIEW' else native['status']}"]
    b = q.get("episode_boundary_static") or numeric.get("episode_boundary_static") or {}
    na = "NOT_APPLICABLE" if not_applicable else "NOT_EVALUATED"
    head = b.get("head_boundary_status") or na
    tail = b.get("tail_boundary_status") or na
    if status == "ok" and b.get("no_motion_detected"):
        status = "static_whole"
    first = b.get("first_motion_seconds")
    last = b.get("last_motion_seconds")
    out = dict(status=status, qc_status=str(q.get("status")), head_status=head, tail_status=tail,
               motion_start_frame=-1, motion_end_frame=-1, intervals=[], qc_codes=",".join(codes))
    if head == "CHECKED":
        out["motion_start_frame"] = _frames_ceil(first, fps) if first is not None else 0
    if tail == "CHECKED" and last is not None:
        out["motion_end_frame"] = _frames_floor(last, fps)
    m = q.get("middle_action_static") or numeric.get("middle_action_static") or {}
    for i in m.get("intervals") or []:
        out["intervals"].append(("middle_static", _frames_floor(i["start_seconds"], fps),
                                 _frames_ceil(i["end_seconds"], fps), i["start_seconds"], i["end_seconds"]))
    for h in q.get("hard_failures") or []:
        if isinstance(h, dict) and h.get("code") == "MOTION_SPIKE":
            for i in h.get("intervals") or []:
                s = i.get("start_frame")
                e = i.get("end_frame_exclusive")
                s = s if s is not None else _frames_floor(i["start_seconds"], fps)
                e = e if e is not None else _frames_ceil(i["end_seconds"], fps)
                out["intervals"].append(("motion_spike", int(s), int(e), i.get("start_seconds"), i.get("end_seconds")))
    return out


def _no_qc(qc_status, code: str) -> dict:
    return dict(status="no_numeric_qc", qc_status=str(qc_status), head_status="NOT_EVALUATED",
                tail_status="NOT_EVALUATED", motion_start_frame=-1, motion_end_frame=-1, intervals=[], qc_codes=code)


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None


def resolve_qc_reference(q: dict, root: Path) -> Tuple[dict, Optional[bool]]:
    """Record quality_check.json -> (full QC report, reference state).

    v3 records keep the full report in ``quality_checks/<id>.json`` and point to it
    with ``latest_episode_qc.path`` or ``episode_quality_check``.  The report decides;
    a record-level FAIL / exclusion still excludes.  State: None without a reference,
    True when it was read, False when it dangles (the caller records ``qc_ref_missing``).
    """
    ref = (q.get("latest_episode_qc") or {}).get("path") if isinstance(q.get("latest_episode_qc"), dict) else None
    ref = ref or (q.get("episode_quality_check") if isinstance(q.get("episode_quality_check"), str) else None)
    if not ref:
        return q, None
    full = _load_json(Path(root) / ref)
    if full is None:
        return q, False
    full = dict(full)
    if q.get("status") == "FAIL" or (q.get("episode_selection") or {}).get("exclude_episode"):
        full["status"] = "FAIL"
    return full, True


# --------------------------------------------------------------------------- deliveries
#
# Every reader yields dicts with: record_id, video_path (absolute, or relative to the raw
# root), start_frame / end_frame in the camera file (or None with start_s / end_s), fps,
# task, task_status, events [(start_s, end_s, text)] relative to the record start,
# qc (facts) and qc_origin ("record": QC times relative to the record start, "episode":
# relative to the raw episode), optionally bucket / episode_index naming the episode.


def iter_portable_delivery(delivery_dir: Path, workers: int = 96):
    """Portable task JSON (manifest.jsonl + result/quality_check per record)."""
    manifest = [json.loads(line) for line in open(delivery_dir / "manifest.jsonl")]

    def load(r):
        d = delivery_dir / r["relative_directory"]
        res = json.loads((d / "result.json").read_text())
        q, ref = resolve_qc_reference(json.loads((d / "quality_check.json").read_text()), delivery_dir)
        vi = r.get("video_interval") or {}
        fi = vi.get("frame_interval")
        video = (r.get("video") or {}).get("path")
        qc_origin = "record"
        if r.get("frame_interval") and not video:
            # Clip records: frame interval of the raw episode, cameras in source.json; the QC
            # report covers the whole episode.
            fi = {"start_frame": r["frame_interval"]["start"], "end_frame": r["frame_interval"]["end"],
                  "fps": r["frame_interval"]["fps"]}
            cams = (_load_json(d / "source.json") or {}).get("cameras") or {}
            video = next(iter(cams.values()))["path"]
            qc_origin = "episode"
        if fi:
            fps = float(fi["fps"])
            start = int(fi["start_frame"])
            end = int(fi["end_frame"] if "end_frame" in fi else fi["end_frame_exclusive"])
        else:
            fps, start, end = float(vi.get("fps") or 0) or None, None, None
        events = [(e["start_s"], e["end_s"], e.get("description")) for e in res.get("events") or []]
        task = res.get("task") or {}
        qc = _no_qc(q.get("status"), "qc_ref_missing") if ref is False else _portable_qc(q, fps or 30.0)
        return dict(record_id=r["id"], video_path=video, start_frame=start, end_frame=end, fps=fps,
                    start_s=vi.get("start_seconds"), end_s=vi.get("end_seconds"),
                    task=task.get("text") if isinstance(task, dict) else task,
                    task_status=task.get("status") if isinstance(task, dict) else None,
                    bucket=r.get("task_directory"), episode_index=r.get("episode_index"),
                    events=events, qc=qc, qc_origin=qc_origin, qc_fps=fps or 30.0)

    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(load, manifest, chunksize=64)


def iter_seven_file_delivery(delivery_dir: Path, workers: int = 64):
    """Seven-file episode delivery: delivery_index.sqlite + task.json/events.json.

    Human ego data carries annotation video QC only (every delivered record passed it;
    excluded records are absent from the index), so numeric QC is NOT_APPLICABLE.
    """
    con = sqlite3.connect(f"file:{delivery_dir / 'delivery_index.sqlite'}?mode=ro", uri=True)
    rows = con.execute("select episode_id, source_id, annotation_dir, video_relative_path, start_frame, end_frame, fps "
                       "from episodes order by episode_id").fetchall()
    if con.execute("select count(*) from exclusions").fetchone()[0]:
        raise ValueError("seven-file delivery lists exclusions; extend the sidecar builder to record them")
    con.close()

    def load(r):
        episode_id, source_id, ann, video, start, end, fps = r
        d = delivery_dir / ann
        task = json.loads((d / "task.json").read_text()).get("task") or {}
        ev = json.loads((d / "events.json").read_text()).get("events") or []
        qc = dict(status="ok", qc_status="PASS", head_status="NOT_APPLICABLE", tail_status="NOT_APPLICABLE",
                  motion_start_frame=-1, motion_end_frame=-1, intervals=[], qc_codes="")
        return dict(record_id=source_id, episode_id=episode_id, video_path=video, start_frame=int(start),
                    end_frame=int(end), fps=float(fps), task=task.get("text"),
                    events=[(e["start_s"], e["end_s"], e.get("description")) for e in ev], qc=qc, qc_origin="record")

    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(load, rows, chunksize=64)


_EPISODE_ID = re.compile(r"^(?P<bucket>.+):episode:(?P<ep>\d+)$")


def _manifest_receipts(ann: dict, src: dict, root: Path) -> List[dict]:
    paths = []

    def add(value):  # a path, a {path: ...} entry, or a list of either
        if isinstance(value, (list, tuple)):
            for v in value:
                add(v)
        elif isinstance(value, dict):
            add(value.get("path"))
        elif value:
            paths.append(str(value))

    # source.json's qc_receipt is the delivery's current merged QC; the annotation's
    # source_receipt is the run it was annotated against and is stale when both exist.
    if src.get("qc_receipt"):
        add(src.get("qc_receipt"))
    else:
        add((ann.get("qc") or {}).get("source_receipt"))
    add(src.get("qc_receipts"))
    out, seen = [], set()
    for p in paths:
        p = Path(p) if str(p).startswith("/") else Path(root) / p
        if p in seen:
            continue
        seen.add(p)
        q = _load_json(p)
        if q is not None:
            out.append(q)
    return out


def manifest_qc(ann: dict, src: dict, root: Path, fps: float) -> dict:
    """QC facts of a manifest record: the receipt with numeric checks decides; any FAIL excludes."""
    receipts = _manifest_receipts(ann, src, root)
    status = None if src.get("qc_receipt") else (ann.get("qc") or {}).get("status")
    if not receipts:
        return _no_qc(status, "numeric_qc_missing")
    # A record may hold a video QC receipt (motion spike NOT_APPLICABLE) next to the numeric one:
    # the receipt that actually assessed motion decides, then one that tried, then any.
    rank = {"CHECKED": 0, "UNASSESSABLE": 1}

    def spike(r):
        n = r.get("motion_spike_native") if isinstance(r.get("motion_spike_native"), dict) else {}
        if n.get("status") == "CHECKED_NO_CANDIDATES" or n.get("review_status") == "EXPLAINED_CANDIDATE":
            return 0
        return rank.get((r.get("hard_checks") or {}).get("motion_spike"), 2)
    q = dict(min(receipts, key=spike))
    if status == "FAIL" or any(r.get("status") == "FAIL" for r in receipts):
        q["status"] = "FAIL"
        q["hard_failures"] = [h for r in receipts for h in r.get("hard_failures") or []]
    return _portable_qc(q, fps)


def iter_manifest_delivery(delivery_dir: Path, workers: int = 96):
    """manifest_record_v1 delivery: annotation_record_v1.json + source.json per record.

    The record's camera file is ``source.camera.path`` (or ``video_path``); the annotated
    clip is ``[source_interval_start_s, source_interval_end_s)`` of that file and every
    window time is clip-local.  ``original_record_id`` (``<bucket path>:episode:<n>``)
    names the raw episode when present.
    """
    manifest = [json.loads(line) for line in open(delivery_dir / "manifest.jsonl")]

    def load(r):
        rid = r.get("id") or r["video_id"]  # touch_in_the_wild manifests name records by video_id
        d = delivery_dir / (r.get("relative_directory") or f"annotations/{rid}")
        name = next((f for f in r.get("sha256") or {} if f.startswith("annotation_record")), "annotation_record_v1.json")
        if not (d / name).is_file():
            return None  # a placeholder ("annotation unavailable"): nothing was annotated
        ann = json.loads((d / name).read_text())
        src = _load_json(d / "source.json") or {}
        cam = src.get("camera") if isinstance(src.get("camera"), dict) else {}
        video = cam.get("path") or src.get("video_path") or r.get("camera_path") or r.get("video_path")
        si = ann.get("source_annotation") or src.get("source_interval") or {}
        if si.get("time_axis") not in (None, "clip_local"):
            raise ValueError(f"{d}: unsupported time axis {si.get('time_axis')!r}")
        fps = float(ann.get("fps") or 0) or None
        start_s = float(si.get("source_interval_start_s") or 0.0)
        end_s = si.get("source_interval_end_s")
        end_s = float(end_s) if end_s is not None else start_s + float(ann.get("duration_s") or 0.0)
        ti = ann.get("task_instruction")
        task = (ti.get("text") if isinstance(ti, dict) else ti) or ann.get("task")
        windows = ann.get("action_windows") or []
        events = [(w["start_s"], w["end_s"], w.get("action_description")) for w in windows]
        bucket = ep = None
        m = _EPISODE_ID.match(str(src.get("original_record_id") or ""))
        if m:
            bucket, ep = m.group("bucket"), int(m.group("ep"))
        return dict(record_id=rid, video_path=video, start_frame=None, end_frame=None, fps=fps,
                    start_s=start_s, end_s=end_s, task=task, task_status=None, bucket_path=bucket,
                    episode_index=ep, events=events, qc=manifest_qc(ann, src, delivery_dir, fps or 30.0),
                    qc_origin="episode", qc_fps=fps or 30.0, data_source_type=ann.get("data_source_type"))

    with ThreadPoolExecutor(workers) as pool:
        yield from (rec for rec in pool.map(load, manifest, chunksize=64) if rec is not None)


DELIVERY_READERS = {"portable_task_json_v1": iter_portable_delivery, "seven_file_episode_v1": iter_seven_file_delivery,
                    "manifest_record_v1": iter_manifest_delivery}
# Records of these formats may cover only part of a raw episode (a clip); portable records
# must cover the whole episode unless the build says otherwise.
PARTIAL_RECORDS = {"manifest_record_v1": True, "portable_task_json_v1": False, "seven_file_episode_v1": False}


# --------------------------------------------------------------------------- build


def load_media_reports(paths) -> Dict[tuple, str]:
    """{(bucket, episode_index): reason} from media reports.

    A report is JSON ``{"raw_root": ..., "episodes": [{"bucket", "episode_index", "rel", "reason"}, ...]}``,
    e.g. the source files a full decode (the crf10 re-encode) could not read.
    """
    out = {}
    for path in paths or ():
        doc = json.loads(Path(path).read_text())
        for e in doc["episodes"]:
            out[(str(e["bucket"]), int(e["episode_index"]))] = f"{e['reason']}: {e.get('rel', '')}"
    return out


def parse_path_map(items: Sequence[str]) -> List[Tuple[str, str]]:
    """``OLD=NEW`` prefix rewrites (longest prefix first) and ``re:PATTERN=REPL`` substitutions (in order, after)."""
    prefix, regex = [], []
    for item in items or ():
        old, sep, new = str(item).partition("=")
        if not sep or not old or old == "re:":
            raise ValueError(f"map entry must be OLD=NEW or re:PATTERN=REPL, got {item!r}")
        (regex if old.startswith("re:") else prefix).append((old, new))
    return sorted(prefix, key=lambda p: -len(p[0])) + regex


def _remap(path: str, path_map) -> str:
    done = False
    for old, new in path_map:
        if old.startswith("re:"):
            path = re.sub(old[3:], new, path)
        elif not done and path.startswith(old):
            path, done = new + path[len(old):], True
    return path


def _source_episodes(bucket_dir: Path, column: str) -> Dict[int, int]:
    """{episode_index: source episode} of a converted bucket (one value per episode, else an error)."""
    out = {}
    for p in sorted(glob.glob(str(bucket_dir / "data/*/*.parquet"))):
        t = pq.read_table(p, columns=["episode_index", column]).to_pandas()
        g = t.groupby("episode_index")[column].agg(["min", "max"])
        if (g["min"] != g["max"]).any():
            raise ValueError(f"{p}: {column} is not constant within an episode")
        out.update({int(e): int(v) for e, v in g["min"].items()})
    return out


def load_record_map(path) -> Dict[str, dict]:
    """Explicit record -> raw episode bindings (jsonl), for raw versions converted from native media.

    Each line: ``record_id``, ``bucket``, ``episode_index`` and ``clip_s`` / ``frame``, monotone
    anchors that take a record-clip second (the time axis of its windows) to a frame of that
    episode; between anchors the frame is interpolated, outside them it is clamped.
    """
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        e = json.loads(line)
        s, f = np.asarray(e["clip_s"], dtype=np.float64), np.asarray(e["frame"], dtype=np.float64)
        if len(s) < 2 or len(s) != len(f) or (np.diff(s) <= 0).any() or (np.diff(f) < 0).any():
            raise ValueError(f"{path}: record {e.get('record_id')} needs >= 2 increasing anchors")
        if e["record_id"] in out:
            raise ValueError(f"{path}: record {e['record_id']} bound twice")
        out[e["record_id"]] = dict(bucket=str(e["bucket"]), episode_index=int(e["episode_index"]), clip_s=s, frame=f)
    return out


def detect_delivery(annotation_dir: Path, binding: dict, fmt: Optional[str] = None) -> Tuple[str, Path]:
    """(delivery format, delivery directory) of an annotation directory."""
    if "delivery_root" in binding:
        delivery_dir = annotation_dir / binding["delivery_root"]
    else:
        delivery_dir = annotation_dir if (annotation_dir / "manifest.jsonl").is_file() else annotation_dir / "delivery"
    fmt = fmt or binding.get("delivery_format")
    if fmt in (None, "seven_file_episode_v1") and not (delivery_dir / "delivery_index.sqlite").is_file():
        subs = [p for p in delivery_dir.iterdir() if (p / "delivery_index.sqlite").is_file()] if delivery_dir.is_dir() else []
        if fmt == "seven_file_episode_v1" and len(subs) != 1:
            raise ValueError(f"expected one seven-file delivery under {delivery_dir}, got {subs}")
        if len(subs) == 1:
            return "seven_file_episode_v1", subs[0]
    elif (delivery_dir / "delivery_index.sqlite").is_file() and fmt in (None, "seven_file_episode_v1"):
        return "seven_file_episode_v1", delivery_dir
    if fmt:
        return fmt, delivery_dir
    with open(delivery_dir / "manifest.jsonl") as f:
        first = json.loads(f.readline())
    names = set(first.get("sha256") or {})
    if not names and first.get("relative_directory"):
        names = set(os.listdir(delivery_dir / first["relative_directory"]))
    if any(n.startswith("annotation_record") for n in names):
        return "manifest_record_v1", delivery_dir
    return "portable_task_json_v1", delivery_dir


def _mapped_qc(qc: dict, rec: dict, conv, length: int) -> dict:
    """QC frames of a mapped record (record or source-episode frames at the QC rate) -> raw episode frames."""
    qfps = float(rec.get("qc_fps") or rec.get("fps") or 30.0)
    base = float(rec.get("start_s") or 0.0) if rec.get("qc_origin") == "episode" else 0.0

    def frame(f, outward):
        x = conv(f / qfps - base)
        return max(0, min(length, int(math.floor(x + EPS)) if outward < 0 else int(math.ceil(x - EPS))))

    out = dict(qc, intervals=[(k, frame(s, -1), frame(e, 1), s_s, e_s) for k, s, e, s_s, e_s in qc["intervals"]])
    out["motion_start_frame"] = frame(qc["motion_start_frame"], 1) if qc["motion_start_frame"] >= 0 else -1
    out["motion_end_frame"] = frame(qc["motion_end_frame"], -1) if qc["motion_end_frame"] >= 0 else -1
    return out


def _same_content(a: dict, b: dict) -> bool:
    """Two records of one episode that state the same facts (one is kept, the other is a copy)."""
    def facts(r):
        ev = tuple((round(float(s), 3), round(float(e), 3), (t or "").strip()) for s, e, t in r["events"])
        return ((r["task"] or "").strip(), ev, r["qc"]["status"], r["qc"]["qc_codes"],
                r["record_start"], r["record_end"])
    return facts(a) == facts(b)


class _RawIndex:
    """Camera file -> raw episodes, exact (file, start frame) and by containment."""

    def __init__(self, raw: Dict[str, pd.DataFrame]):
        self.exact, self.files, self.alias = {}, {}, {}
        for b, eps in raw.items():
            for cam in eps.attrs["cameras"]:
                if f"videos/{cam}/from_frame" not in eps:
                    continue
                short = cam.split(".")[-1]
                self.alias.setdefault((b, short), set()).add(cam)
                keys = zip(eps[f"videos/{cam}/chunk_index"], eps[f"videos/{cam}/file_index"],
                           eps[f"videos/{cam}/from_frame"], eps.length)
                for row, (chunk, file, start, length) in enumerate(keys):
                    key = (b, cam, int(chunk), int(file))
                    self.exact[key + (int(start),)] = row
                    self.files.setdefault(key, []).append((int(start), int(length), row))
        for v in self.files.values():
            v.sort()

    def camera(self, bucket: str, cam: str) -> str:
        """The info.json camera key of a path component (v2 paths may use the short key)."""
        names = self.alias.get((bucket, cam.split(".")[-1]), set())
        return cam if cam in names or len(names) != 1 else next(iter(names))

    def find(self, bucket, cam, chunk, file, start, end, partial: bool):
        """(row, record start in the episode, record end) or None."""
        key = (bucket, self.camera(bucket, cam), chunk, file)
        row = self.exact.get(key + (start,))
        if row is not None:
            return row, 0, end - start
        if not partial:
            return None
        eps = self.files.get(key) or []
        i = bisect.bisect_right(eps, (start, 1 << 62, 1 << 62)) - 1
        if i < 0:
            return None
        ep_start, length, row = eps[i]
        if start - ep_start >= length:
            return None
        return row, start - ep_start, end - ep_start


def build_sidecar(annotation_dir: Path, out_dir: Path, *, media_reports=(), raw_root=None, path_map=(),
                  delivery_format: Optional[str] = None, partial_records: Optional[bool] = None,
                  bucket_map=(), source_episode_column: Optional[str] = None, allow_unmatched: bool = False,
                  record_map=None, numeric_qc: str = "required", log=print) -> dict:
    """Build a sidecar for the annotation version at ``annotation_dir`` (with BINDING.json).

    ``raw_root`` overrides the binding's raw root (deliveries without one, or a raw copy
    in another place); ``path_map`` rewrites absolute record media paths (``OLD=NEW``
    prefixes) before they are made relative to the raw root.

    Rebinding: annotations made on v2.x per-episode files can be bound to a converted raw
    version (v3 / eef-v3).  A record's v2 file names (bucket, episode); each converted
    episode is found by (``bucket_map``(its bucket), source episode), where the source
    episode is the converted episode's ``source_episode_column`` value (eef conversions
    renumber episodes) or, without it, its own episode index.  ``allow_unmatched``
    keeps building when some records have no raw episode in this version (a conversion
    still in progress); they are counted in SIDECAR.json.  ``media_reports`` mark
    episodes whose media cannot be decoded as ``media_unreadable`` whatever their
    annotation status.  ``record_map`` (``load_record_map``) binds records explicitly to raw
    episodes and frames; a mapped record never goes through media-path matching.
    ``numeric_qc="not_applicable"`` is for human video (no robot state or action): a record
    whose QC passed and only lacks numeric motion checks counts as ``ok`` (video-only QC rule).
    """
    if numeric_qc not in ("required", "not_applicable"):
        raise ValueError(f"numeric_qc must be required or not_applicable, got {numeric_qc!r}")
    media_bad = load_media_reports(media_reports)
    annotation_dir = Path(annotation_dir)
    binding = json.loads((annotation_dir / "BINDING.json").read_text())
    braw = binding.get("raw") or {}
    raw_root = Path(raw_root or braw.get("root") or binding.get("raw_video_root") or binding.get("raw_root") or "")
    if not str(raw_root) or str(raw_root) == "." or not raw_root.is_dir():
        raise ValueError(f"{annotation_dir}: no raw root (binding has none or it does not exist); pass raw_root")
    path_map = parse_path_map(path_map)
    fmt, delivery_dir = detect_delivery(annotation_dir, binding, delivery_format)
    partial = PARTIAL_RECORDS[fmt] if partial_records is None else bool(partial_records)
    annotation_version = binding.get("annotation_version", annotation_dir.name)
    t0 = time.time()
    buckets = discover_buckets(raw_root)  # "." = root bucket
    with ThreadPoolExecutor(16) as pool:
        raw = dict(zip(buckets, pool.map(lambda b: raw_episodes(raw_root / b), buckets)))
    layouts = sorted({eps.attrs["layout"] for eps in raw.values()})
    log(f"raw: {len(buckets)} buckets ({','.join(layouts)}), {sum(len(v) for v in raw.values())} episodes "
        f"({time.time() - t0:.0f}s); delivery {fmt} at {delivery_dir}")
    by_episode = {b: {int(e): i for i, e in enumerate(eps.episode_index.to_numpy())} for b, eps in raw.items()}
    index = _RawIndex(raw)
    bucket_map = parse_path_map(bucket_map)
    rebind: Dict[tuple, tuple] = {}
    if bucket_map or source_episode_column:
        def src_eps(b):
            return _source_episodes(raw_root / b, source_episode_column) if source_episode_column else None
        with ThreadPoolExecutor(16) as pool:
            sources = dict(zip(buckets, pool.map(src_eps, buckets)))
        for b, eps in raw.items():
            key_b = _remap(b, bucket_map)
            for row, ep in enumerate(eps.episode_index.to_numpy()):
                src = int(ep) if sources[b] is None else sources[b].get(int(ep))
                if src is None:
                    raise ValueError(f"{b}: episode {ep} has no {source_episode_column}")
                if (key_b, src) in rebind:
                    raise ValueError(f"source episode {key_b}:{src} maps to two converted episodes")
                rebind[(key_b, src)] = (b, row)
        log(f"rebind: {len(rebind)} converted episodes keyed by source bucket/episode")
    rebound = 0
    mapped = load_record_map(record_map) if record_map else {}
    roots = sorted({os.path.abspath(raw_root), str(raw_root.resolve())}, key=len, reverse=True)

    def under_root(p: str) -> Optional[str]:
        for r in roots:
            if p == r or p.startswith(r + "/"):
                return os.path.relpath(p, r)
        return None
    assigned: Dict[tuple, dict] = {}
    dup, unmatched, outside, redundant, n = 0, [], [], [], 0
    for rec in DELIVERY_READERS[fmt](delivery_dir):
        n += 1
        if mapped:
            m = mapped.get(rec["record_id"])
            row = by_episode.get(m["bucket"], {}).get(m["episode_index"]) if m else None
            if row is None:
                unmatched.append(rec["record_id"])
                continue
            bucket = m["bucket"]
            clip, frame = m["clip_s"], m["frame"]
            rec["to_frame"] = lambda t, clip=clip, frame=frame: float(np.interp(t, clip, frame))
            dur = (rec["end_s"] - rec["start_s"]) if rec.get("end_s") is not None else clip[-1]
            rec["record_start"] = int(round(rec["to_frame"](0.0)))
            rec["record_end"] = int(round(rec["to_frame"](dur)))
            key = (bucket, row)
            if key in assigned:
                if _same_content(assigned[key], rec):
                    redundant.append((assigned[key]["record_id"], rec["record_id"]))
                else:
                    assigned[key]["duplicate"] = True
                    dup += 1
                continue
            assigned[key] = rec
            continue
        path = _remap(str(rec["video_path"]), path_map)
        if path.startswith("/"):
            rel = under_root(path)
            if rel is None:
                outside.append(rec["record_id"])
                continue
            path = rel
        bucket, cam, chunk, file = split_video_path(path)
        bucket = bucket or "."
        if chunk == V2_FILE and (rebind or bucket not in raw or raw[bucket].attrs["layout"] != "lerobot_v2"):
            # Annotation media is a v2.x episode file; the raw version is a conversion of it.
            tgt = rebind.get((bucket, file)) if rebind else (
                (bucket, by_episode[bucket][file]) if file in by_episode.get(bucket, {}) else None)
            if tgt is None:
                unmatched.append(rec["record_id"])
                continue
            bucket, row = tgt
            length = int(raw[bucket].length.iloc[row])
            fps = raw[bucket].attrs["fps"]
            if rec["start_frame"] is not None:
                s_, e_ = rec["start_frame"], rec["end_frame"]
            elif rec.get("start_s") is not None:
                s_, e_ = int(round(rec["start_s"] * fps)), int(round(rec["end_s"] * fps))
            else:
                s_, e_ = 0, length
            rec["record_start"], rec["record_end"] = s_, e_
            rec["rebound"] = True
            rebound += 1
            key = (bucket, row)
            if key in assigned:
                if _same_content(assigned[key], rec):
                    redundant.append((assigned[key]["record_id"], rec["record_id"]))
                else:
                    assigned[key]["duplicate"] = True
                    dup += 1
                continue
            assigned[key] = rec
            continue
        if bucket not in raw:
            unmatched.append(rec["record_id"])
            continue
        fps = raw[bucket].attrs["fps"]
        start, end = rec["start_frame"], rec["end_frame"]
        whole_file = start is None and rec.get("start_s") is None
        if whole_file:
            # No interval: the record is its whole camera file, i.e. one v2.x episode.
            if chunk != V2_FILE:
                unmatched.append(rec["record_id"])
                continue
            start, end = 0, -1
        elif start is None:
            start, end = int(round(rec["start_s"] * fps)), int(round(rec["end_s"] * fps))
        hit = index.find(bucket, cam, chunk, file, start, end, partial)
        if hit is not None and whole_file:
            hit = (hit[0], 0, int(raw[bucket].length.iloc[hit[0]]))
        named_bucket = rec.get("bucket")
        if rec.get("bucket_path"):
            p = _remap(rec["bucket_path"], path_map)
            named_bucket = (under_root(p) or p) if p.startswith("/") else p
        if rec.get("episode_index") is not None:
            # The record names the episode; the camera interval must agree with it.
            named = by_episode.get(named_bucket or ".", {}).get(int(rec["episode_index"]))
            if named is None or (named_bucket or ".") != bucket:
                hit = None
            elif hit is None or hit[0] != named:
                rec["misaligned"] = True
                hit = (named, 0, int(raw[bucket].length.iloc[named]))
        if hit is None:
            unmatched.append(rec["record_id"])
            continue
        row, rec_start, rec_end = hit
        rec["record_start"], rec["record_end"] = rec_start, rec_end
        key = (bucket, row)
        if key in assigned:
            if _same_content(assigned[key], rec):
                # A second copy of the same annotation (same clip, task, windows and QC outcome).
                redundant.append((assigned[key]["record_id"], rec["record_id"]))
                continue
            assigned[key]["duplicate"] = True
            dup += 1
            continue
        assigned[key] = rec
        if n % 50000 == 0:
            log(f"records: {n} read ({time.time() - t0:.0f}s)")
    log(f"records: {n} read, {len(unmatched)} unmatched, {len(outside)} outside the raw root, {dup} duplicate, "
        f"{len(redundant)} redundant copies, {rebound} rebound from v2 files, {len(mapped)} bindings in the record map")
    if outside and not allow_unmatched:
        raise ValueError(f"{len(outside)} records point outside {raw_root} (add a path map), e.g. {outside[:3]}")
    if unmatched and not allow_unmatched:
        raise ValueError(f"{len(unmatched)} delivered records match no raw episode, e.g. {unmatched[:3]}")

    ep_rows, iv_rows, lab_rows, texts = [], [], [], set()
    for b in buckets:
        eps = raw[b]
        fps = eps.attrs["fps"]
        for row, (ep, length) in enumerate(zip(eps.episode_index.to_numpy(), eps.length.to_numpy())):
            ep, length = int(ep), int(length)
            rec = assigned.get((b, row))
            base = dict(bucket=b, episode_index=ep, length=length, fps=fps, record_id=None, qc_status=None, qc_codes="",
                        task_status=None,
                        head_status="NOT_EVALUATED", tail_status="NOT_EVALUATED", motion_start_frame=-1,
                        motion_end_frame=-1, task=None, n_subtasks=0, record_start_frame=-1, record_end_frame=-1)
            if rec is None:
                ep_rows.append(dict(base, status="media_unreadable" if (b, ep) in media_bad else "not_delivered"))
                continue
            qc = rec["qc"]
            if numeric_qc == "not_applicable" and qc["status"] == "no_numeric_qc" and qc["qc_status"] == "PASS":
                qc = dict(qc, status="ok", qc_codes="numeric_NOT_APPLICABLE_human_video")
            status = qc["status"]
            rs, re_ = int(rec["record_start"]), int(rec["record_end"])
            whole = rs == 0 and re_ == length
            if rec.get("duplicate"):
                status = "duplicate_record"
            elif (rec.get("misaligned") or ("to_frame" not in rec and rec["fps"] is not None
                                            and abs(rec["fps"] - fps) > 1e-3 * max(1.0, fps))
                  or (not whole and not partial) or rs < 0 or re_ > length + 1 or re_ <= rs):
                status = "alignment_mismatch"
            elif status == "ok" and rec.get("task_status") not in (None, "AVAILABLE"):
                status = "raw_task_only"
            re_ = min(re_, length)
            conv = rec.get("to_frame")
            if conv is not None:
                qc = _mapped_qc(qc, rec, conv, length)
                segs = sorted((s, e, t) for s, e, t in (
                    (max(0, min(length, int(round(conv(a))))), max(0, min(length, int(round(conv(b))))), (t or "").strip())
                    for a, b, t in rec["events"]) if t and e > s)
            else:
                segs = segments_to_frames(rec["events"], fps, length, offset=rs)
            task = (rec["task"] or "").strip() or None
            if task:
                texts.add(task)
            for i, (s, e, text) in enumerate(segs):
                texts.add(text)
                lab_rows.append(dict(bucket=b, episode_index=ep, seg=i, start_frame=s, end_frame=e, text=text))
            shift = rs if rec.get("qc_origin", "record") == "record" and conv is None else 0
            for kind, s, e, s_s, e_s in qc["intervals"]:
                iv_rows.append(dict(bucket=b, episode_index=ep, kind=kind, start_frame=max(0, s + shift),
                                    end_frame=min(length, e + shift), start_s=s_s, end_s=e_s))
            if (b, ep) in media_bad:
                status = "media_unreadable"
            ep_rows.append(dict(base, status=status, record_id=rec["record_id"], qc_status=qc["qc_status"],
                                qc_codes=qc["qc_codes"], task_status=rec.get("task_status"),
                                head_status=qc["head_status"], tail_status=qc["tail_status"],
                                motion_start_frame=qc["motion_start_frame"] + shift if qc["motion_start_frame"] >= 0 else -1,
                                motion_end_frame=qc["motion_end_frame"] + shift if qc["motion_end_frame"] >= 0 else -1,
                                task=task, n_subtasks=len(segs),
                                record_start_frame=-1 if whole else rs, record_end_frame=-1 if whole else re_))
    text_list = sorted(texts)
    text_id = {t: i for i, t in enumerate(text_list)}
    episodes = pd.DataFrame(ep_rows)
    episodes["task_text"] = [text_id[t] if isinstance(t, str) and t else -1 for t in episodes.pop("task")]
    labels = pd.DataFrame(lab_rows, columns=["bucket", "episode_index", "seg", "start_frame", "end_frame", "text"])
    labels["text_id"] = labels.pop("text").map(text_id).astype(np.int32)
    intervals = pd.DataFrame(iv_rows, columns=["bucket", "episode_index", "kind", "start_frame", "end_frame", "start_s", "end_s"])

    tmp = Path(str(out_dir) + ".partial")
    if Path(out_dir).exists():
        raise FileExistsError(f"{out_dir} exists; sidecars are immutable, write a new version")
    tmp.mkdir(parents=True, exist_ok=False)
    tables = {"episodes.parquet": episodes, "intervals.parquet": intervals, "labels.parquet": labels,
              "texts.parquet": pd.DataFrame({"text_id": np.arange(len(text_list), dtype=np.int32), "text": text_list})}
    for name, df in tables.items():
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp / name, compression="zstd")
    hours = (episodes.length / episodes.fps).groupby(episodes.status).sum() / 3600
    partial_rows = episodes.record_start_frame >= 0
    summary = {
        "schema": SCHEMA, "dataset": binding["dataset"], "annotation_version": annotation_version,
        "annotation_dir": str(annotation_dir), "delivery_format": fmt, "delivery_dir": str(delivery_dir),
        "annotation_binding_sha256": sha256_file(annotation_dir / "BINDING.json"),
        "raw": {**braw, "root": str(raw_root), "layouts": layouts,
                "buckets": {b: {"info_sha256": raw[b].attrs["info_sha256"], "episodes": len(raw[b]),
                                "fps": raw[b].attrs["fps"], "layout": raw[b].attrs["layout"]} for b in buckets}},
        "path_map": [f"{o}={n_}" for o, n_ in path_map], "partial_records": partial, "numeric_qc": numeric_qc,
        "record_map": {"path": str(record_map), "sha256": sha256_file(record_map), "bindings": len(mapped)}
        if record_map else None,
        "rebind": {"bucket_map": [f"{o}={n_}" for o, n_ in bucket_map], "source_episode_column": source_episode_column,
                   "records": rebound},
        "records": n, "duplicates": dup, "redundant_copies": len(redundant),
        # allow_unmatched: records whose raw is not (yet) in this raw version
        "records_without_raw": {"outside_root": len(outside), "no_episode": len(unmatched),
                                "examples": (outside + unmatched)[:10]},
        "redundant_copy_examples": [list(p) for p in redundant[:5]],
        "partial_record_episodes": int(partial_rows.sum()),
        "media_reports": {str(Path(m)): sha256_file(m) for m in media_reports or ()},
        "media_unreadable": {f"{b}/{e}": r for (b, e), r in sorted(media_bad.items())},
        "episodes_by_status": {k: int(v) for k, v in episodes.status.value_counts().items()},
        "hours_by_status": {k: round(float(v), 4) for k, v in hours.items()},
        "boundary_status": {f"head/{k}": int(v) for k, v in episodes.head_status.value_counts().items()}
        | {f"tail/{k}": int(v) for k, v in episodes.tail_status.value_counts().items()},
        "intervals_by_kind": {k: int(v) for k, v in intervals.kind.value_counts().items()},
        "qc_fail_codes": {k: int(v) for k, v in episodes.qc_codes[episodes.status == "excluded_qc_fail"]
                          .str.split(",").explode().value_counts().items() if k},
        "no_numeric_qc_reasons": {k: int(v) for k, v in episodes.qc_codes[episodes.status == "no_numeric_qc"]
                                  .value_counts().items()},
        "texts": len(text_list), "subtask_segments": len(labels),
        "rounding": "static/spike intervals rounded outward to frames; labels rounded to nearest frame",
        "tables": {name: sha256_file(tmp / name) for name in tables},
        "builder": {"module": __name__, "sha256": sha256_file(__file__)},
        "created_unix": time.time(),
    }
    (tmp / "SIDECAR.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, out_dir)
    log(json.dumps({k: summary[k] for k in ("episodes_by_status", "hours_by_status", "partial_record_episodes",
                                            "no_numeric_qc_reasons", "texts")}, ensure_ascii=False))
    return summary


# --------------------------------------------------------------------------- read


class Sidecar:
    """Read-side view with per-bucket lookups (built once per process per sidecar dir)."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "SIDECAR.json").read_text())
        if self.meta.get("schema") != SCHEMA:
            raise ValueError(f"{path}: not a {SCHEMA} sidecar")
        for name, want in self.meta["tables"].items():
            if sha256_file(self.path / name) != want:
                raise ValueError(f"{path}/{name}: sha256 changed since the sidecar was published")
        self.episodes = pd.read_parquet(self.path / "episodes.parquet")
        self.intervals = pd.read_parquet(self.path / "intervals.parquet")
        self.labels = pd.read_parquet(self.path / "labels.parquet")
        self.texts: List[str] = pd.read_parquet(self.path / "texts.parquet").text.tolist()
        self._ep = {b: g.set_index("episode_index") for b, g in self.episodes.groupby("bucket")}
        self._iv = {b: g for b, g in self.intervals.groupby("bucket")}
        self._lab = {b: g for b, g in self.labels.groupby("bucket")}

    @property
    def signature(self) -> dict:
        return {"path": str(self.path), "sidecar_sha256": sha256_file(self.path / "SIDECAR.json")}

    def bucket_episodes(self, bucket: str) -> pd.DataFrame:
        if bucket not in self._ep:
            raise KeyError(f"{self.path}: bucket {bucket!r} not in sidecar")
        return self._ep[bucket]

    def bucket_intervals(self, bucket: str) -> pd.DataFrame:
        return self._iv.get(bucket, self.intervals.iloc[:0])

    def bucket_labels(self, bucket: str) -> pd.DataFrame:
        return self._lab.get(bucket, self.labels.iloc[:0])


_LOCK = threading.Lock()


def load_sidecar(path: str) -> Sidecar:
    """One verified Sidecar per path and process (bucket readers are built from 16 threads)."""
    with _LOCK:
        return _load_sidecar(str(Path(path)))


@functools.lru_cache(maxsize=8)
def _load_sidecar(path: str) -> Sidecar:
    return Sidecar(path)
