#!/usr/bin/env python3
"""Freeze sources that have a sidecar but no training reader yet into a snapshot (CPU, no model).

    python scripts/data/build_sidecar_snapshot.py --spec <sources.json> --out ./data/datasets

``build_snapshot.py`` runs each source's native reader in build mode; sources whose reader is
still being written (new embodiments, actions not final) cannot go that way.  This freezes what
does not depend on the reader: every episode's legal spans (sidecar + span policy, exactly
``touchwam.data.snapshot.spans.episode_spans``), its task / subtask labels and the text
table, in the snapshot layout of ``touchwam/data/snapshot/store.py``.  It writes no
normalization statistics and no reader columns (data / video offsets): the result serves the
text pipeline (``derive_snapshot.py --concat-crossing``, ``build_text_cache.py --snapshot``),
and its ``reader_config`` names no reader, so a training reader refuses to load it.  Once the
readers exist, ``build_snapshot.py`` freezes the same spans with their columns and statistics;
its text cache is then built with ``--reuse`` from this one (rows copied, nothing re-encoded
while the texts are the same).

The spec (json)::

    {"window": {"num_frames": 33, "video_stride": 4, "window_stride": 1, "min_window_len": 1},
     "span_policy": {...},                      # touchwam.data.snapshot.spans keys
     "sources": {"<name>": {"sidecar": <dir>, "raw_root": <dir>}, ...}}

The window settings decide which windows exist, hence which crossing concatenations a derived
snapshot freezes; they are those of the training readers (phase 1: 33 frames, window stride 1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_source(name: str, spec: dict, window: dict, policy: dict):
    import numpy as np
    import pandas as pd

    from touchwam.data.snapshot.sidecar import load_sidecar, sha256_file
    from touchwam.data.snapshot.spans import episode_spans

    side = load_sidecar(spec["sidecar"])
    raw_root = Path(spec.get("raw_root") or side.meta["raw"]["root"])
    ml, ws = int(window["min_window_len"]), int(window["window_stride"])
    rows, labels, texts = [], [], set()
    reasons: dict = {}
    for b, eps in side.episodes.groupby("bucket", sort=True):
        iv = {ep: g for ep, g in side.bucket_intervals(b).groupby("episode_index")}
        lab = {ep: g.sort_values("start_frame") for ep, g in side.bucket_labels(b).groupby("episode_index")}
        empty = side.intervals.iloc[:0]
        for row in eps.sort_values("episode_index").itertuples(index=False):
            ep = int(row.episode_index)
            spans, reason = episode_spans(row._asdict(), iv.get(ep, empty), policy, float(row.fps))
            spans = [(s, e) for s, e in spans if e - s >= ml]
            if reason == "ok" and not spans:
                reason = "shorter_than_window"
            g = lab.get(ep)
            segs = [] if g is None else [(int(s), int(e), side.texts[int(t)]) for s, e, t in
                                         zip(g.start_frame, g.end_frame, g.text_id)]
            task = side.texts[int(row.task_text)] if int(row.task_text) >= 0 else None
            if spans and task is None and not segs:
                reason, spans = "no_text", []
            r = reasons.setdefault(reason, {"episodes": 0, "hours": 0.0})
            r["episodes"] += 1
            r["hours"] += int(row.length) / float(row.fps) / 3600
            if not spans:
                continue
            for s, e in spans:
                rows.append(dict(bucket=b, episode_index=ep, length=int(row.length), _valid_start=int(s), _valid_end=int(e)))
            texts.update([task] if task else [])
            texts.update(t for _, _, t in segs)
            labels.append((b, ep, task, segs))
    episodes = pd.DataFrame(rows, columns=["bucket", "episode_index", "length", "_valid_start", "_valid_end"])
    fps = {b: float(v["fps"]) for b, v in side.meta["raw"]["buckets"].items()}
    span = (episodes._valid_end - episodes._valid_start).to_numpy()
    windows = int(np.where(span >= ml, (span - ml) // ws + 1, 0).sum())
    legal_hours = float((span / episodes.bucket.map(fps).to_numpy()).sum() / 3600) if len(episodes) else 0.0
    buckets = sorted(episodes.bucket.unique().tolist())
    report = {
        "source": name, "reader": None, "dataset": side.meta["dataset"],
        "episodes_by_reason": {k: {"episodes": v["episodes"], "hours": round(v["hours"], 4)} for k, v in sorted(reasons.items())},
        "spans": int(len(episodes)), "episodes": int(len(labels)), "legal_hours": round(legal_hours, 4), "windows": windows,
        "subtask_segments": int(sum(len(x[3]) for x in labels)),
    }
    meta = {
        "reader": None, "dataset_type": "sidecar_only", "dataset_dir": str(raw_root), "bucket_root": str(raw_root),
        "reader_config": {"reader": None, "split": "train", **{k: int(window[k]) for k in
                          ("num_frames", "video_stride", "window_stride", "min_window_len")}},
        "span_policy": policy, "selection": {"type": "all"},
        "sidecar": {"path": str(side.path), **side.signature, "annotation_version": side.meta["annotation_version"]},
        "buckets": buckets,
        "bucket_info_sha256": {b: sha256_file(raw_root / b / "meta/info.json") for b in buckets},
        "episodes": report["episodes"], "spans": report["spans"], "legal_hours": report["legal_hours"], "windows": windows,
    }
    return dict(meta=meta, report=report, episodes=episodes, labels=labels, texts=texts, stats=None, artifact=None)


def main():
    import importlib.util

    from touchwam.data.snapshot.spans import resolve_span_policy

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() or Path(str(out) + ".partial").exists():
        raise SystemExit(f"{out} (or .partial) exists; snapshots are immutable, choose a new name")
    spec_path = Path(a.spec)
    spec = json.loads(spec_path.read_text())
    window = spec["window"]
    policy = resolve_span_policy(spec.get("span_policy"))
    bs_spec = importlib.util.spec_from_file_location("_build_snapshot", PROJECT_ROOT / "scripts/data/build_snapshot.py")
    bs = importlib.util.module_from_spec(bs_spec)
    bs_spec.loader.exec_module(bs)
    built = {}
    for name, src in spec["sources"].items():
        t0 = time.time()
        built[name] = build_source(name, src, window, policy)
        r = built[name]["report"]
        log(f"{name}: {r['episodes']} episodes, {r['legal_hours']:.1f} h, {r['windows']} windows "
            f"({time.time() - t0:.0f}s); {json.dumps(r['episodes_by_reason'], ensure_ascii=False)}")
    body = bs.write_snapshot(out, built, {"experiment": None, "overrides": [], "code": bs.code_identity(), "seed": None,
                                          "sidecar_only": {"spec": str(spec_path),
                                                           "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest()}})
    log(f"snapshot {body['snapshot_id']}: {body['texts']} texts, "
        + ", ".join(f"{n}: {s['legal_hours']:.1f} h" for n, s in body["sources"].items()))


if __name__ == "__main__":
    main()
