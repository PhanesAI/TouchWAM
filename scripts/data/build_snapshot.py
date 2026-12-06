#!/usr/bin/env python3
"""Freeze the training data of an experiment into an immutable snapshot (CPU only).

    python scripts/data/build_snapshot.py --experiment experiment/pretrain/touchwam \
        --out ./data/datasets [hydra overrides ...]

Every enabled source with ``snapshot_source`` is built by its native reader in
``snapshot_mode=build`` (raw metadata + sidecar + span policy), the source's
``selection`` is applied to whole episodes, and the resulting rows, labels,
texts and normalization statistics are written (see
``touchwam/data/snapshot/store.py`` for the layout).  Training then
loads the snapshot with ``dataloader.snapshot_dir=<out>``.

Two phases: every source is first constructed and checked (selection, reader config, mirrored
videos; ``--jobs`` sources at a time), so a reader error stops the build before any statistics
are computed; then statistics and tables are computed and each finished source is saved under
``--checkpoint-dir`` (default ``<out>.checkpoints``).  A rerun reuses the checkpoint of a source
whose resolved config, seed and reader code (the files of its reader classes and of
``touchwam/data/snapshot``) are unchanged.

The offline text cache for the snapshot is built afterwards on a GPU with
``scripts/precompute/build_text_cache.py`` (prompts = the snapshot text table).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def code_identity() -> dict:
    manifest = PROJECT_ROOT.parent / "results" / "release_manifest.json"  # <run_dir>/release + results/
    if manifest.is_file() and PROJECT_ROOT.name == "release":
        m = json.loads(manifest.read_text())
        return {"release": str(PROJECT_ROOT), "commit": m.get("commit"), "branch": m.get("branch")}
    try:
        commit = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "status", "--porcelain", "--", "touchwam",
                                              "scripts", "configs"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"worktree": str(PROJECT_ROOT), "commit": commit, "dirty": dirty}


def compose(experiment: str, overrides: list):
    from hydra import compose as hcompose, initialize_config_dir

    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        return hcompose(config_name=experiment, overrides=["dataloader.text_cache_dir=null", *overrides])


def prepare_source(name: str, cfg: dict, seed: int):
    """Construct a source in build mode, apply its selection and check what a snapshot requires (no statistics)."""
    import pandas as pd

    from touchwam.data.registry import build_dataset
    from touchwam.data.snapshot.selection import apply_selection

    cfg = dict(cfg, snapshot_mode="build", snapshot_dir=None, text_cache_dir=None)
    cfg.setdefault("seed", seed)
    t0 = time.time()
    ds = build_dataset(cfg, split="train")
    buckets = list(ds.buckets)
    log(f"{name}: {len(buckets)} buckets built in {time.time() - t0:.0f}s, {len(ds)} windows before selection")
    side = buckets[0]._sidecar
    rows = []
    for bi, b in enumerate(buckets):
        eps = b._eps_df
        legal = (eps["_valid_end"] - eps["_valid_start"]).groupby(eps["episode_index"]).agg(["sum", "count"])
        sc = side.bucket_episodes(b.snapshot_bucket)
        for ep, (frames, spans) in legal.iterrows():
            rows.append(dict(bucket=b.snapshot_bucket, bucket_pos=bi, episode_index=int(ep),
                             length=int(sc.loc[ep, "length"]), fps=float(b._fps), legal_frames=int(frames),
                             spans=int(spans), task_text=int(sc.loc[ep, "task_text"])))
    table = pd.DataFrame(rows)
    spec = cfg.get("selection") or {"type": "all"}
    keep = apply_selection(spec, table, seed=seed)
    chosen = table[keep]
    chosen_by_bucket = chosen.groupby("bucket_pos")["episode_index"].apply(set).to_dict()
    kept = []
    for bi, b in enumerate(buckets):
        wanted = chosen_by_bucket.get(bi, set())
        b._eps_df = b._eps_df[b._eps_df["episode_index"].isin(wanted)].reset_index(drop=True)
        b._rebuild_episode_arrays()
        if len(b):
            kept.append(b)
    # Per-bucket reader configs: cameras may be resolved per bucket (RoboCOIN priority lists).
    bucket_configs = {b.snapshot_bucket: b.snapshot_reader_config() for b in kept}
    shared = {json.dumps({k: v for k, v in c.items() if k != "cameras"}, sort_keys=True) for c in bucket_configs.values()}
    if len(shared) != 1:
        raise RuntimeError(f"{name}: buckets disagree on reader config beyond cameras: {shared}")
    if cfg.get("video_root"):
        # Every video a kept window can decode must exist in the mirrored tree (no silent retries).
        root = Path(cfg["video_root"])
        absent = []
        for b in kept:
            for cam in b._video_cameras():
                cc, fc = f"videos/{cam}/chunk_index", f"videos/{cam}/file_index"
                if cc not in b._eps_df.columns:
                    continue
                for chunk, file in set(zip(b._eps_df[cc].astype(int), b._eps_df[fc].astype(int))):
                    if not b._video_file_path(cam, int(chunk), int(file)).is_file():
                        absent.append(f"{b.snapshot_bucket}/{cam}/{chunk}/{file}")
        if absent:
            raise RuntimeError(f"{name}: {len(absent)} videos missing under video_root {root}, e.g. {absent[:3]}")
        log(f"{name}: every referenced video exists under {root}")
    return dict(name=name, cfg=cfg, seed=seed, ds=ds, buckets=buckets, kept=kept, side=side, table=table, spec=spec,
                keep=keep, chosen=chosen, bucket_configs=bucket_configs)


def reader_code_digest(state) -> str:
    """sha256 over the source files of the reader classes (bucket and wrapper MRO, touchwam only) and this script."""
    import inspect

    files = {Path(__file__).resolve()}
    for cls in (*type(state["kept"][0]).__mro__, *type(state["ds"]).__mro__):
        if cls.__module__.split(".")[0] == "touchwam":
            files.add(Path(inspect.getfile(cls)).resolve())
    snap = PROJECT_ROOT / "touchwam" / "data" / "snapshot"
    files.update(p.resolve() for p in snap.glob("*.py"))
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(str(f.relative_to(PROJECT_ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def finish_source(state):
    """Statistics, episode rows, labels and report of a prepared source."""
    import pandas as pd

    name, cfg, ds, buckets, kept, side = (state[k] for k in ("name", "cfg", "ds", "buckets", "kept", "side"))
    table, spec, keep, chosen, bucket_configs = (state[k] for k in ("table", "spec", "keep", "chosen", "bucket_configs"))
    t0 = time.time()
    wrapper = type(ds)(kept)
    stats = wrapper.compute_snapshot_stats() if hasattr(wrapper, "compute_snapshot_stats") else None
    log(f"{name}: statistics in {time.time() - t0:.0f}s")

    reasons = collections.defaultdict(lambda: {"episodes": 0, "hours": 0.0})
    for b in buckets:
        for reason, v in b.snapshot_build_report["by_reason"].items():
            reasons[reason]["episodes"] += v["episodes"]
            reasons[reason]["hours"] += v["frames"] / b._fps / 3600
    read_buckets = {b.snapshot_bucket for b in buckets}
    sidecar_only = sorted(set(side.episodes.bucket) - read_buckets)
    base_cols = ["episode_index", "length", "data/chunk_index", "data/file_index", "_data_row_offset", "_valid_start",
                 "_valid_end"]
    frames = []
    for b in kept:
        # Each bucket stores the columns of its own cameras (absent cameras are NaN in other rows).
        cols = base_cols + [c for cam in b._video_cameras() for c in (f"videos/{cam}/chunk_index",
                                                                       f"videos/{cam}/file_index",
                                                                       f"_video_frame_offset/{cam}")]
        missing = [c for c in cols if c not in b._eps_df.columns]
        if missing:
            raise RuntimeError(f"{name}/{b.snapshot_bucket}: episode table lacks {missing}")
        frames.append(b._eps_df[cols].assign(bucket=b.snapshot_bucket))
    episodes = pd.concat(frames, ignore_index=True)
    texts = set()
    labels = []
    for b in kept:
        sc = side.bucket_episodes(b.snapshot_bucket)
        lab = side.bucket_labels(b.snapshot_bucket)
        lab = {ep: g.sort_values("start_frame") for ep, g in lab.groupby("episode_index")}
        for ep in sorted(set(b._eps_df["episode_index"].astype(int))):
            task_id = int(sc.loc[ep, "task_text"])
            task = side.texts[task_id] if task_id >= 0 else None
            g = lab.get(ep)
            segs = [] if g is None else [(int(s), int(e), side.texts[int(t)]) for s, e, t in
                                         zip(g.start_frame, g.end_frame, g.text_id)]
            if task is None and not segs:
                raise RuntimeError(f"{name}/{b.snapshot_bucket}/{ep}: no task or subtask text")
            texts.update([task] if task else [])
            texts.update(t for _, _, t in segs)
            labels.append((b.snapshot_bucket, ep, task, segs))
    windows = sum(len(b) for b in kept)
    legal_hours = float(sum((b._eps_df["_valid_end"] - b._eps_df["_valid_start"]).sum() / b._fps for b in kept) / 3600)
    report = {
        "source": name, "reader": type(kept[0]).__name__, "buckets_read": len(buckets), "buckets_kept": len(kept),
        "buckets_in_sidecar_not_read": sidecar_only,
        "episodes_by_reason": {k: {"episodes": v["episodes"], "hours": round(v["hours"], 4)} for k, v in sorted(reasons.items())},
        "selection": {"spec": spec, "candidates": int(len(table)), "kept": int(keep.sum()),
                      "kept_legal_hours": round(float((chosen.legal_frames / chosen.fps).sum() / 3600), 4)},
        "spans": int(len(episodes)), "episodes": int(len(labels)), "legal_hours": round(legal_hours, 4), "windows": int(windows),
        "subtask_segments": int(sum(len(x[3]) for x in labels)),
    }
    meta = {
        "reader": type(kept[0]).__name__, "dataset_type": cfg["type"], "dataset_dir": str(cfg["dataset_dir"]),
        "bucket_root": str(cfg.get("bucket_root", cfg["dataset_dir"])), "reader_config": kept[0].snapshot_reader_config(),
        "bucket_reader_config": bucket_configs,
        "span_policy": kept[0]._span_policy, "selection": spec,
        "sidecar": {"path": str(side.path), **side.signature, "annotation_version": side.meta["annotation_version"]},
        "buckets": [b.snapshot_bucket for b in kept],
        "bucket_info_sha256": {b.snapshot_bucket: hashlib.sha256((b._dataset_dir / "meta/info.json").read_bytes()).hexdigest()
                               for b in kept},
        "bucket_excluded_episodes_sha256": {b.snapshot_bucket: b.snapshot_build_report["excluded_episodes_sha256"] for b in kept},
        "episodes": report["episodes"], "spans": report["spans"], "legal_hours": report["legal_hours"], "windows": windows,
    }
    artifact = getattr(type(ds), "snapshot_normalizer_artifact", None)
    return dict(meta=meta, report=report, episodes=episodes, labels=labels, texts=texts, stats=stats,
                artifact=artifact(stats) if (artifact and stats) else None)


def write_snapshot(out: Path, built: dict, cfg_meta: dict):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from touchwam.data.snapshot.sidecar import sha256_file
    from touchwam.data.snapshot.store import SCHEMA
    from touchwam.data.utils.encode_cache import digest

    texts = sorted(set().union(*(b["texts"] for b in built.values())))
    tid = {t: i for i, t in enumerate(texts)}
    tmp = Path(str(out) + ".partial")
    tmp.mkdir(parents=True)
    with pa.OSFile(str(tmp / "texts.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, pa.schema([("text", pa.string())])) as writer:
            writer.write_table(pa.table({"text": pa.array(texts, pa.string())}))
    sources = {}
    for name, b in built.items():
        d = tmp / "sources" / name
        d.mkdir(parents=True)
        pq.write_table(pa.Table.from_pandas(b["episodes"], preserve_index=False), d / "episodes.parquet", compression="zstd")
        lab = b["labels"]
        pq.write_table(pa.table({
            "bucket": pa.array([x[0] for x in lab], pa.string()),
            "episode_index": pa.array([x[1] for x in lab], pa.int64()),
            "task_text_id": pa.array([tid[x[2]] if x[2] else -1 for x in lab], pa.int64()),
            "seg_start": pa.array([[s for s, _, _ in x[3]] for x in lab], pa.list_(pa.int64())),
            "seg_end": pa.array([[e for _, e, _ in x[3]] for x in lab], pa.list_(pa.int64())),
            "seg_text": pa.array([[tid[t] for _, _, t in x[3]] for x in lab], pa.list_(pa.int64())),
        }), d / "labels.parquet", compression="zstd")
        if b["stats"] is not None:
            (d / "stats.json").write_text(json.dumps(b["stats"], indent=1) + "\n")
        if b["artifact"] is not None:
            from touchwam.data.utils.stats_io import save_stats_dict

            save_stats_dict(d / "normalization_stats.json", b["artifact"])
        (d / "REPORT.json").write_text(json.dumps(b["report"], indent=1, ensure_ascii=False) + "\n")
        sources[name] = b["meta"]
    files = {str(p.relative_to(tmp)): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    body = {"schema": SCHEMA, "name": out.name, "created_unix": time.time(), **cfg_meta, "sources": sources,
            "texts": len(texts), "texts_digest": digest(texts), "files": files}
    body["snapshot_id"] = out.name + "-" + hashlib.sha256(json.dumps(
        {"files": files, "sources": sources}, sort_keys=True).encode()).hexdigest()[:12]
    (tmp / "SNAPSHOT.json").write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    return body


def build_source(name: str, cfg: dict, seed: int):
    return finish_source(prepare_source(name, cfg, seed))


CHECKPOINT_SCHEMA = "touchwam_snapshot_source_checkpoint_v1"


def checkpoint_key(state) -> dict:
    return {"schema": CHECKPOINT_SCHEMA, "config_sha256": hashlib.sha256(json.dumps(
        state["cfg"], sort_keys=True, default=str).encode()).hexdigest(), "seed": state["seed"],
            "reader_code_sha256": reader_code_digest(state)}


def load_checkpoint(ckdir: Path, state, trust: bool):
    import pickle

    path = ckdir / f"{state['name']}.pkl"
    if not path.is_file():
        return None
    with open(path, "rb") as f:
        saved = pickle.load(f)
    key, want = saved.get("key", {}), checkpoint_key(state)
    same = key.get("schema") == want["schema"] and key.get("config_sha256") == want["config_sha256"] \
        and key.get("seed") == want["seed"]
    if not same:
        log(f"{state['name']}: checkpoint of another configuration, rebuilt")
        return None
    if key.get("reader_code_sha256") != want["reader_code_sha256"]:
        if not trust:
            log(f"{state['name']}: checkpoint built by other reader code, rebuilt (--trust-checkpoints reuses it)")
            return None
        log(f"{state['name']}: reusing a checkpoint built by other reader code (--trust-checkpoints)")
    built = saved["built"]
    built["meta"]["checkpoint"] = {"reused": True, "code": saved.get("code"), "reader_code_sha256": key.get("reader_code_sha256")}
    return built


def save_checkpoint(ckdir: Path, state, built):
    import pickle

    ckdir.mkdir(parents=True, exist_ok=True)
    path = ckdir / f"{state['name']}.pkl"
    tmp = path.with_suffix(".pkl.partial")
    with open(tmp, "wb") as f:
        pickle.dump({"key": checkpoint_key(state), "code": code_identity(), "built": built}, f, protocol=5)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4, help="sources prepared / finished at the same time (threads)")
    ap.add_argument("--checkpoint-dir", help="finished sources are saved here and reused by a rerun whose source "
                    "config, seed and reader code are unchanged (default <out>.checkpoints)")
    ap.add_argument("--trust-checkpoints", action="store_true", help="reuse checkpoints of an unchanged source "
                    "config even if the reader code changed (recorded per source in SNAPSHOT.json)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() or Path(str(out) + ".partial").exists():
        raise SystemExit(f"{out} (or .partial) exists; snapshots are immutable, choose a new name")
    from concurrent.futures import ThreadPoolExecutor

    from omegaconf import OmegaConf

    ckdir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(str(out) + ".checkpoints")
    cfg = compose(args.experiment, args.overrides)
    dl = cfg.dataloader
    seed = int(dl.get("seed", 42))
    sources = {}
    for name, src in dl.datasets.items():
        if not src.get("enabled", True) or not src.get("snapshot_source"):
            continue
        if src.snapshot_source != name:
            raise SystemExit(f"source {name}: snapshot_source must equal the mixture key ({src.snapshot_source})")
        sources[name] = OmegaConf.to_container(src, resolve=True)
    if not sources:
        raise SystemExit("no enabled source declares snapshot_source")

    # Phase 1: every source is constructed and checked before any statistics are computed, so a reader or
    # contract error stops the build within minutes.
    t0 = time.time()
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        futures = {n: pool.submit(prepare_source, n, c, seed) for n, c in sources.items()}
        states, errors = {}, {}
        for n, fut in futures.items():
            try:
                states[n] = fut.result()
            except Exception as e:  # noqa: BLE001 - collect every failing source, then stop
                errors[n] = e
    if errors:
        for n, e in errors.items():
            log(f"{n}: FAILED in preparation: {type(e).__name__}: {e}")
        raise SystemExit(f"{len(errors)} source(s) failed in preparation: {sorted(errors)}")
    log(f"all {len(states)} sources prepared and checked in {time.time() - t0:.0f}s")

    # Phase 2: statistics and tables; each finished source is checkpointed.
    def finish(n):
        built = load_checkpoint(ckdir, states[n], args.trust_checkpoints)
        if built is not None:
            log(f"{n}: reused checkpoint {ckdir / (n + '.pkl')}")
            return built
        built = finish_source(states[n])
        save_checkpoint(ckdir, states[n], built)
        return built

    built = {}
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        for n, b in zip(states, pool.map(finish, list(states))):
            built[n] = b
            log(f"{n}: {json.dumps(b['report'], ensure_ascii=False)}")
    body = write_snapshot(out, built, {"experiment": args.experiment, "overrides": args.overrides,
                                       "code": code_identity(), "seed": seed})
    log(f"snapshot {body['snapshot_id']}: {body['texts']} texts, "
        + ", ".join(f"{n}: {s['legal_hours']:.1f} h / {s['windows']} windows" for n, s in body["sources"].items()))


if __name__ == "__main__":
    main()
