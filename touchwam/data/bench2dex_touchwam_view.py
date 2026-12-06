#!/usr/bin/env python3
"""Publish a metadata-only TouchWAM view of the existing Bench2Dex tacmaps.

No source writes, RGB re-encoding, expanded arrays or duplicate tactile media.
The lock covers resumable audit and atomic publication. All pixels of selected
segments are read; normalization is fitted to train episodes only.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np

REGIONS = [f"{s}.{f}.tip" for s in ("right", "left")
           for f in ("thumb", "index", "middle", "ring", "pinky")]
SITES = [r.replace(".tip", "_elastomer").replace(".", "_") for r in REGIONS]
UNIFY = ["0-8", "10-12", "14-26", "28-31", "34-42", "44-46", "48-60", "62-65"]
SCHEMA = "bench2dex_touchwam_native_v2_exec_labels"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def scan(job):
    root, ep, expected, identity, cache = job
    cv2.setNumThreads(1)
    p = Path(root) / ep["source"]
    st = p.stat()
    stamp = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    assert st.st_size == ep["bytes"] == expected["bytes"], (p, "size")
    key = hashlib.sha256(ep["source"].encode()).hexdigest()[:24]
    cache = Path(cache) / (key + ".json")
    if cache.exists():
        old = json.loads(cache.read_text())
        if old.get("identity") == identity and old.get("stamp") == stamp:
            return old
        raise ValueError(f"Audit identity changed: {cache}; do not overwrite this release")
    digest = sha256(p)
    if digest != expected["sha256"]:
        raise ValueError(f"Source SHA256 differs from original publication: {p}")
    hist = np.zeros((10, 256), dtype=np.int64)
    obs_hist = np.zeros(256, dtype=np.int64)
    active = np.zeros(10, dtype=np.int64)
    maxima = np.zeros(10, dtype=np.uint8)
    stream_hashes = []
    with h5py.File(p, "r") as h:
        n = ep["raw_frames"]
        valid = np.asarray(h["frame_valid"], dtype=bool)
        steps = np.asarray(h["time/sim_step"])
        wall = np.asarray(h["time/timestamp_ns"])
        frame = np.asarray(h["time/frame_index"])
        assert len(valid) == len(steps) == len(wall) == len(frame) == n
        assert np.array_equal(frame, np.arange(n)), (p, "frame index")
        dt = float(h["meta/physics_dt"][()])
        stride = int(h["meta/step_stride"][()])
        assert np.isclose(dt * stride, 1 / 20, rtol=0, atol=1e-10)
        assert (np.diff(steps) > 0).all() and (np.diff(wall) > 0).all()
        names = [v.decode() if isinstance(v, bytes) else str(v)
                 for v in h["robot/tactile/meta/site_names"][:]]
        assert set(names) == set(SITES) and len(names) == 10
        selected = sum(b - a for a, b in ep["segments"])
        assert selected == ep["valid_frames"]
        for a, b in ep["segments"]:
            assert 0 <= a < b <= n and valid[a:b].all()
            assert (np.diff(steps[a:b]) == stride).all(), (p, "simulation clock gap")
            if "meta/homing_start_sim_step" in h:
                homing = int(h["meta/homing_start_sim_step"][()])
                assert homing < 0 or (steps[a:b] < homing).all(), (p, "homing included")
        for i, site in enumerate(SITES):
            ds = h[f"robot/tactile/tacmap/{site}"]
            assert ds.shape == (n, 240, 240) and ds.dtype == np.uint8
            sh = hashlib.sha256()
            for a, b in ep["segments"]:
                for lo in range(a, b, 32):
                    x = ds[lo:min(lo + 32, b)]
                    sh.update(x.tobytes())
                    hist[i] += np.bincount(x.reshape(-1), minlength=256)
                    active[i] += np.count_nonzero(x.reshape(len(x), -1).any(axis=1))
                    maxima[i] = max(maxima[i], x.max())
                    if ep["split"] == "train":
                        obs = np.stack([cv2.resize(v, (224, 224), interpolation=cv2.INTER_AREA) for v in x])
                        obs_hist += np.bincount(obs.reshape(-1), minlength=256)
            stream_hashes.append(sh.hexdigest())
        clock = {"physics_dt": dt, "step_stride": stride,
                 "sim_step_first": int(steps[0]), "sim_step_last": int(steps[-1]),
                 "sim_step_sha256": hashlib.sha256(steps.tobytes()).hexdigest(),
                 "timestamp_ns_sha256": hashlib.sha256(wall.tobytes()).hexdigest(),
                 "wallclock_delta_ms_min_max": [float(np.diff(wall).min()/1e6), float(np.diff(wall).max()/1e6)]}
    st2 = p.stat()
    assert (st.st_size, st.st_mtime_ns) == (st2.st_size, st2.st_mtime_ns), "Source changed during scan"
    result = {"identity": identity, "stamp": stamp, "source": ep["source"],
              "sha256": digest, "numeric_sha256": sha256(Path(root).parent / "prepared" / ep["numeric"]),
              "split": ep["split"], "task_name": ep["task_name"], "group": ep["group"],
              "raw_frames": n, "valid_frames": selected, "segments": ep["segments"],
              "clock": clock, "nonzero_sensor_frames": active.tolist(), "max_u8": maxima.tolist(),
              "native_pixel_histograms": hist.tolist(), "train_observation_histogram": obs_hist.tolist(),
              "selected_tacmap_sha256": stream_hashes}
    write_json(cache, result)
    return result


def prepare(args):
    source = Path(args.source).absolute()
    out, work = Path(args.output).absolute(), Path(args.work).absolute()
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "READY.json").exists():
            raise FileExistsError(f"Published release is immutable: {out}")
        manifest_path = source / "prepared/manifest.json"
        m = json.loads(manifest_path.read_text())
        rawhash_path = source / "raw_sha256_manifest.json"
        expected = {e["source"]: e for e in json.loads(rawhash_path.read_text())["files"]}
        assert m["schema"] == "bench2dex_eef_v1" and m["fps"] == 20
        assert m["unify_action_map"] == UNIFY and m["stats_fit_split"] == "train"
        eps = m["episodes"]
        assert len(eps) == 300 and len({e["source"] for e in eps}) == 300
        groups = {}
        for e in eps:
            assert e["split"] in ("train", "val")
            assert groups.setdefault(e["group"], e["split"]) == e["split"], "Group split leakage"
        identity = {"schema": SCHEMA, "source_manifest_sha256": sha256(manifest_path),
                    "raw_manifest_sha256": sha256(rawhash_path), "builder_sha256": sha256(__file__)}
        jobs = [(str(source / "raw"), e, expected[e["source"]], identity, str(work / "episodes")) for e in eps]
        results = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(scan, jobs):
                results[r["source"]] = r
                if len(results) % 10 == 0:
                    write_json(work / "progress.json", {"completed": len(results), "total": len(jobs)})
                    print(f"audited {len(results)}/{len(jobs)}", flush=True)
        hist = sum(np.asarray(r["train_observation_histogram"], dtype=np.int64) for r in results.values())
        count = int(hist.sum())
        levels = np.arange(256, dtype=np.float64) / 255
        mean = float(hist @ levels / count)
        std = float(np.sqrt(hist @ (levels - mean)**2 / count))
        assert std > 1e-8
        norm = {"mean": [2 * mean - 1] * 3, "std": [2 * std] * 3, "pre_scale": 2, "pre_bias": -1}
        normalization = {"source": "bench2dex_sim", "encoder": "SharpaWave", "fit_split": "train",
                         "population": "all selected train frames, all ten fingers and all 224x224 pixels; equal pixel weight",
                         "observation_resize": "opencv INTER_AREA uint8, then /255", "pixel_count": count,
                         "mean_01": mean, "std_01": std, "model_normalization": norm,
                         "histogram": hist.tolist()}
        entries = {}
        summary = {}
        for e in eps:
            r = results[e["source"]]
            entries[e["source"]] = {k: r[k] for k in ["stamp", "sha256", "numeric_sha256", "split", "task_name", "group", "raw_frames", "valid_frames", "segments", "clock", "nonzero_sensor_frames", "max_u8", "selected_tacmap_sha256"]}
            entries[e["source"]]["numeric"] = e["numeric"]
            entries[e["source"]]["prompt"] = e["prompt"]
            s = summary.setdefault(e["task_name"], {}).setdefault(e["split"], {"episodes": 0, "valid_frames": 0, "windows": 0})
            s["episodes"] += 1
            s["valid_frames"] += e["valid_frames"]
            s["windows"] += sum(max(0, b-a-32) for a,b in e["segments"])
        meta = {**identity, "codec": "tactile_intensity_v1", "storage": "existing_hdf5_no_pixel_copy",
                "source_root": str(source / "raw"), "prepared_root": str(source / "prepared"),
                "source_manifest": str(manifest_path), "action_stats_sha256": sha256(source / "prepared" / m["stats_path"]),
                "action_stats": str(source / "prepared" / m["stats_path"]), "unify_action_map": UNIFY,
                "site_names": SITES, "region_names": REGIONS, "sensor_names": ["bench2dex_sim"]*10,
                "encoder_names": ["SharpaWave"]*10, "native_hw": [240,240], "observation_hw": [224,224],
                "label_hw": [32,32], "fps": 20, "history_rows": [-3,-2,-1,0], "future_rows": list(range(2,17,2)),
                "clock": "simulation steps; timestamp_ns is recording wall clock, not the sampling clock",
                "orientation": "named HDF5 sensor maps unchanged; no extra flip/rotation",
                "observation_resize": "opencv INTER_AREA uint8 /255", "label_resize": "torch area float32 /255",
                "normalization_file": "normalization.json", "training_modality": "video_action_tactile",
                "lerobot_binding": None, "episodes": entries}
        write_json(out / "manifest.json", meta)
        write_json(out / "normalization.json", normalization)
        write_json(out / "validation.json", {"status": "passed", "episodes": len(entries), "tasks": summary,
                   "groups": len(groups), "groups_disjoint": True, "source_full_sha256_verified": True,
                   "all_selected_native_pixels_read": True, "normalization_val_frames": 0,
                   "pixel_bytes_written": 0, "rgb_action_bytes_copied": 0,
                   "full_model_training_validated": False, "lerobot_binding_validated": False})
        write_json(out / "model_data_overrides.json", {"model": {"architecture": {"tactile": {
            "fps": 20, "history": 4, "future_stride": 2, "future_frames": 8,
            "observation_encoder": {"source_to_encoder": {"bench2dex_sim": ["SharpaWave"]},
                                    "normalizations": {"bench2dex_sim": {"SharpaWave": norm}}}}}}})
        write_json(work / "progress.json", {"completed": 300, "total": 300, "status": "scanned; reader acceptance pending"})
        print(json.dumps({"output": str(out), "summary": summary, "mean": mean, "std": std}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--workers", type=int, default=8)
    prepare(parser.parse_args())
