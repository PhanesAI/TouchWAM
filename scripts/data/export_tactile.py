#!/usr/bin/env python3
"""Export the tactile streams of a raw LeRobot version as the tactile encoder reads them (CPU, read-only on raw).

    python scripts/data/export_tactile.py <family> <raw_root> <out_dir> [--workers 32]

Nothing is tokenised: the world-action model encodes tactile history and future frames online with
the frozen encoder, so this only fixes the encoder's *inputs*. Every family writes the format that an
existing reader takes, bound to the raw version by each bucket's ``meta/info.json`` sha256, with the
episode index of the raw version as key; the raw tree is never written.

  family        sensors (encoder SENSORS name)         output
  sharpa        SharpaWave 2x5 deform mosaic           <out>/<bucket>/{tactile/manifest.json,observation.json}
  humantouch    HumanTouchGlove                        tactile_pressure_arrays_v1, raw readings, scale 30
  touch_in_the_wild TouchInTheWildPad                  tactile_pressure_arrays_v1, [0,1], 12x64 -> 2 x 12x16
  hato          PsyonicAbilityTouch                    tactile_pressure_arrays_v1, raw readings, scale 2655
  let_dex       LinkerL6Pad                            tactile_pressure_arrays_v1, v / 255
  xela          XelaUSkin (T-Dex, TAVI)                tactile_pressure_arrays_v1, 3 channels, scaled
  wuji          WujiHand2                              tactile_point_arrays_v1
  hrdexdb       InspireF1 / unknown (Allegro tips)     tactile_point_arrays_v1, one directory per group

Array formats follow the unified tactile encoder (pressure/point array clips)
with one shard per raw bucket; a shard also lists the
raw ``episodes`` in row order. Normalization constants and region layouts are the encoder's
(unified tactile encoder); they must change together
with the encoder.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from touchwam.data.snapshot.sidecar import discover_buckets, raw_episodes  # noqa: E402

ENCODER = {"repo": "PHANES-AI/TouchWAM-Pretrain", "commit": "unified_tactile_v1"}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CHANNELS = 6  # encoder ELEMENT_CHANNELS: normal, along_rows, along_columns, three torques
SCALES = {  # encoder data manifests at ENCODER (a strong touch of every sensor near 0.5)
    "HumanTouchGlove": 30.0, "PsyonicAbilityTouch": 2655.0, "WujiHand2": 4.0,
    "XelaUSkin": 204.78280639648438, "InspireF1": 264.62237548828125, "unknown": 845.0,
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def soft(vectors, scale):
    """``[..., 3]`` (normal, tangential, tangential) -> same direction, size |F| / (|F| + scale) (encoder)."""
    size = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / (size + scale)


def fixed(column, shape):
    """A (nested) list column -> ``[rows, *shape]`` without per-row Python objects."""
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    while pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type) or pa.types.is_large_list(arr.type):
        arr = arr.flatten()
    return arr.to_numpy(zero_copy_only=False).reshape(len(column), *shape)


def episode_rows(bucket_dir: Path, columns):
    """(raw episode attrs, generator of (episode_index, {column: array})) with rows in frame order.

    v2.x buckets are read one episode file at a time; v3 buckets (small here) at once.  Every
    episode must have exactly frames 0..length-1.  Data rows of episodes that the raw metadata does
    not list are skipped; listed episodes without data rows are simply not yielded (callers decide).
    """
    eps = raw_episodes(bucket_dir)
    lengths = dict(zip(eps.episode_index.to_numpy().tolist(), eps.length.to_numpy().tolist()))
    v3 = eps.attrs["layout"] == "lerobot_v3"
    files = (sorted(glob.glob(str(bucket_dir / "data/*/*.parquet"))) if v3
             else sorted(glob.glob(str(bucket_dir / "data/chunk-*/episode_*.parquet"))))
    missing = [c for c in columns if c not in set(pq.read_schema(files[0]).names)]
    if missing:
        raise KeyError(f"{bucket_dir}: no columns {missing}")

    def split(table):
        order = np.lexsort((table["frame_index"].to_numpy(), table["episode_index"].to_numpy()))
        table = table.take(pa.array(order))
        ep = table["episode_index"].to_numpy()
        bounds = np.flatnonzero(np.diff(ep)) + 1
        for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(ep)]):
            e = int(ep[lo])
            if e not in lengths:
                continue
            fi = table["frame_index"].slice(lo, hi - lo).to_numpy()
            if lengths.get(e) != hi - lo or not np.array_equal(fi, np.arange(hi - lo)):
                raise ValueError(f"{bucket_dir}: episode {e} rows are not frames 0..length-1")
            yield e, {c: table[c].slice(lo, hi - lo) for c in columns}

    def gen():
        seen = set()
        groups = [files] if v3 else [[f] for f in files]
        for group in groups:
            table = pa.concat_tables([pq.read_table(f, columns=["episode_index", "frame_index", *columns]) for f in group])
            for e, cols in split(table):
                if e in seen:
                    raise ValueError(f"{bucket_dir}: episode {e} spans files")
                seen.add(e)
                yield e, cols

    return eps, gen()


def flag(col):
    return np.asarray(col.to_numpy(zero_copy_only=False)).reshape(len(col), -1)[:, 0].astype(bool)


# ------------------------------------------------------------------------------------ array families
# Each converter yields (episode_index, values, valid) per raw episode; values float16, valid uint8 [rows, regions].

def conv_humantouch(bucket_dir):
    mapping = json.loads((bucket_dir / "meta/humantouch/tactile_mapping.json").read_text())
    columns = {"left": [], "right": []}
    for side in ("right", "left"):
        for name, shape in (("palm", (15, 16)), *((f, (6, 4)) for f in FINGERS)):
            pts = sorted((p["row"], p["column"], p["sensor_id"]) for p in mapping["sensors"] if p[f"{side}_region"] == name)
            if len(pts) != shape[0] * shape[1]:
                raise ValueError(f"{bucket_dir}: {side} {name} is not a full {shape} pad")
            columns[side] += [p[2] for p in pts]
    eps, rows = episode_rows(bucket_dir, ["observation.tactile.raw_right", "observation.tactile.raw_left",
                                            "observation.tactile.valid"])
    for e, r in rows:
        right, left = fixed(r["observation.tactile.raw_right"], (460,)), fixed(r["observation.tactile.raw_left"], (460,))
        values = np.concatenate([right[:, columns["right"]], left[:, columns["left"]]], axis=1)
        valid = fixed(r["observation.tactile.valid"], (2,)).astype(bool)  # left, right
        good = np.isfinite(values).all(1)
        if (values[good] < 0).any() or (values[good] > 60000).any():
            raise ValueError(f"{bucket_dir}/{e}: readings outside the expected range")
        yield (e, values.astype(np.float16), (np.repeat(valid[:, [1, 0]], 6, axis=1) & good[:, None]).astype(np.uint8))


def conv_touch_in_the_wild(bucket_dir):
    eps, rows = episode_rows(bucket_dir, ["observation.native.camera0_tactile"])
    for e, r in rows:
        part = fixed(r["observation.native.camera0_tactile"], (12, 64)).astype(np.float32)
        good = np.isfinite(part).all((1, 2)) & (part.min((1, 2)) >= 0) & (part.max((1, 2)) <= 1)
        halves = part.reshape(len(part), 12, 2, 16, 2).mean(-1)  # columns 0-31 jaw_a, 32-63 jaw_b
        values = halves.transpose(0, 2, 1, 3).reshape(len(part), -1)
        yield (e, np.where(good[:, None], values, 0).astype(np.float16), np.repeat(good[:, None], 2, 1).astype(np.uint8))


def conv_hato(bucket_dir):
    eps, rows = episode_rows(bucket_dir, ["observation.native.touch", "observation.native.touch.valid"])
    for e, r in rows:
        touch = fixed(r["observation.native.touch"], (60,)).astype(np.float32)
        good = flag(r["observation.native.touch.valid"]) & np.isfinite(touch).all(1)
        yield (e, touch.astype(np.float16), np.repeat(good[:, None], 10, 1).astype(np.uint8))


def conv_let_dex(bucket_dir):
    cols = [f"observation.tactile.{s}{x}" for s in ("right", "left") for x in ("", ".valid")]
    eps, rows = episode_rows(bucket_dir, cols)
    for e, r in rows:
        values = np.concatenate([fixed(r[f"observation.tactile.{s}"], (360,)).astype(np.float32) / 255
                                 for s in ("right", "left")], axis=1)
        valid = np.concatenate([np.repeat(flag(r[f"observation.tactile.{s}.valid"])[:, None], 5, 1)
                                for s in ("right", "left")], axis=1)
        yield (e, values.astype(np.float16), valid.astype(np.uint8))


def conv_xela(bucket_dir):
    col = "observation.native.touch_sensor_values.sensor_values"
    eps, rows = episode_rows(bucket_dir, [col, f"{col}.valid"])
    for e, r in rows:
        values = fixed(r[col], (15, 16, 3)).astype(np.float32)
        good = flag(r[f"{col}.valid"]) & np.isfinite(values).all((1, 2, 3))
        if good.sum() < 20:
            yield e, np.zeros((len(values), 240, 3), np.float16), np.zeros((len(values), 15), np.uint8)
            continue
        rest = np.median(values[good][:20], axis=0)  # resting value: first 20 measured samples (encoder)
        moved = (values - rest).reshape(len(values), 240, 3)
        vec = np.stack((moved[..., 2].clip(min=0), moved[..., 0], moved[..., 1]), axis=-1)
        vec = np.where(good[:, None, None], soft(vec, SCALES["XelaUSkin"]), 0)
        yield (e, vec.astype(np.float16), np.repeat(good[:, None], 15, 1).astype(np.uint8))


def conv_wuji(bucket_dir):
    cols = [f"observation.native.{s}_tactile_data_fingertips{x}" for s in ("right", "left") for x in ("", ".valid")]
    eps, rows = episode_rows(bucket_dir, cols)
    for e, r in rows:
        forces = np.concatenate([fixed(r[f"observation.native.{s}_tactile_data_fingertips"], (5, 3)) for s in ("right", "left")],
                                axis=1).astype(np.float32)  # [T,10,3] fx, fy, fz; right hand first
        valid = np.concatenate([np.repeat(flag(r[f"observation.native.{s}_tactile_data_fingertips.valid"])[:, None], 5, 1)
                                for s in ("right", "left")], axis=1) & np.isfinite(forces).all(-1)
        vec = np.stack((np.maximum(-forces[..., 2], 0), forces[..., 0], forces[..., 1]), axis=-1)
        values = np.zeros((*vec.shape[:2], CHANNELS), np.float32)
        values[..., :3] = np.where(valid[..., None], soft(vec, SCALES["WujiHand2"]), 0)
        yield (e, values.astype(np.float16), valid.astype(np.uint8))


INSPIRE_KEYS = ("thumb", "index", "middle", "ring", "little", "palm_left", "palm_middle", "palm_right")


def conv_inspire_f1(bucket_dir):
    base = "observation.native.hand.right_tactile."
    cols = [f"{base}{k}_{q}{x}" for k in INSPIRE_KEYS for q in ("normal_force", "tangential_force", "tangential_direction")
            for x in ("", ".valid")]
    eps, rows = episode_rows(bucket_dir, cols)
    for e, r in rows:
        get = lambda k, q: fixed(r[f"{base}{k}_{q}"], (1,))[:, 0].astype(np.float64)  # noqa: E731
        normal = np.stack([get(k, "normal_force") for k in INSPIRE_KEYS], 1)
        tang = np.stack([get(k, "tangential_force") for k in INSPIRE_KEYS], 1)
        direc = np.stack([get(k, "tangential_direction") for k in INSPIRE_KEYS], 1)
        valid = np.stack([flag(r[f"{base}{k}_normal_force.valid"]) for k in INSPIRE_KEYS], 1)
        valid &= np.isfinite(normal) & np.isfinite(tang) & np.isfinite(direc)
        angle = np.deg2rad(direc)
        t = np.where(direc >= 0, tang, 0)
        vec = np.stack((normal.clip(min=0), t * np.cos(angle), t * np.sin(angle)), axis=-1)
        values = np.zeros((*vec.shape[:2], CHANNELS), np.float32)
        values[..., :3] = np.where(valid[..., None], soft(np.nan_to_num(vec), SCALES["InspireF1"]), 0)
        yield (e, values.astype(np.float16), valid.astype(np.uint8))


def conv_allegro_tips(bucket_dir):
    col = "observation.native.hand.tactile"
    eps, rows = episode_rows(bucket_dir, [col, f"{col}.valid"])
    for e, r in rows:
        raw = fixed(r[col], (4,)).astype(np.float64)
        valid = np.repeat(flag(r[f"{col}.valid"])[:, None], 4, 1) & np.isfinite(raw)
        if valid[:, 0].any():
            raw = np.maximum(raw - np.percentile(raw[valid[:, 0]], 5, axis=0), 0)  # resting value (encoder)
        values = np.zeros((len(raw), 4, CHANNELS), np.float32)
        values[..., 0] = np.where(valid, raw / (raw + SCALES["unknown"]), 0)
        yield (e, values.astype(np.float16), valid.astype(np.uint8))


def pads(rows, shape):
    return [dict(region=r, shape=list(shape)) for r in rows]


ARRAY_FAMILIES = {
    "humantouch": dict(convert=conv_humantouch, schema="tactile_pressure_arrays_v1", sensor="HumanTouchGlove",
                       scale=SCALES["HumanTouchGlove"], channels=1,
                       pads=[dict(region=(f"{s}.palm" if n == "palm" else f"{s}.{n}.tip"), shape=list(sh))
                             for s in ("right", "left") for n, sh in (("palm", (15, 16)), *((f, (6, 4)) for f in FINGERS))],
                       notes=dict(unit="relative response of the glove, not newton",
                                  layout="per hand palm 15x16 then thumb..pinky 6x4 from meta/humantouch/tactile_mapping.json; "
                                         "right hand first; grid as recorded")),
    "touch_in_the_wild": dict(convert=conv_touch_in_the_wild, schema="tactile_pressure_arrays_v1", sensor="TouchInTheWildPad",
                              scale=None, channels=1, pads=pads([f"right.gripper.jaw_{j}.surface" for j in "ab"], (12, 16)),
                              notes=dict(unit="scaled to [0,1] by the dataset, not newton",
                                         layout="columns 0-31 of the [12,64] array are jaw_a, 32-63 jaw_b; neighbouring columns averaged")),
    "hato": dict(convert=conv_hato, schema="tactile_pressure_arrays_v1", sensor="PsyonicAbilityTouch",
                 scale=SCALES["PsyonicAbilityTouch"], channels=1,
                 pads=pads([f"{s}.{f}.tip" for s in ("left", "right") for f in ("index", "middle", "ring", "pinky", "thumb")], (6, 1)),
                 notes=dict(unit="raw 12-bit reading, v / (v + scale), not newton",
                            layout="assumed by the encoder: left hand then right, Psyonic finger order index, middle, ring, "
                                   "little, thumb, six sensors each as a 6 x 1 strip in recorded order")),
    "let_dex": dict(convert=conv_let_dex, schema="tactile_pressure_arrays_v1", sensor="LinkerL6Pad", scale=None, channels=1,
                    pads=pads([f"{s}.{f}.tip" for s in ("right", "left") for f in FINGERS], (12, 6)),
                    notes=dict(unit="uint8 / 255, uncalibrated relative pressure",
                               layout="per hand 5 fingers thumb to little x 12 rows x 6 columns, row-major (dataset README)")),
    "xela": dict(convert=conv_xela, schema="tactile_pressure_arrays_v1", sensor="XelaUSkin", scale=None, channels=3,
                 pads=pads([f"right.thumb.{p}" for p in ("tip", "proximal", "base_thenar")]
                           + [f"right.{f}.{p}" for f in ("index", "middle", "ring") for p in ("tip", "middle", "proximal", "base")], (4, 4)),
                 notes=dict(unit="raw counts, resting value removed, F / (|F| + scale) with scale "
                                 f"{SCALES['XelaUSkin']}", rest="median of the first 20 measured rows of an episode",
                            pads="pad = finger * 4 + sensor - 1; finger 0 the thumb (assumed by the encoder)",
                            axes="normal = z, along_rows = x, along_columns = y")),
    "wuji": dict(convert=conv_wuji, schema="tactile_point_arrays_v1", sensor="WujiHand2",
                 regions=[f"{s}.{f}.tip" for s in ("right", "left") for f in FINGERS], measured=[[True] * 3 + [False] * 3] * 10,
                 notes=dict(unit="newton", scale=SCALES["WujiHand2"],
                            axes="normal = -fz (clipped at 0); along_rows = fx, along_columns = fy (direction on the finger unknown)")),
    "inspire_f1": dict(convert=conv_inspire_f1, schema="tactile_point_arrays_v1", sensor="InspireF1",
                       regions=[f"right.{f}.tip" for f in FINGERS] + ["right.palm.hypothenar", "right.palm.central", "right.palm.thenar"],
                       measured=[[True] * 3 + [False] * 3] * 8,
                       notes=dict(unit="the sensor's own", scale=SCALES["InspireF1"],
                                  axes="tangential direction in degrees from the first tangential axis",
                                  palm="palm_left, palm_middle, palm_right as hypothenar, central, thenar (assumed by the encoder)")),
    "allegro_tips": dict(convert=conv_allegro_tips, schema="tactile_point_arrays_v1", sensor="unknown",
                         regions=[f"right.{f}.tip" for f in ("index", "middle", "ring", "thumb")],
                         measured=[[True] + [False] * 5] * 4,
                         notes=dict(unit="the sensor's own", scale=SCALES["unknown"],
                                    order="the four values as index, middle, ring, thumb (assumed by the encoder)",
                                    rest="5th percentile of each channel over the episode's measured rows subtracted")),
}


def array_bucket(job):
    family, raw_root, out, bucket = job
    spec = ARRAY_FAMILIES[family]
    src = Path(raw_root) / bucket
    eps = raw_episodes(src)
    total = int(eps.length.sum())
    name = bucket.replace("/", "__")
    d = Path(out) / "shards"
    values = valid = None
    row, episodes, ends = 0, [], []
    for e, v, m in spec["convert"](src):
        if values is None:
            values = np.lib.format.open_memmap(d / f"{name}_values.partial.npy", "w+", np.float16, (total, *v.shape[1:]))
            valid = np.lib.format.open_memmap(d / f"{name}_valid.partial.npy", "w+", np.uint8, (total, *m.shape[1:]))
        values[row:row + len(v)], valid[row:row + len(v)] = v, m
        row += len(v)
        episodes.append(int(e))
        ends.append(row)
    # Episodes that the raw metadata lists but whose data rows are missing: kept, never measured.
    no_data = [int(e) for e in eps.episode_index if int(e) not in set(episodes)]
    if values is None and no_data:
        raise ValueError(f"{bucket}: no episode has data rows")
    for e in no_data:
        n = int(eps.length[eps.episode_index == e].iloc[0])
        values[row:row + n], valid[row:row + n] = 0, 0
        row += n
        episodes.append(e)
        ends.append(row)
    if row != total:
        raise ValueError(f"{bucket}: wrote {row} of {total} rows")
    valid_frames = int(np.asarray(valid).any(1).sum())
    values.flush(), valid.flush()
    del values, valid
    for kind in ("values", "valid"):
        os.replace(d / f"{name}_{kind}.partial.npy", d / f"{name}_{kind}.npy")
    np.save(d / f"{name}_ends.npy", np.asarray(ends, np.int64), allow_pickle=False)
    return dict(name=name, bucket=bucket, fps=float(eps.attrs["fps"]), info_sha256=sha256(src / "meta/info.json"),
                values=f"shards/{name}_values.npy", valid=f"shards/{name}_valid.npy", ends=f"shards/{name}_ends.npy",
                episodes=episodes, frames=row, valid_frames=valid_frames, episodes_without_data=no_data)


def export_arrays(family, raw_root, out, buckets, workers, log):
    spec = ARRAY_FAMILIES[family]
    (Path(out) / "shards").mkdir(parents=True, exist_ok=True)
    shards, errors = [], []
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(array_bucket, (family, str(raw_root), str(out), b)): b for b in buckets}
        for i, f in enumerate(concurrent.futures.as_completed(futures)):
            try:
                shards.append(f.result())
            except Exception as exc:  # noqa: BLE001
                errors.append(dict(bucket=futures[f], error=f"{type(exc).__name__}: {exc}"[:300]))
            if (i + 1) % 500 == 0:
                log(f"{family}: {i + 1}/{len(buckets)} buckets")
    shards.sort(key=lambda s: s["bucket"])
    fps = sorted({s["fps"] for s in shards})
    manifest = dict(schema=spec["schema"], sensor=spec["sensor"], fps=fps[0] if len(fps) == 1 else None,
                    shards=shards, frames=sum(s["frames"] for s in shards),
                    episodes=sum(len(s["episodes"]) for s in shards), notes=dict(spec["notes"], fps_per_shard=len(fps) > 1),
                    raw_root=str(raw_root), encoder_contract=ENCODER, export_errors=errors)
    if spec["schema"] == "tactile_pressure_arrays_v1":
        manifest.update(scale=spec["scale"], channels=spec["channels"], pads=spec["pads"])
    else:
        manifest.update(regions=spec["regions"], measured=spec["measured"])
    write_json(Path(out) / "manifest.json", manifest)
    return dict(buckets=len(shards), errors=len(errors), frames=manifest["frames"], episodes=manifest["episodes"])


# ---------------------------------------------------------------------------------- Sharpa deform
def sharpa_bucket(job):
    from touchwam.tactile.sharpa_extract import extract_partition, write_sharpa_observation_manifest

    raw_root, out, bucket = job
    src = Path(raw_root) / bucket
    tactile_dir = Path(out) / bucket / "tactile"
    res = extract_partition(src, tactile_dir)
    write_sharpa_observation_manifest(src, tactile_dir / "manifest.json", Path(out) / bucket / "observation.json")
    return dict(bucket=bucket, status=res["status"], episodes=res["episodes"], frames=res["frames"],
                valid_frames=res["valid_frames"], decode_errors=len(res.get("decode_errors") or []))


# --------------------------------------------------------------------------------------- driver
def run_buckets(fn, jobs, workers, log, label):
    results, errors = [], []
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, j): j for j in jobs}
        for i, f in enumerate(concurrent.futures.as_completed(futures)):
            try:
                results.append(f.result())
            except Exception as exc:  # noqa: BLE001
                errors.append(dict(bucket=futures[f][2], error=f"{type(exc).__name__}: {exc}"[:300]))
            if (i + 1) % 200 == 0:
                log(f"{label}: {i + 1}/{len(jobs)} buckets")
    return sorted(results, key=lambda r: r["bucket"]), errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("family", choices=["sharpa", "hrdexdb", *ARRAY_FAMILIES])
    ap.add_argument("raw_root")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, help="first N buckets only (trial)")
    a = ap.parse_args()
    raw_root, out = Path(a.raw_root), Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; tactile exports are written once")
    out.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)  # noqa: E731
    buckets = discover_buckets(raw_root)[: a.limit]
    t0 = time.time()
    index = dict(schema="touchwam_tactile_export_v1", family=a.family, raw_root=str(raw_root), encoder_contract=ENCODER,
                 exporter=dict(path="scripts/data/export_tactile.py", sha256=sha256(__file__)))
    if a.family == "sharpa":
        res, err = run_buckets(sharpa_bucket, [(str(raw_root), str(out), b) for b in buckets], a.workers, log, "sharpa")
        index.update(form="tactile_regions_v1", buckets=res, errors=err)
    elif a.family == "hrdexdb":
        groups = {}
        for b in buckets:
            gid = json.loads((raw_root / b / "provenance/episode-000000.json").read_text())["id"].split("/")[0]
            groups.setdefault(gid, []).append(b)
        res = {}
        for gid, family in (("inspire_f1", "inspire_f1"), ("allegro_v5", "allegro_tips")):
            res[gid] = export_arrays(family, raw_root, out / gid, groups.get(gid, []), a.workers, log)
        index.update(form="encoder arrays per group", groups=res,
                     not_exported={g: dict(buckets=len(v), reason="no encoder input for this sensor")
                                   for g, v in groups.items() if g not in ("inspire_f1", "allegro_v5")})
        err = []
    else:
        res = export_arrays(a.family, raw_root, out, buckets, a.workers, log)
        index.update(form=ARRAY_FAMILIES[a.family]["schema"], summary=res)
        err = json.loads((out / "manifest.json").read_text())["export_errors"]
    index.update(elapsed_seconds=round(time.time() - t0, 1), created_unix=time.time())
    write_json(out / "INDEX.json", index)
    log(f"{a.family}: {len(buckets)} buckets, {len(err)} errors, {time.time() - t0:.0f}s")
    if err:
        log(f"first errors: {err[:3]}")


if __name__ == "__main__":
    main()
