"""Decode Sharpa deform 2x5 tactile mosaics into regional 32x32 intensity sidecars and 224x224 history manifests.

Higher stored gray intensity means stronger relative contact-deformation response; this is a relative
intensity without N/mm/Pa calibration. No per-frame min-max rescaling or inferred force is used.
A decoded black tile is valid zero contact; decode failure is missing data.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from touchwam.data.snapshot.sidecar import raw_episodes
from touchwam.tactile.sharpa_video_history import KEY, REGIONS, SCHEMA

VERSION = "sharpa_deform_mosaic_v1"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def split_mosaic(gray: np.ndarray, tile_size: int = 32) -> np.ndarray:
    """Split a (480, 1200) uint8 2x5 mosaic into (10, tile_size, tile_size) uint8 tiles.

    Top row left->right: left thumb..pinky; bottom row left->right: right thumb..pinky.
    """
    import cv2

    if gray.shape != (480, 1200) or gray.dtype != np.uint8:
        raise ValueError(f"Unexpected deform mosaic: {gray.shape}/{gray.dtype}")
    small = cv2.resize(gray, (5 * tile_size, 2 * tile_size), interpolation=cv2.INTER_AREA)
    return small.reshape(2, tile_size, 5, tile_size).transpose(0, 2, 1, 3).reshape(10, tile_size, tile_size)


def split_video_frame(frame, tile_size: int = 32) -> np.ndarray:
    """Decode luma directly for yuv420p/yuvj420p frames without a full-frame swscale."""
    import cv2

    if frame.format.name not in ("yuv420p", "yuvj420p"):
        return split_mosaic(frame.to_ndarray(format="gray"), tile_size=tile_size)
    if (frame.height, frame.width) != (480, 1200):
        raise ValueError(f"Unexpected video shape: {(frame.height, frame.width)}")
    y = np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(frame.height, frame.planes[0].line_size)[:, :frame.width]
    small = cv2.resize(y, (5 * tile_size, 2 * tile_size), interpolation=cv2.INTER_AREA)
    if frame.color_range != 2 and frame.format.name != "yuvj420p":
        small = np.rint(np.clip((small.astype(np.float32) - 16.0) * 255.0 / 219.0, 0.0, 255.0)).astype(np.uint8)
    return small.reshape(2, tile_size, 5, tile_size).transpose(0, 2, 1, 3).reshape(10, tile_size, tile_size)


def write_sharpa_observation_manifest(bucket_dir: str | Path, tactile_manifest: str | Path, out_path: str | Path) -> Path:
    """Write ``observation.json`` (``sharpa_deform_video_history_v1``) bound to the raw bucket and tactile manifest."""
    bucket_dir = Path(bucket_dir).resolve(strict=True)
    tactile_manifest = Path(tactile_manifest).resolve(strict=True)
    out_path = Path(out_path)
    meta = json.loads(tactile_manifest.read_text())
    videos = {}
    episodes = {}
    for ep_key, entry in meta["episodes"].items():
        vrel = entry["source_video"]
        if vrel not in videos:
            st = (bucket_dir / vrel).stat()
            videos[vrel] = {"bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
        episodes[ep_key] = {
            "video": vrel,
            "from_timestamp": float(entry["source_video_from_timestamp"]),
            "frames": int(entry["frames"]),
        }
    obs = {
        "schema": SCHEMA,
        "dataset_info_sha256": sha256_file(bucket_dir / "meta/info.json"),
        "tactile_manifest_sha256": sha256_file(tactile_manifest),
        "region_names": list(REGIONS),
        "encoder_name": "SharpaWave",
        "video_key": KEY,
        "fps": float(meta["fps"]),
        "mosaic_shape": [480, 1200],
        "tile_shape": [240, 240],
        "normalization": "pyav_gray_uint8_div_255",
        "resize": "opencv_inter_area",
        "orientation": "top_left_bottom_right_thumb_to_pinky",
        "videos": videos,
        "episodes": episodes,
    }
    _atomic_json(out_path, obs)
    return out_path


def extract_partition(path: str | Path, out: str | Path | None = None) -> dict:
    """Decode one LeRobot bucket's ``observation.images.tactile_deform`` video into regional sidecars."""
    import av
    import cv2

    cv2.setNumThreads(1)
    path = Path(path)
    troot = Path(out) if out else path / "tactile"
    troot.mkdir(parents=True, exist_ok=True)
    info_path = path / "meta/info.json"
    info = json.loads(info_path.read_text())
    info_hash = sha256_file(info_path)
    if float(info["fps"]) != 30.0 or info["features"][KEY]["shape"] != [480, 1200, 3]:
        raise ValueError(f"Incompatible source {path}")
    converter_sha = sha256_file(__file__)
    signature = hashlib.sha256((VERSION + info_hash + converter_sha).encode()).hexdigest()
    manifest = troot / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("conversion_signature") != signature:
            raise ValueError(f"Existing sidecar signature differs: {path}")
        if all((troot / e[k]).exists() for e in old["episodes"].values() for k in ("maps", "valid", "timestamps")):
            return {
                "partition": str(path),
                "status": "reused",
                "episodes": len(old["episodes"]),
                "frames": old["frames"],
                "valid_frames": old["valid_frames"],
            }
        raise ValueError(f"Published manifest has missing arrays: {path}")

    eps_df = raw_episodes(path)
    chunk_col = f"videos/{KEY}/chunk_index"
    file_col = f"videos/{KEY}/file_index"
    ts_col = f"videos/{KEY}/from_timestamp"
    if any(c not in eps_df.columns for c in (chunk_col, file_col, ts_col)):
        raise ValueError(f"{path}: episode metadata does not provide {KEY} video offsets")

    grouped: dict[str, list[tuple[int, int, int, int]]] = {}
    entries: dict[str, dict] = {}
    frame_count = 0
    valid_frames = 0
    errors: list[dict] = []

    for i in range(len(eps_df)):
        idx = int(eps_df["episode_index"].iloc[i])
        n = int(eps_df["length"].iloc[i])
        offset = float(eps_df[ts_col].iloc[i])
        chunk_idx = int(eps_df[chunk_col].iloc[i])
        file_idx = int(eps_df[file_col].iloc[i])
        start = round(offset * 30.0)
        if n < 1 or abs(start / 30.0 - offset) > 1e-4:
            raise ValueError(f"Invalid video offset for episode {idx} in {path}: {offset}")
        vrel = info["video_path"].format(video_key=KEY, chunk_index=chunk_idx, file_index=file_idx)
        grouped.setdefault(vrel, []).append((start, start + n, idx, n))
        entries[str(idx)] = {
            "maps": f"episode_{idx:06d}/maps.npy",
            "valid": f"episode_{idx:06d}/valid.npy",
            "timestamps": f"episode_{idx:06d}/timestamps.npy",
            "layout_present": [True] * 10,
            "source_video": vrel,
            "source_video_from_timestamp": offset,
            "source_episode_index": idx,
            "frames": n,
        }
        frame_count += n

    for vrel, items in sorted(grouped.items()):
        items.sort()
        video = path / vrel
        last_end = -1
        for start, end, idx, n in items:
            if start < last_end:
                raise ValueError(f"Overlapping source video episodes {vrel}")
            last_end = end
        c = av.open(str(video))
        s = c.streams.video[0]
        s.thread_count = 1
        c.seek(int(max(0.0, items[0][0] / 30.0 - 1.0) / s.time_base), stream=s)
        position = 0
        arrays = None
        previous_pts = None

        def open_episode(item):
            _, _, ep_idx, ep_len = item
            d = troot / f"episode_{ep_idx:06d}"
            d.mkdir(exist_ok=True)
            maps = np.lib.format.open_memmap(d / "maps.npy.partial", mode="w+", dtype=np.uint8, shape=(ep_len, 10, 32, 32))
            valid = np.lib.format.open_memmap(d / "valid.npy.partial", mode="w+", dtype=np.bool_, shape=(ep_len, 10))
            valid[:] = False
            return maps, valid, d

        def finish_episode(arr, item):
            nonlocal valid_frames
            maps, valid, d = arr
            _, _, _, ep_len = item
            valid_frames += int(valid.all(axis=1).sum())
            maps.flush()
            valid.flush()
            np.save(d / "timestamps.npy.partial", np.arange(ep_len, dtype=np.float64) / 30.0, allow_pickle=False)
            del maps, valid
            os.replace(d / "maps.npy.partial", d / "maps.npy")
            os.replace(d / "valid.npy.partial", d / "valid.npy")
            os.replace(d / "timestamps.npy.partial.npy", d / "timestamps.npy")

        try:
            for frame in c.decode(s):
                pts = float(frame.pts * s.time_base)
                if previous_pts is not None and pts <= previous_pts:
                    raise ValueError(f"Nonmonotonic PTS in {video}")
                previous_pts = pts
                frame_index = round(pts * 30.0)
                if abs(frame_index / 30.0 - pts) > 2e-4:
                    raise ValueError(f"Off-grid PTS in {video}: {pts}")
                while position < len(items) and frame_index >= items[position][1]:
                    if arrays is None:
                        arrays = open_episode(items[position])
                    finish_episode(arrays, items[position])
                    arrays = None
                    position += 1
                if position >= len(items):
                    break
                start, end, ep_idx, ep_len = items[position]
                if frame_index < start:
                    continue
                if arrays is None:
                    arrays = open_episode(items[position])
                row_idx = frame_index - start
                arrays[0][row_idx] = split_video_frame(frame)
                arrays[1][row_idx] = True
        except (av.error.FFmpegError, EOFError) as exc:
            errors.append({"video": vrel, "error": str(exc), "policy": "undecoded frames invalid"})
        finally:
            c.close()
        while position < len(items):
            if arrays is None:
                arrays = open_episode(items[position])
            finish_episode(arrays, items[position])
            arrays = None
            position += 1

    meta = {
        "schema": "tactile_regions_v1",
        "codec": "tactile_intensity_v1",
        "fps": 30.0,
        "dataset_info_sha256": info_hash,
        "region_names": list(REGIONS),
        "sensor_ids": [0] * 10,
        "sensor_names": ["sharpa_real"] * 10,
        "map_size": [32, 32],
        "normalization": {
            "source": "SDK uint8 deform grayscale",
            "mapping": "intensity=gray/255",
            "higher_means": "stronger relative SDK deformation response",
            "physical_units": None,
            "per_frame_rescaling": False,
        },
        "spatial_transform": {
            "mosaic_shape": [480, 1200],
            "tile_shape": [240, 240],
            "layout": "2 rows x 5 columns; top left hand, bottom right hand; thumb,index,middle,ring,little left to right",
            "rotation_degrees": 0,
            "mirror": False,
            "resampling": "area in luma plane then fixed video-range conversion",
        },
        "timing": {
            "clock": "episode relative seconds",
            "source": "source video PTS minus metadata from_timestamp",
            "resampling": "exact same 30Hz grid; no future interpolation",
            "missing": "valid=false",
        },
        "provenance": {
            "source_dataset": str(path),
            "conversion_version": VERSION,
            "converter_sha256": converter_sha,
        },
        "conversion_signature": signature,
        "frames": frame_count,
        "valid_frames": valid_frames,
        "decode_errors": errors,
        "episodes": entries,
    }
    _atomic_json(manifest, meta)
    return {
        "partition": str(path),
        "status": "complete",
        "episodes": len(eps_df),
        "frames": frame_count,
        "valid_frames": valid_frames,
        "decode_errors": errors,
    }
