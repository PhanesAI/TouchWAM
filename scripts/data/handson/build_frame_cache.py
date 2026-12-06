"""Build a resumable HandsOn RGB cache for HandsOn training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path
import random
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

import av
from PIL import Image
import pyarrow.parquet as pq

from touchwam.data.handson import CAMERAS, HandsOnStore, assemble_handson_layout
from touchwam.data.utils.handson_frame_cache import episode_shard, frame_cache_identity
from touchwam.data.utils.video_io import decode_video_frames


PERSONAL_ROOT = Path(os.environ.get("HANDSON_CACHE_ROOT", "./data/handson_cache"))


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2)
        temp = Path(f.name)
    temp.replace(path)


def decode_frames(container, width, height):
    stream = container.streams.video[0]
    stream.codec_context.thread_count = 1
    pts_per_frame = stream.duration / stream.frames if stream.duration and stream.frames else None
    for index, frame in enumerate(container.decode(stream)):
        if pts_per_frame and frame.pts is not None and round(frame.pts / pts_per_frame) != index:
            raise ValueError(f"Noncanonical PTS at {container.name} frame {index}")
        yield frame.to_image()


def check_pixels(path, row, source, height, width):
    last = int(row["frames"]) - 33
    starts = sorted({0, last // 2, last})
    decode_times, cached_times = [], []
    for start in starts:
        indices = list(range(start, start + 33, 4))
        begin = time.perf_counter()
        info = json.loads((source / "meta/info.json").read_text())
        decoded = [decode_video_frames(str(source / row["video_paths"][cam]), indices,
                                       *info["features"][f"observation.images.{cam}"]["shape"][:2])
                   for cam in CAMERAS]
        expected = [assemble_handson_layout(dict(zip(CAMERAS, frames)), height, width, "letterbox").tobytes()
                    for frames in zip(*decoded)]
        decode_times.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        with ZipFile(path) as shard:
            actual = [Image.frombytes("RGB", (width, height), shard.read(str(i))).tobytes() for i in indices]
        cached_times.append(time.perf_counter() - begin)
        if actual != expected:
            raise ValueError(f"Cached pixels differ in {path} window {start}")
    return decode_times, cached_times


def build_episode(row, *, source, output, height, width, validate):
    begin = time.perf_counter()
    count = int(row["frames"])
    path = episode_shard(output, row["episode_index"])
    if path.is_symlink():
        raise ValueError(f"Episode cache shard is a symlink: {path}")
    if path.exists():
        with ZipFile(path) as shard:
            if len(shard.infolist()) != count:
                raise ValueError(f"Unexpected frame count in {path}")
    else:
        frame_index = pq.read_table(source / row["data_path"], columns=["frame_index"], use_threads=False)
        if frame_index["frame_index"].to_pylist() != list(range(count)):
            raise ValueError(f"Noncontiguous frame index in {row['data_path']}")
        with tempfile.NamedTemporaryFile(dir=output, suffix=".partial", delete=False) as f:
            temp = Path(f.name)
        try:
            with ExitStack() as stack:
                containers = [stack.enter_context(av.open(str(source / row["video_paths"][cam]),
                                                          options={"hwaccel": "none"})) for cam in CAMERAS]
                shard = stack.enter_context(ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1))
                streams = [decode_frames(c, width, height) for c in containers]
                done = 0
                for done, frames in enumerate(islice(zip(*streams), count), 1):
                    rgb = assemble_handson_layout(dict(zip(CAMERAS, frames)), height, width, "letterbox")
                    shard.writestr(str(done - 1), rgb.tobytes())
                if done != count:
                    raise ValueError(f"Episode {row['episode_index']} decoded {done} frames, expected {count}")
            if validate:
                timings = check_pixels(temp, row, source, height, width)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        if validate:
            return count, path.stat().st_size, time.perf_counter() - begin, *timings
    timings = check_pixels(path, row, source, height, width) if validate else ([], [])
    return count, path.stat().st_size, time.perf_counter() - begin, *timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    store = HandsOnStore(args.source)
    rows = [r for r in store.rows if r["split"] == "train" and int(r["frames"]) >= 33]
    if len({r["episode_index"] for r in rows}) != len(rows):
        raise ValueError("Duplicate episode ID")
    height, width = 384, 320
    identity = frame_cache_identity(store.manifest_sha256, "train", height, width, CAMERAS, len(rows), image_resize_mode="letterbox")
    output = args.output.resolve()
    if not output.is_relative_to(PERSONAL_ROOT) or output == PERSONAL_ROOT:
        raise ValueError("Cache output must be inside the personal workspace")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "cache_identity.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Cache identity differs")
    else:
        write_json(manifest, identity)
    if args.sample:
        rows = random.Random(42).sample(rows, args.sample)
    build = partial(build_episode, source=store.root, output=output, height=height, width=width,
                    validate=bool(args.sample))
    begin = time.perf_counter()
    frame_count = nbytes = 0
    for_base, for_cache = [], []
    print(f"build episodes={len(rows)} workers={args.workers} sample={args.sample}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (frames, size, elapsed, base, cached) in enumerate(pool.map(build, rows), 1):
            frame_count += frames
            nbytes += size
            for_base.extend(base)
            for_cache.extend(cached)
            if args.sample or done % 50 == 0 or done == len(rows):
                print(f"episodes={done}/{len(rows)} frames={frame_count} bytes={nbytes} "
                      f"elapsed={time.perf_counter() - begin:.1f}s episode_time={elapsed:.2f}s", flush=True)
    if args.sample:
        print(f"pixels matched for {len(for_base)} windows; average MP4 {sum(for_base)/len(for_base):.4f}s, "
              f"cache {sum(for_cache)/len(for_cache):.4f}s", flush=True)
    else:
        write_json(output / "CACHE_COMPLETE.json", dict(identity=identity, frames=frame_count, bytes=nbytes))


if __name__ == "__main__":
    main()

