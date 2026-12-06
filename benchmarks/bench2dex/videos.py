#!/usr/bin/env python3
"""Index streamed MP4s or export HDF5 images; optionally follow a running suite."""

import argparse
import errno
import fcntl
import io
import json
import os
import time
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

CAMERAS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right")


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def decode(dataset, index):
    raw = np.asarray(dataset[index])
    if raw.ndim == 1:
        if not raw.size:
            raise ValueError(f"Missing RGB frame {dataset.name}[{index}]")
        with Image.open(io.BytesIO(raw.tobytes())) as img:
            return img.convert("RGB")
    return Image.fromarray(raw[..., :3].astype(np.uint8)).convert("RGB")


def export_episode(run, result_path, *, batch_dir=None, task=None, profile=None):
    result = json.loads(result_path.read_text())
    if batch_dir is None:
        task, profile = result_path.relative_to(run).parts[:2]
        batch_dir = run / task / profile
    elif not task or not profile:
        raise ValueError("A batch directory requires its task and profile")
    outcome = "success" if result["stable_success"] else "failure"
    attempt = batch_dir / result["eval_attempt_dir"]
    sources = sorted((attempt / "recordings" / outcome).glob("*.hdf5"))
    if len(sources) != 1:
        raise ValueError(f"Expected one recording for {result_path}; found {len(sources)}")
    source = sources[0]
    output = run / "videos" / task / profile / outcome / f"episode_{result['episode_index']:06d}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    # The automatic evaluator and an optional manual exporter may meet here.
    # Serialize this episode, including the atomic MP4 + metadata publication.
    with output.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _export_episode(run, source, output, result, task, profile, outcome)


def _export_episode(run, source, output, result, task, profile, outcome):
    sidecar = output.with_suffix(".json")
    if output.exists() and sidecar.exists():
        return json.loads(sidecar.read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source) as handle:
        video = json.loads(handle["meta/video"][()]) if "meta/video" in handle else None
    if video is not None:
        return _publish_recorded_video(run, source, output, sidecar, video, result, task, profile, outcome)
    temporary = output.with_suffix(".partial.mp4")
    try:
        with h5py.File(source) as handle:
            rate = float(json.loads(handle["meta/control_rate_hz"][()]))
            stride = int(json.loads(handle["meta/camera_record_stride"][()]))
            if rate <= 0 or stride < 1:
                raise ValueError("Invalid recording frame rate")
            fps = rate / stride
            datasets = [handle[f"cameras/{cam}/rgb"] for cam in CAMERAS]
            counts = [len(ds) for ds in datasets]
            if not counts[0] or len(set(counts)) != 1:
                raise ValueError(f"Camera frame counts differ: {counts}")
            first = [decode(ds, 0) for ds in datasets]
            width = max(im.width for im in first)
            height = max(im.height for im in first)
            width += width % 2
            height += height % 2
            with imageio.get_writer(
                str(temporary), fps=fps, codec="libx264", pixelformat="yuv420p",
                macro_block_size=1, ffmpeg_log_level="error",
                output_params=["-threads", "2", "-preset", "fast", "-crf", "18", "-movflags", "+faststart"],
            ) as writer:
                for i in range(counts[0]):
                    canvas = Image.new("RGB", (width * 3, height + 24), (24, 24, 24))
                    draw = ImageDraw.Draw(canvas)
                    for j, (cam, ds) in enumerate(zip(CAMERAS, datasets)):
                        frame = first[j] if i == 0 else decode(ds, i)
                        canvas.paste(frame, (j * width, 24))
                        draw.text((j * width + 4, 6), cam.removeprefix("cam_"), fill="white")
                    writer.append_data(np.asarray(canvas))
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    entry = dict(
        task=task, profile=profile, episode_index=result["episode_index"], outcome=outcome,
        video=str(output.relative_to(run)), recording=str(source.relative_to(run)),
        camera_order=list(CAMERAS), fps=fps, frames=counts[0], duration_s=counts[0] / fps,
        width=width * 3, height=height + 24,
        robot_constraint_violation=result.get("robot_constraint_violation", False),
        note="Native recorded resolution; playback follows simulation time, not inference wall time.",
    )
    write_json(sidecar, entry)
    print(f"Exported {output}", flush=True)
    return entry


def _publish_recorded_video(run, source, output, sidecar, video, result, task, profile, outcome):
    """Index the simulator's finished MP4 without transcoding or duplicating data."""
    recorded_video = source.with_suffix(".mp4")
    if video["file"] != recorded_video.name or video["camera_order"] != list(CAMERAS):
        raise ValueError(f"Recording video identity/camera order mismatch: {source}")
    with h5py.File(source) as handle:
        count = len(handle["robot/qpos"])
        stride = int(json.loads(handle["meta/camera_record_stride"][()]))
        rate = float(json.loads(handle["meta/control_rate_hz"][()]))
    if (stride < 1 or video["frames"] <= 0 or video["frames"] != (count + stride - 1) // stride
            or not np.isclose(video["fps"], rate / stride)
            or video["first_control_step"] != 0 or video["control_step_stride"] != stride):
        raise ValueError(f"Recording video/control-step alignment mismatch: {source}")
    if not recorded_video.is_file() or recorded_video.stat().st_size != video["bytes"] or video["bytes"] <= 0:
        raise ValueError(f"Recording MP4 missing or incomplete: {recorded_video}")
    temporary = output.with_suffix(".partial.mp4")
    temporary.unlink(missing_ok=True)
    try:
        try:
            os.link(recorded_video, temporary)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            # A relative link also avoids a second copy across filesystems.
            temporary.symlink_to(os.path.relpath(recorded_video, output.parent))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    entry = dict(
        task=task, profile=profile, episode_index=result["episode_index"], outcome=outcome,
        video=str(output.relative_to(run)), recording=str(source.relative_to(run)),
        recorded_video=str(recorded_video.relative_to(run)),
        **{key: video[key] for key in ("camera_order", "fps", "frames", "duration_s", "width", "height")},
        first_control_step=0, control_step_stride=stride, image_storage="mp4_only",
        robot_constraint_violation=result.get("robot_constraint_violation", False),
        note="Directly recorded MP4; HDF5 contains states only. Playback follows simulation time.",
    )
    write_json(sidecar, entry)
    print(f"Video ready {output}", flush=True)
    return entry


def export_completed(run, *, watch=False):
    """Index streamed videos or export legacy image datasets; no GPU is used."""
    output = run / "videos"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".export.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records, errors = [], []
        for path in sorted(run.glob("*/*/episodes/*/result.json")):
            try:
                records.append(export_episode(run, path))
            except Exception as exc:
                errors.append(dict(result=str(path), error=str(exc)))
        summary_path = run / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        suite_state = summary.get("state")
        done = summary.get("complete") or suite_state in ("complete", "error", "interrupted")
        active_path = run / "active_run.json"
        if active_path.exists():
            active = json.loads(active_path.read_text())
            if not Path(f"/proc/{active['pid']}").exists():
                done = True
        state = "error" if errors else ("complete" if done or not watch else "watching")
        index = dict(
            pid=os.getpid(), state=state, exported=len(records), errors=errors,
            suite_state=suite_state, updated_at=time.time(), videos=records,
        )
        write_json(output / "index.json", index)
    return index, done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--watch", action="store_true", help="Export new completed episodes until suite finishes or stops")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    os.nice(10)
    while True:
        index, done = export_completed(run, watch=args.watch)
        if not args.watch or done:
            break
        time.sleep(20)
    if index["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
