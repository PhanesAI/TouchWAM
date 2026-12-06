"""CPU integration: completed rollouts become playable videos and survive encoder failures."""
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

import h5py
import imageio.v2 as imageio
import numpy as np
import pytest
from PIL import Image

from benchmarks.bench2dex import batch, videos


@pytest.mark.parametrize("success", [True, False])
def test_automatic_hd_video_and_resume_without_repeating_simulation(tmp_path, monkeypatch, success):
    task = "26_canned_food_tray_line_arrangement"
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    (anchors / "one.hdf5").touch()
    (anchors / "anchors.json").write_text(json.dumps(dict(
        task=task, episode_steps=871,
        anchors=[dict(episode_index=1, file="one.hdf5", training_split="val")],
    )))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_step_1.safetensors").write_bytes(b"fixture")
    (checkpoint / "benchmark_metadata.json").write_text(json.dumps(dict(
        checkpoint_filename="checkpoint_step_1.safetensors", checkpoint_bytes=7, task_prompts={task: "place"})))
    run = tmp_path / "run"
    output = run / task / "none"
    monkeypatch.setattr(sys, "argv", ["batch", "--anchor-dir", str(anchors), "--ckpt-dir", str(checkpoint),
                                     "--output-dir", str(output), "--video-root", str(run), "--num-episodes", "1"])
    monkeypatch.setattr(batch, "wait_for_simulator_memory", lambda url, directory: None)
    monkeypatch.setenv("TOUCHWAM_VISUALIZE_EPISODES", "0")
    calls = []

    def simulate(command, env, log_path, timeout):
        calls.append(command)
        assert "--record-all" in command
        attempt = log_path.parent
        row = dict(episode_index=1, seed=102600000, stable_success=success,
                   terminated_reason="stable_success" if success else "max_steps", error=None)
        (attempt / "per_episode.jsonl").write_text(json.dumps(row) + "\n")
        (attempt / "touchwam_episode_0001.json").write_text("{}")
        recording = attempt / "recordings" / ("success" if success else "failure") / "episode_000001.hdf5"
        recording.parent.mkdir(parents=True)
        with h5py.File(recording, "w") as handle:
            meta = handle.create_group("meta")
            meta["control_rate_hz"] = json.dumps(20)
            meta["camera_record_stride"] = json.dumps(1)
            for camera, color in zip(videos.CAMERAS, ("red", "green", "blue")):
                buffer = io.BytesIO()
                Image.new("RGB", (640, 480), color).save(buffer, format="JPEG", quality=90)
                data = handle.create_dataset(f"cameras/{camera}/rgb", (4,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                for frame in range(4):
                    data[frame] = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
        return 0

    monkeypatch.setattr(batch, "run_child", simulate)
    real_writer = videos.imageio.get_writer

    def fail_encoder(*args, **kwargs):
        raise RuntimeError("encoder unavailable")

    monkeypatch.setattr(videos.imageio, "get_writer", fail_encoder)
    with pytest.raises(RuntimeError, match="encoder unavailable"):
        batch.main()
    result = output / "episodes/0001/result.json"
    assert result.is_file() and len(calls) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["completed"] == 1 and not summary["complete"] and summary["state"] == "error"
    assert not list(run.rglob("*.partial.mp4"))

    monkeypatch.setattr(videos.imageio, "get_writer", real_writer)
    batch.main()  # Repair only the missing artifact, including failed task episodes.
    assert len(calls) == 1
    video = next(run.rglob("*.mp4"))
    assert video.parent.name == ("success" if success else "failure")
    metadata = json.loads(video.with_suffix(".json").read_text())
    assert (metadata["width"], metadata["height"], metadata["fps"], metadata["frames"]) == (1920, 504, 20, 4)
    with imageio.get_reader(str(video)) as reader:
        assert reader.get_meta_data()["fps"] == 20
        assert reader.count_frames() == 4
        frame = reader.get_data(0)
        assert frame.shape == (504, 1920, 3)
        assert [int(np.argmax(frame[200, x])) for x in (320, 960, 1600)] == [0, 1, 2]

    modified = video.stat().st_mtime_ns
    batch.main()
    assert len(calls) == 1 and video.stat().st_mtime_ns == modified
    index, _ = videos.export_completed(run)
    assert index["state"] == "complete" and index["exported"] == 1 and not index["errors"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["complete"] and summary["successes"] == int(success)


@pytest.mark.parametrize("success", [True, False])
def test_streamed_video_is_indexed_without_transcoding_or_copying(tmp_path, monkeypatch, success):
    source = Path(os.environ.get("BENCH2DEX_ROOT", "/nonexistent")) / "utils/inference_recorder.py"
    if not source.is_file():
        pytest.skip("BENCH2DEX_ROOT is required")
    spec = importlib.util.spec_from_file_location("stream_recorder", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key, value in dict(DEX2BENCH_RECORD_FORMAT="mp4", DEX2BENCH_RECORD_RES="0",
                           DEX2BENCH_RECORD_STRIDE="1", DEX2BENCH_RECORD_CAMS=",".join(videos.CAMERAS)).items():
        monkeypatch.setenv(key, value)
    task = "26_canned_food_tray_line_arrangement"
    batch_dir = tmp_path / task / "none"
    attempt = batch_dir / "episodes/0001/attempt_01"
    recorder = module.InferenceRecorder(str(attempt / "recordings"), record_all=True)
    recorder.start_episode([], list(videos.CAMERAS), 1, metadata=dict(control_rate_hz=20))
    frames = {name: np.full((480, 640, 3), 100, np.uint8) for name in videos.CAMERAS}
    for step in range(3):
        recorder.record_step(np.zeros(58), np.zeros(54), {}, frames)
    hdf5 = Path(recorder.finish_episode(success))
    result = attempt.parent / "result.json"
    result.write_text(json.dumps(dict(episode_index=1, stable_success=success,
                                      eval_attempt_dir=str(attempt.relative_to(batch_dir)))))
    monkeypatch.setattr(videos.imageio, "get_writer", lambda *a, **kw: pytest.fail("Unexpected re-encoding"))
    entry = videos.export_episode(tmp_path, result)
    mp4 = tmp_path / entry["video"]
    assert os.path.samefile(mp4, hdf5.with_suffix(".mp4"))
    assert entry["image_storage"] == "mp4_only" and entry["frames"] == 3 and entry["fps"] == 20
    with h5py.File(hdf5) as handle:
        assert "cameras" not in handle
    before = mp4.stat().st_mtime_ns
    entry2 = videos.export_episode(tmp_path, result)
    assert entry2 == entry and mp4.stat().st_mtime_ns == before
    # Losing the index link is recoverable without image datasets or simulation.
    mp4.unlink()
    videos.export_episode(tmp_path, result)
    assert os.path.samefile(mp4, hdf5.with_suffix(".mp4"))
    # A missing actual video must be an error, never an empty/black substitute.
    mp4.unlink()
    hdf5.with_suffix(".mp4").unlink()
    with pytest.raises(ValueError, match="MP4 missing or incomplete"):
        videos.export_episode(tmp_path, result)
