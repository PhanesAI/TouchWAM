"""Unit tests for published dataset loading fixes, inline tactile stores, and Sharpa export."""
from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from touchwam.data.rwrl_eef import _table_eef20, eef20
from touchwam.data.snapshot.published import _infer_cameras_spec, published_dataset_config
from touchwam.data.snapshot.reader import _normalize_reader_config
from touchwam.data.snapshot.sidecar import raw_episodes, raw_layout
from touchwam.data.utils.lerobotv3 import DataContractError
from touchwam.tactile.array_store import POINTS_CODEC
from touchwam.tactile.inline_stores import WUJI_COLS, WUJI_REGIONS, SharpaInlineStore, WujiInlineStore
from touchwam.tactile.intensity_store import INTENSITY_CODEC, IntensityStore
from touchwam.tactile.sharpa_extract import extract_partition, write_sharpa_observation_manifest
from touchwam.tactile.sharpa_video_history import KEY as SHARPA_KEY, REGIONS as SHARPA_REGIONS


def test_rwrl_eef20_supports_2d_and_18d_validity():
    ee = np.arange(36, dtype=np.float32).reshape(2, 18)
    grip = np.array([[0.1, 0.9], [0.2, 0.8]], dtype=np.float32)
    grip_valid = np.array([[True, True], [True, False]])

    valid2 = np.array([[True, False], [True, True]])
    out2 = eef20(ee, valid2, grip, grip_valid)
    assert out2.shape == (2, 20)
    assert np.isfinite(out2[0, :10]).all()
    assert np.isnan(out2[0, 10:19]).all()
    assert np.isfinite(out2[0, 19])
    assert np.isnan(out2[1, 19])

    valid18 = np.zeros((2, 18), dtype=bool)
    valid18[0, :9] = True
    valid18[1, :] = True
    out18 = eef20(ee, valid18, grip, grip_valid)
    np.testing.assert_allclose(out2, out18, equal_nan=True)

    with pytest.raises(DataContractError):
        eef20(ee, np.ones((2, 3), dtype=bool), grip, grip_valid)

    # Also verify _table_eef20 with 18-D validity column
    table = pa.table({
        "action.ee_base": pa.array(ee.tolist()),
        "action.ee_base_valid": pa.array(valid18.tolist()),
        "action.gripper_open": pa.array(grip.tolist()),
        "action.gripper_open_valid": pa.array(grip_valid.tolist()),
    })
    out_table = _table_eef20(table, "action")
    np.testing.assert_allclose(out_table, out18, equal_nan=True)


def test_normalize_reader_config_normalizes_hand_slot_spec_path_only():
    stored = {
        "reader": "EefBaseDeltaDataset",
        "hand_slots": [
            {
                "spec": "../specs/hand_slots/sharpa_wave_20261119_v1",
                "sha256": "abc123",
                "features": {"state": "observation.state", "action": "action"},
                "buckets": None,
            }
        ],
    }
    mine = {
        "reader": "EefBaseDeltaDataset",
        "hand_slots": [
            {
                "spec": "sharpa_wave_20261119_v1",
                "sha256": "abc123",
                "features": {"state": "observation.state", "action": "action"},
                "buckets": None,
            }
        ],
    }
    assert _normalize_reader_config(stored) == _normalize_reader_config(mine)

    # Hash mismatch must still be detected
    bad = dict(mine, hand_slots=[dict(mine["hand_slots"][0], sha256="different")])
    assert _normalize_reader_config(stored) != _normalize_reader_config(bad)


def _write_sharpa_mp4(path: Path, n_frames: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = 1200
        stream.height = 480
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0", "preset": "ultrafast"}
        for t in range(n_frames):
            img = np.zeros((480, 1200, 3), dtype=np.uint8)
            for region in range(10):
                y, x = divmod(region, 5)
                val = int((20 + region * 20 + t * 2) % 250)
                img[y * 240:(y + 1) * 240, x * 240:(x + 1) * 240] = val
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = t
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _make_v3_sharpa_bucket(bucket_dir: Path, ep_lengths: list[int]) -> None:
    total = sum(ep_lengths)
    (bucket_dir / "meta").mkdir(parents=True, exist_ok=True)
    (bucket_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_episodes": len(ep_lengths),
        "total_frames": total,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            SHARPA_KEY: {"dtype": "video", "shape": [480, 1200, 3]},
        },
    }
    (bucket_dir / "meta/info.json").write_text(json.dumps(info))
    ep_idx, frame_idx, g_idx = [], [], []
    g = 0
    for e, n in enumerate(ep_lengths):
        ep_idx.extend([e] * n)
        frame_idx.extend(range(n))
        g_idx.extend(range(g, g + n))
        g += n
    pq.write_table(
        pa.table({"episode_index": ep_idx, "frame_index": frame_idx, "index": g_idx}),
        bucket_dir / "data/chunk-000/file-000.parquet",
    )
    _write_sharpa_mp4(bucket_dir / f"videos/{SHARPA_KEY}/chunk-000/file-000.mp4", n_frames=total)


def test_sharpa_inline_and_offline_export_without_meta_episodes(tmp_path: Path):
    bucket = tmp_path / "core/b0"
    _make_v3_sharpa_bucket(bucket, [20, 15])

    assert raw_layout(bucket) == "lerobot_v3"
    eps = raw_episodes(bucket)
    assert eps["episode_index"].tolist() == [0, 1]
    assert eps["length"].tolist() == [20, 15]
    assert np.allclose(eps[f"videos/{SHARPA_KEY}/from_timestamp"].to_numpy(), [0.0, 20.0 / 30.0])

    # Offline export + IntensityStore
    out_dir = tmp_path / "exported/b0"
    res = extract_partition(bucket, out_dir / "tactile")
    assert res["status"] == "complete"
    assert res["frames"] == 35
    assert res["valid_frames"] == 35
    obs_manifest = write_sharpa_observation_manifest(bucket, out_dir / "tactile/manifest.json", out_dir / "observation.json")

    offline = IntensityStore(
        out_dir / "tactile/manifest.json",
        bucket,
        size=32,
        observation_size=224,
        encoder_name="SharpaWave",
        observation_manifest=obs_manifest,
        history_times=(-0.1, 0.0),
        future_times=(0.1, 0.2),
    )
    inline = SharpaInlineStore(
        bucket,
        size=32,
        observation_size=224,
        encoder_name="SharpaWave",
        history_times=(-0.1, 0.0),
        future_times=(0.1, 0.2),
    )

    w_off = offline.window(1, 0.1)
    w_in = inline.window(1, 0.1)
    assert set(w_in.keys()) == set(w_off.keys())
    assert w_in["tactile_codec"] == INTENSITY_CODEC
    assert w_in["tactile_region_names"] == SHARPA_REGIONS
    assert w_in["tactile_maps"].shape == (2, 10, 1, 32, 32)
    assert w_in["tactile_observation_maps"].shape == (2, 10, 1, 224, 224)
    assert w_in["tactile_observation_maps"].dtype == torch.uint8
    assert torch.equal(w_in["tactile_valid"], w_off["tactile_valid"])
    assert torch.equal(w_in["future_tactile_valid"], w_off["future_tactile_valid"])
    assert torch.equal(w_in["tactile_observation_maps"], w_off["tactile_observation_maps"])
    # Luma-direct vs gray-first resize agrees within rounding (~1/255)
    assert torch.allclose(w_in["tactile_maps"], w_off["tactile_maps"], atol=0.02)


def test_wuji_inline_store_contract(tmp_path: Path):
    bucket = tmp_path / "core/job0"
    (bucket / "meta").mkdir(parents=True, exist_ok=True)
    (bucket / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    n = 30
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "total_episodes": 1,
        "total_frames": n,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {c: {"dtype": "float32" if not c.endswith(".valid") else "bool"} for c in WUJI_COLS},
    }
    (bucket / "meta/info.json").write_text(json.dumps(info))
    # Right fingertip 0 has fz = -4.0 (normal = 4.0 -> 4 / (4 + 4) = 0.5)
    right = np.zeros((n, 5, 3), dtype=np.float32)
    right[:, 0, 2] = -4.0
    left = np.zeros((n, 5, 3), dtype=np.float32)
    left[:, 1, 0] = 3.0
    left[:, 1, 2] = -4.0  # |vec| = 5.0 -> normal = 4 / 9, fx = 3 / 9
    pq.write_table(
        pa.table({
            "episode_index": [0] * n,
            "frame_index": list(range(n)),
            WUJI_COLS[0]: pa.array(right.tolist()),
            WUJI_COLS[1]: pa.array([True] * n),
            WUJI_COLS[2]: pa.array(left.tolist()),
            WUJI_COLS[3]: pa.array([True] * n),
        }),
        bucket / "data/chunk-000/file-000.parquet",
    )

    store = WujiInlineStore(bucket, size=32, history_times=(-0.1, 0.0), future_times=(0.1, 0.2))
    w = store.window(0, 0.2)
    assert w["tactile_codec"] == POINTS_CODEC
    assert w["tactile_region_names"] == WUJI_REGIONS
    assert w["tactile_encoder_names"] == ["WujiHand2"] * 10
    assert w["tactile_observation_maps"].shape == (2, 10, 6, 1, 1)
    assert w["tactile_maps"].shape == (2, 10, 1, 32, 32)
    assert w["tactile_valid"].all()
    assert np.isclose(float(w["tactile_observation_maps"][1, 0, 0, 0, 0]), 0.5, atol=1e-6)
    assert np.isclose(float(w["tactile_observation_maps"][1, 6, 0, 0, 0]), 4.0 / 9.0, atol=1e-6)
    assert np.isclose(float(w["tactile_observation_maps"][1, 6, 1, 0, 0]), 3.0 / 9.0, atol=1e-6)
    assert np.isclose(float(w["tactile_maps"][1, 0, 0, 0, 0]), 0.5, atol=1e-6)


def test_published_dataset_config_infers_cameras_and_tactile(tmp_path: Path):
    src_meta = {
        "bucket_reader_config": {
            "b1": {"cameras": ["observation.images.camera_ego_rgb", "observation.images.left_wrist_camera_rgb", "observation.images.right_wrist_camera_rgb"]},
            "b2": {"cameras": ["observation.images.camera_ego_rgb", "observation.images.right_wrist_camera_rgb"]},
        }
    }
    cams = _infer_cameras_spec(src_meta)
    assert cams == {
        "head": ["observation.images.camera_ego_rgb"],
        "left_wrist": ["observation.images.left_wrist_camera_rgb"],
        "right_wrist": ["observation.images.right_wrist_camera_rgb"],
    }

    # Build minimal published dataset directory for Wuji tactile auto-detection
    ds_root = tmp_path / "TouchWAM-WujiExample"
    (ds_root / "core/b0/meta").mkdir(parents=True)
    (ds_root / "annotations").mkdir(parents=True)
    (ds_root / "core/b0/meta/info.json").write_text(json.dumps({
        "features": {c: {"dtype": "float32"} for c in WUJI_COLS},
    }))
    (ds_root / "annotations/SNAPSHOT.json").write_text(json.dumps({
        "sources": {
            "wuji": {
                "buckets": ["b0"],
                "reader_config": {
                    "reader": "EefBaseDeltaDataset",
                    "num_frames": 33,
                    "video_stride": 4,
                    "window_stride": 1,
                    "normalize_mode": "quantile",
                    "unify": True,
                    "modality": "video_action_tactile",
                    "gripper": True,
                    "state": True,
                    "require_end_effector": True,
                    "hand_slots": [
                        {"spec": "../specs/hand_slots/wuji_v1", "sha256": "deadbeef", "features": {"state": "s", "action": "a"}, "buckets": None}
                    ],
                },
                "bucket_reader_config": {
                    "b0": {"cameras": ["observation.images.ego", "observation.images.lw", "observation.images.rw"]}
                },
            }
        }
    }))
    cfg = published_dataset_config(ds_root)
    assert cfg["type"] == "snapshot_eef_base_delta"
    assert cfg["tactile"] == {
        "store": "wuji_inline",
        "future_observations": True,
        "future_alignment": "video",
        "future_context": True,
    }
    assert cfg["hand_slots"] == [{"spec": "../specs/hand_slots/wuji_v1", "features": {"state": "s", "action": "a"}}]

    # Sharpa tactile auto-detection enables future observations/context for regional TouchWAM training
    sharpa_root = tmp_path / "TouchWAM-SharpaDex"
    (sharpa_root / "core/b0/meta").mkdir(parents=True)
    (sharpa_root / "annotations").mkdir(parents=True)
    (sharpa_root / "core/b0/meta/info.json").write_text(json.dumps({
        "features": {SHARPA_KEY: {"dtype": "video", "shape": [480, 1200, 3]}},
    }))
    (sharpa_root / "annotations/SNAPSHOT.json").write_text((ds_root / "annotations/SNAPSHOT.json").read_text())
    scfg = published_dataset_config(sharpa_root)
    assert scfg["tactile"] == {
        "store": "sharpa_inline",
        "future_observations": True,
        "future_alignment": "video",
        "future_context": True,
    }


def test_published_snapshot_registry_dispatches_via_build_dataset(monkeypatch, tmp_path: Path):
    from touchwam.data.registry import build_dataset
    from touchwam.data.snapshot import published as pub_mod

    captured: list[tuple[dict, str]] = []
    monkeypatch.setattr(pub_mod, "published_dataset_config", lambda d, **kw: {"type": "stub", "dir": str(d), **kw})
    monkeypatch.setattr("touchwam.data.registry.build_dataset", lambda cfg, split="train": captured.append((cfg, split)) or "ok")
    out = pub_mod.PublishedSnapshotDataset.from_config(
        {"type": "published_snapshot", "dataset_dir": str(tmp_path), "source": "g1", "snapshot": None, "height": 384},
        split="val",
    )
    assert out == "ok"
    assert captured == [({"type": "stub", "dir": str(tmp_path), "snapshot": None, "source": "g1", "tactile": None, "height": 384}, "val")]
    assert "published_snapshot" in build_dataset.__globals__["DATASET_REGISTRY"]
