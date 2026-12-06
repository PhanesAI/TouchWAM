"""Synthetic episode checks for the top-and-wrist UniVTAC preparation pipeline."""

import json
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pyarrow as arrow
import pyarrow.parquet as parquet
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from touchwam.data.univtac import (
    CAMERA_LAYOUT, CAMERAS, TACTILE_CAMERAS, TACTILE_REGIONS, TACTILE_SENSOR, TACTILE_ENCODER,
    EpisodeIndex, UniVTACDataset, compose_observation, build_tactile_frame, tactile_time_offsets, select_tactile_times,
)
from touchwam.data.utils.franka_kinematics import FrankaKinematics
from scripts.data.prepare_univtac import main, prepare_statistics, write_statistics
from touchwam.data.utils.normalization import apply_normalization
from touchwam.serving.model_loader import _build_normalizer


TOP_CAMERA = "observation.images.top"
WRIST_CAMERA = "observation.images.wrist_l"
SEED = 17
TRAIN_RATIO = 0.5


def _write_urdf(path: Path) -> None:
    joints = []
    axes = ("0 0 1", "0 1 0", "1 0 0")
    for number in range(1, 8):
        joints.append(
            f'<joint name="panda_joint{number}" type="revolute">'
            f'<parent link="panda_link{number - 1}"/><child link="panda_link{number}"/>'
            f'<origin xyz="0.1 0 0.02"/><axis xyz="{axes[(number - 1) % 3]}"/></joint>'
        )
    joints.append(
        '<joint name="hand_fixed" type="fixed"><parent link="panda_link7"/>'
        '<child link="panda_hand"/><origin xyz="0 0 0.107"/></joint>'
    )
    path.write_text('<robot name="synthetic_panda">' + "".join(joints) + "</robot>", encoding="utf-8")


def _frame_color(episode: int, frame: int, camera: str = TOP_CAMERA) -> np.ndarray:
    if camera == WRIST_CAMERA:
        return np.array([20 + 20 * frame, 140 - 20 * episode, 30 + 30 * episode], dtype=np.uint8)
    return np.array([40 + 45 * episode, 20 + 20 * frame, 80 + 20 * episode], dtype=np.uint8)


def _write_video(path: Path, episode: int, length: int, camera: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 64
        stream.height = 48
        stream.pix_fmt = "yuv420p"
        for frame_index in range(length):
            pixels = np.broadcast_to(_frame_color(episode, frame_index, camera), (48, 64, 3)).copy()
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _assert_multiview_frame(image: Image.Image, episode: int, frame: int) -> None:
    pixels = np.asarray(image)
    top_height = round(image.height * 2 / 3)
    half_width = image.width // 2
    np.testing.assert_allclose(pixels[:top_height].mean((0, 1)), _frame_color(episode, frame), atol=4)
    np.testing.assert_allclose(
        pixels[top_height:, half_width:].mean((0, 1)), _frame_color(episode, frame, WRIST_CAMERA), atol=4,
    )
    assert not pixels[top_height:, :half_width].any()


@pytest.fixture
def prepared_data(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    lengths = [6, 8, 5, 7]
    train_ids = set(np.random.default_rng(SEED).permutation(len(lengths))[:2].tolist())
    states, actions = {}, {}
    episodes, tasks = [], []
    global_start = 0
    for episode, length in enumerate(lengths):
        values = np.zeros((length, 8), dtype=np.float32)
        steps = np.arange(length, dtype=np.float32)
        values[:, 0] = 0.04 * episode + 0.025 * steps + (0.0 if episode in train_ids else 1.4)
        values[:, 1] = 0.15 + 0.018 * steps
        values[:, 2] = -0.12 + 0.012 * steps
        values[:, 3] = -0.4 + 0.013 * steps
        values[:, 4] = 0.1 + 0.007 * steps
        values[:, 5] = 0.3 - 0.011 * steps
        values[:, 6] = 0.2 + 0.009 * steps
        values[:, 7] = 0.01 + 0.0005 * steps
        targets = np.concatenate((values[1:], values[-1:]), axis=0)
        targets[-1, 0] += 2.0
        targets[-1, 7] = 0.039
        states[episode], actions[episode] = values, targets
        table = arrow.table(
            {
                "observation.state": arrow.array(values.tolist(), type=arrow.list_(arrow.float32(), 8)),
                "action": arrow.array(targets.tolist(), type=arrow.list_(arrow.float32(), 8)),
                "timestamp": arrow.array(steps / 10, type=arrow.float32()),
                "frame_index": arrow.array(np.arange(length), type=arrow.int64()),
                "episode_index": arrow.array([episode] * length, type=arrow.int64()),
                "index": arrow.array(np.arange(global_start, global_start + length), type=arrow.int64()),
                "task_index": arrow.array([episode] * length, type=arrow.int64()),
            }
        )
        parquet.write_table(table, root / f"data/chunk-000/episode_{episode:06d}.parquet")
        for camera in (*CAMERAS, *TACTILE_CAMERAS):
            _write_video(root / f"videos/chunk-000/{camera}/episode_{episode:06d}.mp4", episode, length, camera)
        task = f"insert the peg for episode {episode}"
        episodes.append({"episode_index": episode, "length": length, "tasks": [task]})
        tasks.append({"task_index": episode, "task": task})
        global_start += length
    info = {
        "codebase_version": "v2.1",
        "robot_type": "univtac_sim_single_arm",
        "total_episodes": len(lengths),
        "total_frames": sum(lengths),
        "total_tasks": len(tasks),
        "total_videos": 4 * len(lengths),
        "chunks_size": 1000,
        "fps": 10,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [8]},
            "action": {"dtype": "float32", "shape": [8]},
            TOP_CAMERA: {"dtype": "video", "shape": [48, 64, 3]},
            WRIST_CAMERA: {"dtype": "video", "shape": [48, 64, 3]},
            **{key: {"dtype": "video", "shape": [48, 64, 3]} for key in TACTILE_CAMERAS},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    for name, entries in (("episodes", episodes), ("tasks", tasks)):
        (root / f"meta/{name}.jsonl").write_text(
            "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
        )
    urdf_path = tmp_path / "panda.urdf"
    _write_urdf(urdf_path)
    index = EpisodeIndex(root)
    kinematics = FrankaKinematics(urdf_path)
    payload = prepare_statistics(index, kinematics, TRAIN_RATIO, SEED)
    stats_path = tmp_path / "artifacts/normalization_stats.npy"
    write_statistics(stats_path, payload)
    return SimpleNamespace(
        root=root,
        lengths=lengths,
        states=states,
        actions=actions,
        train_ids=train_ids,
        urdf_path=urdf_path,
        index=index,
        kinematics=kinematics,
        payload=payload,
        stats_path=stats_path,
    )


def _dataset(prepared, **overrides):
    options = {
        "dataset_dir": prepared.root,
        "normalization_stats_path": prepared.stats_path,
        "urdf_path": prepared.urdf_path,
        "train_ratio": TRAIN_RATIO,
        "seed": SEED,
    }
    options.update(overrides)
    return UniVTACDataset(**options)


def _normalizer(prepared, unify=True):
    config = OmegaConf.create(
        {
            "dataloader": {
                "action_mode": "eef",
                "normalize_mode": "min-max",
                "unify_action": unify,
                "unify_action_map": ["34-43"],
            }
        }
    )
    return _build_normalizer(config, str(prepared.stats_path.parent))


def test_prepare_cli_requires_tactile_and_reports_native_observation_shapes(prepared_data):
    prepared = prepared_data
    report = main(
        [
            "--data-dir", str(prepared.root),
            "--stats-path", str(prepared.stats_path),
            "--urdf-path", str(prepared.urdf_path),
            "--train-ratio", str(TRAIN_RATIO),
            "--seed", str(SEED),
        ]
    )
    assert report["canvas_size"] == [448, 384]
    assert report["action_shape"] == [32, 80]
    assert report["proprio_shape"] == [1, 80]
    assert report["video_frames"] == 9
    assert report["last_window_valid_actions"] == 1
    assert report["train_episodes"] == report["val_episodes"] == 2
    assert report["modality"] == "visuotactile"
    assert report["cameras"] == [TOP_CAMERA, WRIST_CAMERA]
    assert report["camera_layout"] == [TOP_CAMERA, "__missing_left_wrist__", WRIST_CAMERA]
    assert report["tactile_observation_shape"] == [4, 2, 3, 224, 224]
    assert report["tactile_target_shape"] == [8, 2, 3, 128, 128]
    assert report["tactile_regions"] == list(TACTILE_REGIONS)
    assert Path(report["preview"]).is_file()
    assert (prepared.stats_path.parent / "data_report.json").is_file()
    assert {path.name for path in (prepared.root / "videos/chunk-000").iterdir()} == {*CAMERAS, *TACTILE_CAMERAS}
    with Image.open(report["preview"]) as preview:
        _assert_multiview_frame(preview, int(_dataset(prepared).episodes[0]["episode_index"]), 0)


@pytest.mark.parametrize("canvas_size", [(448, 384), (224, 192)])
def test_compose_observation_uses_l_shape_and_ignores_unused_streams(canvas_size):
    frames = {
        TOP_CAMERA: Image.new("RGB", (64, 48), (120, 30, 60)),
        WRIST_CAMERA: Image.new("RGB", (48, 64), (10, 150, 90)),
        "observation.images.tactile_a": Image.new("RGB", (32, 32), (255, 255, 255)),
        "observation.images.wrist_r": Image.new("RGB", (64, 48), (255, 255, 255)),
    }
    width, height = canvas_size
    composed = compose_observation(frames, height=height, width=width)
    assert composed.size == canvas_size
    assert CAMERAS == (TOP_CAMERA, WRIST_CAMERA)
    assert CAMERA_LAYOUT == (TOP_CAMERA, "__missing_left_wrist__", WRIST_CAMERA)
    pixels = np.asarray(composed)
    top_height = round(height * 2 / 3)
    np.testing.assert_array_equal(pixels[:top_height], np.broadcast_to((120, 30, 60), pixels[:top_height].shape))
    wrist = pixels[top_height:, width // 2:]
    np.testing.assert_array_equal(wrist, np.broadcast_to((10, 150, 90), wrist.shape))
    assert not pixels[top_height:, :width // 2].any()


@pytest.mark.parametrize("missing_camera", [TOP_CAMERA, WRIST_CAMERA])
def test_compose_observation_requires_both_rgb_views(missing_camera):
    frames = {camera: Image.new("RGB", (64, 48)) for camera in (TOP_CAMERA, WRIST_CAMERA)}
    frames.pop(missing_camera)
    with pytest.raises(ValueError, match="Missing required image stream"):
        compose_observation(frames)


def test_action_alignment_has_no_second_shift_and_terminal_target_is_excluded(prepared_data):
    prepared = prepared_data
    dataset = _dataset(prepared)
    episode = int(dataset.episodes[0]["episode_index"])
    state, action, _ = dataset.index.read(dataset.episodes[0])
    assert not np.allclose(action[-1], state[-1])
    sample = dataset[0]
    count = len(state) - 1
    recovered = _normalizer(prepared).unnormalize(sample["action"].numpy())
    expected = prepared.kinematics.to_eef10(prepared.states[episode][1:])
    np.testing.assert_allclose(recovered[:count], expected, atol=2e-7)
    assert not np.allclose(expected[0, :3], prepared.kinematics.to_eef10(state[2])[0:3])
    np.testing.assert_allclose(recovered[count:], np.broadcast_to(expected[-1], (32 - count, 10)), atol=2e-7)
    assert np.all(recovered[:, 9] < 0.0)
    assert sample["action_mask"][:count, 34:44].all()
    assert not sample["action_mask"][count:].any()
    assert not sample["action_mask"][:, list(range(34)) + list(range(44, 80))].any()
    assert not sample["action"][:, list(range(34)) + list(range(44, 80))].any()


def test_padding_masks_and_video_stay_inside_each_episode(prepared_data):
    prepared = prepared_data
    dataset = _dataset(prepared)
    window_offset = 0
    for episode in dataset.episodes:
        identifier = int(episode["episode_index"])
        length = int(episode["length"])
        first = dataset[window_offset]
        terminal = dataset[window_offset + length - 2]
        np.testing.assert_array_equal(first["video_mask"].numpy(), np.arange(0, 33, 4) < length)
        np.testing.assert_array_equal(terminal["video_mask"].numpy(), [True] + [False] * 8)
        assert terminal["action_mask"].sum().item() == 10
        assert terminal["action_mask"][0, 34:44].all()
        assert not terminal["action_mask"][1:].any()
        assert terminal["proprio_mask"].shape == (1, 80)
        assert terminal["proprio_mask"][0, 34:44].all()
        assert not terminal["proprio_mask"][0, list(range(34)) + list(range(44, 80))].any()
        assert len(terminal["video"]) == 9
        assert all(image.size == (448, 384) for image in terminal["video"])
        assert terminal["first_frame_image"][0] is terminal["video"][0]
        for frame_index, image in enumerate(first["video"]):
            _assert_multiview_frame(image, identifier, min(frame_index * 4, length - 1))
        for frame_index, image in enumerate(terminal["video"]):
            _assert_multiview_frame(image, identifier, min(length - 2 + frame_index * 4, length - 1))
        _assert_multiview_frame(terminal["first_frame_image"][0], identifier, length - 2)
        expected = prepared.kinematics.to_eef10(prepared.states[identifier][-1])
        recovered = _normalizer(prepared).unnormalize(terminal["action"].numpy())
        np.testing.assert_allclose(recovered, np.broadcast_to(expected, (32, 10)), atol=2e-7)
        window_offset += length - 1
    assert len(dataset) == window_offset
    np.testing.assert_array_equal(dataset[-1]["action"].numpy(), dataset[len(dataset) - 1]["action"].numpy())
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_split_statistics_exclude_validation_outliers_and_unobserved_terminal_actions(prepared_data):
    prepared = prepared_data
    train = _dataset(prepared)
    validation = _dataset(prepared, split="val")
    train_ids = {int(episode["episode_index"]) for episode in train.episodes}
    validation_ids = {int(episode["episode_index"]) for episode in validation.episodes}
    assert train_ids == prepared.train_ids
    assert not train_ids & validation_ids
    assert train_ids | validation_ids == set(range(4))
    train_states = prepared.kinematics.to_eef10(np.concatenate([prepared.states[episode] for episode in sorted(train_ids)]))
    train_actions = prepared.kinematics.to_eef10(
        np.concatenate([prepared.actions[episode][:-1] for episode in sorted(train_ids)])
    )
    for name, values in (("eef", train_actions), ("eef_state", train_states)):
        stats = prepared.payload[name]
        np.testing.assert_allclose(stats["min"][:3], values[:, :3].min(axis=0))
        np.testing.assert_allclose(stats["max"][:3], values[:, :3].max(axis=0))
        np.testing.assert_allclose(stats["mean"][:3], values[:, :3].mean(axis=0))
        for field, expected in (("min", -1), ("max", 1), ("mean", 0), ("std", 1), ("q01", -1), ("q99", 1)):
            np.testing.assert_array_equal(stats[field][3:], np.full(7, expected))
    all_actions = prepared.kinematics.to_eef10(np.concatenate(list(prepared.actions.values())))
    assert not np.allclose(prepared.payload["eef"]["mean"][:3], all_actions[:, :3].mean(axis=0))
    validation_states = prepared.kinematics.to_eef10(
        np.concatenate([prepared.states[episode] for episode in sorted(validation_ids)])
    )
    assert np.any(validation_states[:, :3] < prepared.payload["eef_state"]["min"][:3]) or np.any(
        validation_states[:, :3] > prepared.payload["eef_state"]["max"][:3]
    )
    validation_sample = validation[0]
    assert np.isfinite(validation_sample["action"].numpy()).all()
    assert np.max(np.abs(validation_sample["action"].numpy())) <= 1


def test_deploy_normalizer_gathers_80d_and_preserves_raw_10d_contract(prepared_data):
    prepared = prepared_data
    dataset = _dataset(prepared)
    episode = int(dataset.episodes[0]["episode_index"])
    sample = dataset[0]
    physical_state = prepared.kinematics.to_eef10(prepared.states[episode][:1])
    physical_actions = prepared.kinematics.to_eef10(prepared.actions[episode][:-1])
    count = len(physical_actions)
    unified_normalizer = _normalizer(prepared)
    raw_normalizer = _normalizer(prepared, unify=False)
    np.testing.assert_allclose(unified_normalizer.normalize(physical_state), sample["proprio"].numpy(), atol=1e-7)
    np.testing.assert_allclose(raw_normalizer.normalize(physical_state), sample["proprio"].numpy()[:, 34:44], atol=1e-7)
    unified_actions = sample["action"].numpy()[:count].copy()
    unified_actions[:, list(range(34)) + list(range(44, 80))] = 1e5
    np.testing.assert_allclose(unified_normalizer.unnormalize(unified_actions), physical_actions, atol=2e-7)
    np.testing.assert_allclose(raw_normalizer.unnormalize(unified_actions[:, 34:44]), physical_actions, atol=2e-7)
    np.testing.assert_allclose(sample["action"].numpy()[:count, 37:44], physical_actions[:, 3:10], atol=1e-7)
    normalized_again = apply_normalization(physical_actions, prepared.payload["eef"], "min-max")
    np.testing.assert_allclose(normalized_again, sample["action"].numpy()[:count, 34:44], atol=1e-7)


def test_statistics_reject_different_split_seed(prepared_data):
    with pytest.raises(ValueError, match="Statistics do not match"):
        _dataset(prepared_data, seed=SEED + 1)


def test_statistics_reject_changed_source_parquet(prepared_data):
    prepared = prepared_data
    path = prepared.index.path(prepared.index.episodes[0])
    table = parquet.read_table(path)
    actions = table["action"].to_pylist()
    actions[-1][0] += 0.01
    table = table.set_column(
        table.schema.get_field_index("action"), "action", arrow.array(actions, type=arrow.list_(arrow.float32(), 8))
    )
    parquet.write_table(table, path)
    with pytest.raises(ValueError, match="Statistics do not match"):
        _dataset(prepared)


@pytest.mark.parametrize("camera", [TOP_CAMERA, WRIST_CAMERA])
def test_missing_required_video_fails_preparation_and_loading(prepared_data, camera):
    prepared = prepared_data
    episode = prepared.index.split("train", TRAIN_RATIO, SEED)[0]
    prepared.index.path(episode, camera).unlink()
    with pytest.raises(FileNotFoundError, match="Missing or empty video"):
        prepare_statistics(EpisodeIndex(prepared.root), prepared.kinematics, TRAIN_RATIO, SEED)
    with pytest.raises(FileNotFoundError, match="Missing or empty video"):
        _dataset(prepared)


@pytest.mark.parametrize("camera", [TOP_CAMERA, WRIST_CAMERA])
def test_missing_required_camera_metadata_is_rejected(prepared_data, camera):
    info_path = prepared_data.root / "meta/info.json"
    metadata = json.loads(info_path.read_text(encoding="utf-8"))
    metadata["features"].pop(camera)
    info_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required image stream in metadata"):
        EpisodeIndex(prepared_data.root)


@pytest.mark.parametrize(
    "options",
    [
        {"multiview": False},
        {"target_camera": WRIST_CAMERA},
        {"camera_layout": [TOP_CAMERA, "observation.images.tactile_a", WRIST_CAMERA]},
    ],
)
def test_dataset_rejects_configuration_mismatching_fixed_layout(prepared_data, options):
    with pytest.raises(ValueError, match="UniVTAC requires"):
        _dataset(prepared_data, **options)


def test_source_joint_action_misalignment_is_rejected(prepared_data):
    prepared = prepared_data
    episode = prepared.index.episodes[0]
    path = prepared.index.path(episode)
    table = parquet.read_table(path)
    actions = table["action"].to_pylist()
    actions[0][0] += 0.5
    table = table.set_column(
        table.schema.get_field_index("action"), "action", arrow.array(actions, type=arrow.list_(arrow.float32(), 8))
    )
    parquet.write_table(table, path)
    with pytest.raises(ValueError, match="expected action"):
        EpisodeIndex(prepared.root).read(episode)


def test_rgb_channels_remain_appearance_and_black_is_an_observation():
    images = {
        TACTILE_CAMERAS[0]: np.zeros((3, 5, 3), dtype=np.uint8),
        TACTILE_CAMERAS[1]: np.broadcast_to(np.array([255, 64, 0], dtype=np.uint8), (3, 5, 3)),
    }
    maps = build_tactile_frame(images, (4, 6))
    assert tuple(maps.shape) == (2, 3, 4, 6)
    assert not maps[0].any()
    np.testing.assert_allclose(maps[1, :, 0, 0].numpy(), [1, 64 / 255, 0])
    images[TACTILE_CAMERAS[0]] = np.zeros((3, 5), dtype=np.uint8)
    with pytest.raises(ValueError, match="uint8 RGB"):
        build_tactile_frame(images)


def test_tactile_physical_time_sampling_is_causal_and_does_not_cross_episode():
    history, future = tactile_time_offsets()
    source = np.arange(4) / 10
    hc, hv, fi, fv = select_tactile_times(
        .1, source, history, future, max_age_s=.15, future_tolerance_s=.051,
    )
    np.testing.assert_array_equal(hc, [0, 0, 0, 1])
    assert hv.all()
    assert np.all(source[hc] <= .1 + history + 1e-8)
    np.testing.assert_array_equal(fi[:2], [2, 3])
    np.testing.assert_array_equal(fv, [True, True, False, False, False, False, False, False])
    _, initial_valid, _, _ = select_tactile_times(
        0., source, history, future, max_age_s=.15, future_tolerance_s=.051,
    )
    np.testing.assert_array_equal(initial_valid, [False, False, False, True])
    _, stale_valid, _, _ = select_tactile_times(
        .1, source, history, future, max_age_s=.01, future_tolerance_s=.051,
    )
    np.testing.assert_array_equal(stale_valid, [True, False, False, True])


def test_tactile_masks_shapes_and_existing_region_collation(prepared_data):
    import torch
    from touchwam.tactile.regions import collate_regions

    dataset = _dataset(prepared_data)
    first, terminal = dataset[0], dataset[-1]
    assert dataset.training_modality == first["training_modality"] == "video_action_tactile"
    assert tuple(first["tactile_maps"].shape) == (4, 2, 3, 128, 128)
    assert tuple(first["tactile_observation_maps"].shape) == (4, 2, 3, 224, 224)
    assert not first["tactile_valid"][:3].any()
    assert first["tactile_valid"][3].all()
    assert not first["tactile_maps"][:3].any()
    assert terminal["future_tactile_valid"][0].all()
    assert not terminal["future_tactile_valid"][1:].any()
    assert not terminal["future_tactile_maps"][1:].any()
    assert terminal["tactile_query_mask"].all()
    assert torch.isnan(terminal["future_tactile_source_times_s"][1:]).all()
    batch = collate_regions(
        [first, terminal], map_size=128, history=4, future_frames=8,
        sensor_names=(TACTILE_SENSOR,), codec="tactile_rgb_v1",
        observation_map_size=224, encoder_names=(TACTILE_ENCODER,),
    )
    assert tuple(batch["tactile_observation_maps"].shape) == (2, 4, 2, 3, 224, 224)
    np.testing.assert_allclose(first["action_time_offsets_s"][:2].numpy(), [.1, .2])
    np.testing.assert_allclose(first["tactile_history_times_s"].numpy(), [-.1, -2 / 30, -1 / 30, 0])


def test_unified_touch_matches_history_at_every_future_video_row(prepared_data):
    from touchwam.data.univtac import UNIFIED_TACTILE_ENCODER
    from touchwam.tactile.regions import collate_regions

    spec = {
        "history": 4, "fps": 30, "future_stride": 4, "future_frames": 8,
        "prediction": "latent", "future_clock": "dataset", "future_target": "streaming",
        "observation_encoder": {"kind": "unified_tactile_v1", "sensors": [
            {"name": UNIFIED_TACTILE_ENCODER, "kind": "image", "input_representation": "rgb"}
        ]},
    }
    dataset = _dataset(prepared_data, tactile_spec=spec)
    episode = dataset.episodes[0]
    # One missing packet on jaw A in the causal context of the first target (row 4).
    source_valid = dataset.index.tactile_validity(episode)
    source_valid[3, 0] = False
    first = dataset.tactile_window(episode, 0)
    reference = dataset.tactile_window(episode, 4)
    future_context = first["future_tactile_observation_maps"]
    assert future_context.dtype == torch.uint8 and future_context.shape == (32, 2, 3, 224, 224)
    torch.testing.assert_close(future_context[:4], reference["tactile_observation_maps"])
    torch.testing.assert_close(first["future_tactile_context_valid"][:4], reference["tactile_valid"])
    assert first["future_tactile_context_valid"][:4, 0].tolist() == [False, False, False, True]
    assert first["future_tactile_valid"][0].all()
    assert not first["future_tactile_valid"][1:].any()
    assert not first["future_tactile_context_valid"][-4:].any()
    assert not future_context[-4:].any()
    np.testing.assert_allclose(first["future_tactile_times_s"], np.arange(4, 33, 4) / dataset.index.fps)
    assert first["tactile_encoder_names"] == [UNIFIED_TACTILE_ENCODER] * 2
    batch = collate_regions(
        [first], map_size=128, history=4, future_frames=8,
        sensor_names=[TACTILE_SENSOR], codec="tactile_rgb_v1", encoder_names=[UNIFIED_TACTILE_ENCODER],
        observation_map_size=224, future_observation=True, future_context=4,
    )
    torch.testing.assert_close(batch["future_tactile_observation_maps"][0], future_context)


@pytest.mark.parametrize("camera", TACTILE_CAMERAS)
def test_required_tactile_has_no_video_only_fallback(prepared_data, camera):
    episode = prepared_data.index.split("train", TRAIN_RATIO, SEED)[0]
    prepared_data.index.path(episode, camera).unlink()
    with pytest.raises(FileNotFoundError, match="Missing or empty video"):
        _dataset(prepared_data)
    with pytest.raises(FileNotFoundError, match="Missing or empty video"):
        prepare_statistics(EpisodeIndex(prepared_data.root), prepared_data.kinematics, TRAIN_RATIO, SEED)
    # The explicitly requested vision ablation is independent of tactile media.
    assert "tactile_maps" not in _dataset(prepared_data, modality="vision")[0]


def test_explicit_missing_tactile_packet_is_masked_without_changing_query_layout(prepared_data):
    prepared = prepared_data
    episode = prepared.index.split("train", TRAIN_RATIO, SEED)[0]
    path = prepared.index.path(episode)
    table = parquet.read_table(path)
    table = table.append_column(TACTILE_CAMERAS[0] + ".valid", arrow.array([False] + [True] * (len(table) - 1)))
    parquet.write_table(table, path)
    index = EpisodeIndex(prepared.root)
    payload = prepare_statistics(index, prepared.kinematics, TRAIN_RATIO, SEED)
    write_statistics(prepared.stats_path, payload, overwrite=True)
    sample = _dataset(prepared)[0]
    assert not sample["tactile_valid"][3, 0]
    assert sample["tactile_valid"][3, 1]
    assert not sample["tactile_maps"][3, 0].any()
    assert sample["tactile_layout_present"].all()
    assert sample["tactile_query_mask"].all()


def test_text_cache_protocol_covers_every_emitted_prompt(prepared_data):
    dataset = _dataset(prepared_data)
    sample = dataset[0]
    assert "text_embed" not in sample
    assert sample["prompt"] in dataset.encode_cache_prompts()
    signature = dataset.encode_cache_text_signature()
    assert signature["source_sha256"] == dataset.training_data_contract["source_sha256"]
    embed = torch.zeros(3, 4096, dtype=torch.bfloat16)
    dataset._text_cache = SimpleNamespace(get=lambda prompt: (embed, 3) if prompt == sample["prompt"] else None)
    cached = dataset[0]
    assert cached["text_embed"] is embed and cached["text_len"] == 3


def test_samples_collate_on_the_accelerated_uint8_path(prepared_data):
    from touchwam.training.utils.training_utils import collate_samples_with_video_uint8

    sample = _dataset(prepared_data)[0]
    collated = collate_samples_with_video_uint8([sample])[0]
    assert collated["tactile_codec"] == "tactile_rgb_v1"
    assert collated["tactile_observation_maps"].shape[:2] == (4, 2)
