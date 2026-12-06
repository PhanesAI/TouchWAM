"""Compare the training reader and live adapter on identical decoded episodes.

These checks exercise both public paths, including saved state/action statistics,
without loading model weights or treating the dataset clock as simulator time.
"""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from touchwam.data.univtac import CAMERAS, TACTILE_CAMERAS, TACTILE_SENSOR
from benchmarks.univtac.policy import UniVTACObservationAdapter
from tests.test_univtac_dataset import (
    WRIST_CAMERA, _dataset, _normalizer, _write_video, prepared_data,
)
from touchwam.data.utils.video_io import decode_video_frames
from touchwam.serving.policy import TouchWAMPolicy
from touchwam.tactile.regions import RGB_CODEC, collate_regions
from touchwam.tactile.registry import REGION_NAMES


@pytest.mark.parametrize("streaming", [False, True])
def test_live_inputs_equal_training_inputs_for_same_episode_frames(prepared_data, streaming):
    prepared = prepared_data
    # Distinct fingertip appearances catch accidental A/B swaps, as well as
    # camera, channel and padding changes. Use the same compressed frames on
    # both paths so codec loss is not confused with preprocessing differences.
    for episode in prepared.index.episodes:
        _write_video(
            prepared.index.path(episode, TACTILE_CAMERAS[1]),
            int(episode["episode_index"]), int(episode["length"]), WRIST_CAMERA,
        )
    spec = {
        "history": 4, "future_frames": 8, "future_stride": 3, "fps": 30,
        "rgb_enabled": True, "rgb_map_size": 16,
        "region_names": list(REGION_NAMES), "sensor_names": ["other", TACTILE_SENSOR],
        "observation_encoder": {
            "image_size": 24,
            "sensors": [{"name": "unused", "kind": "image"}, {"name": "GelSightMini", "kind": "image"}],
        },
    }
    if streaming:
        spec.update(future_stride=4, prediction="latent", future_target="streaming", future_clock="dataset")
        spec["observation_encoder"].update(kind="unified_tactile_v1", sensors=[
            {"name": "unused", "kind": "image"},
            {"name": "UniVTACSim", "kind": "image", "input_representation": "rgb"},
        ])
    dataset = _dataset(prepared, height=96, width=64, tactile_spec=spec)
    cfg = OmegaConf.create({
        "dataloader": {"modality": "visuotactile", "multiview": True,
                       "camera_layout": list(dataset.camera_layout), "height": 96, "width": 64,
                       "unify_action": True, "unify_action_map": ["34-43"]},
        "model": {"architecture": {"tactile": spec}},
    })
    adapter = UniVTACObservationAdapter(cfg, dataset.kinematics, source_fps=dataset.index.fps)
    normalizer = _normalizer(prepared)
    policy = TouchWAMPolicy.__new__(TouchWAMPolicy)
    item = 0
    for episode in dataset.episodes:
        adapter.reset()
        length = int(episode["length"])
        state, _, task_indices = dataset.index.read(episode)
        frames = {
            camera: decode_video_frames(str(dataset.index.path(episode, camera)), list(range(length)),
                                        *dataset.index.info["features"][camera]["shape"][:2])
            for camera in (*CAMERAS, *TACTILE_CAMERAS)
        }
        for start in range(length - 1):
            live = adapter.encode({
                "observation": {
                    "head": {"rgb": np.asarray(frames[CAMERAS[0]][start])},
                    "wrist": {"rgb": np.asarray(frames[CAMERAS[1]][start])},
                },
                "tactile": {
                    "left_tactile": {"rgb_marker": np.asarray(frames[TACTILE_CAMERAS[0]][start])},
                    "right_tactile": {"rgb_marker": np.asarray(frames[TACTILE_CAMERAS[1]][start])},
                },
                "embodiment": {"joint": np.r_[state[start], state[start, -1]]},
            }, dataset.index.tasks[int(task_indices[start])])
            training = dataset[item]
            item += 1
            np.testing.assert_array_equal(np.asarray(live["image"]), np.asarray(training["first_frame_image"][0]))
            assert live["prompt"] == training["prompt"]
            np.testing.assert_array_equal(normalizer.normalize(live["state"])[None], training["proprio"].numpy())
            np.testing.assert_allclose(
                normalizer.unnormalize(training["action"][0]),
                dataset.kinematics.to_eef10(state[start + 1]), atol=1e-6,
            )
            expected = collate_regions(
                [training], map_size=16, history=4, future_frames=8,
                region_names=spec["region_names"], sensor_names=spec["sensor_names"],
                codec=RGB_CODEC, observation_map_size=24,
                encoder_names=[item["name"] for item in spec["observation_encoder"]["sensors"]],
                future_observation=streaming, future_context=4 if streaming else 1,
            )
            for key, value in expected.items():
                if not key.startswith("future_"):
                    torch.testing.assert_close(live[key], value, rtol=0, atol=0, msg=lambda msg: f"{key}: {msg}")
            # Future video/action/tactile are training targets. They must never
            # become inference observations just to make the two batches equal.
            conditions = policy._build_conditions(live)
            assert conditions["first_frame_image"] == [live["image"]]
            future_keys = {key for key in conditions["observation"] if key.startswith("future_")}
            assert future_keys == ({"future_tactile_times_s"} if streaming else set())
            if streaming:
                torch.testing.assert_close(live["future_tactile_times_s"], training["future_tactile_times_s"])
            assert "action" not in conditions["observation"]
            assert "video" not in conditions["observation"]
            assert live["timestamp_s"] == start / 10
            np.testing.assert_allclose(training["action_time_offsets_s"], np.arange(1, 33) / 10)
            # At 10 Hz the three negative 30 Hz grid slots hold the previous
            # source frame. This asserts index parity, not physical 120 Hz parity.
            valid = live["tactile_valid"][0]
            if start == 0:
                assert valid[:, 0].tolist() == [False, False, False, True]
            else:
                assert valid.all()
                assert torch.equal(live["tactile_maps"][:, 0], live["tactile_maps"][:, 1])
                assert torch.equal(live["tactile_maps"][:, 1], live["tactile_maps"][:, 2])
    assert item == len(dataset)
