import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from touchwam.data.bench2dex_tactile import Bench2DexTactileDataset, cache_key
from touchwam.data.registry import build_dataset
from touchwam.tactile.sharpa import SITE_NAMES, read_tactile_frames


def test_history_future_alignment_boundaries_and_cache(tmp_path):
    source = tmp_path / "episode.h5"
    with h5py.File(source, "w") as h5:
        values = np.broadcast_to(np.arange(20)[:, None, None] * 0.0001, (20, 8, 8)).astype(np.float32)
        for site in SITE_NAMES:
            h5.create_dataset(f"robot/tactile/distance_along_normal_m/{site}", data=values)
            h5.create_dataset(f"robot/tactile/contact_mask/{site}", data=np.ones_like(values, dtype=bool))
    dataset = object.__new__(Bench2DexTactileDataset)
    dataset.history, dataset.map_size = 4, 8
    dataset.future_frames, dataset.future_stride = 3, 2
    episode = dict(source=source.name, segments=[[4, 20]])
    with h5py.File(source) as h5:
        raw = dataset.observation_extras(h5, episode, start=5, segment_start=4)
        assert not raw["tactile_valid"][:2].any()
        torch.testing.assert_close(raw["tactile_maps"][2:, 0, 0, 0, 0], torch.tensor([0.0004, 0.0005]))
        torch.testing.assert_close(raw["future_tactile_maps"][:, 0, 0, 0, 0], torch.tensor([0.0007, 0.0009, 0.0011]))
        assert raw["future_tactile_offsets"].tolist() == [2, 4, 6]
        with pytest.raises(ValueError, match="cross"):
            dataset.observation_extras(h5, episode, start=15, segment_start=4)
        maps, valid = read_tactile_frames(h5, 0, 20, 8)
        key = cache_key(source.name)
        np.save(tmp_path / f"{key}.maps.npy", maps)
        np.save(tmp_path / f"{key}.valid.npy", valid)
        dataset.cache_root = tmp_path
        cached = dataset.observation_extras(h5, episode, start=5, segment_start=4)
    for key in raw:
        torch.testing.assert_close(raw[key], cached[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(tactile_future_frames=17, tactile_future_stride=2),
        dict(tactile_fps=30),
        dict(tactile_history=0),
        dict(tactile_map_size=4),
    ],
)
def test_invalid_tactile_config_rejected_before_reading_files(overrides):
    with pytest.raises(ValueError):
        Bench2DexTactileDataset.from_config(dict(manifest_path="/missing/manifest.json", **overrides))
