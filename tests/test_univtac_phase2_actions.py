import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from omegaconf import OmegaConf

from touchwam.data.univtac_actions import ACTION_MAP
from touchwam.serving.model_loader import _build_normalizer
from scripts.data.prepare_univtac import prepare_statistics, write_statistics
from tests.test_univtac_dataset import SEED, TRAIN_RATIO, _dataset, prepared_data


def test_phase2_stats_slots_and_chunk_anchored_inverse(prepared_data):
    data = prepared_data
    options = dict(action_mode="eef_base_delta", normalize_mode="quantile", modality="vision")
    with pytest.raises(ValueError, match="Statistics do not match"):
        _dataset(data, **options)
    stats = prepare_statistics(data.index, data.kinematics, TRAIN_RATIO, SEED,
                               modality="vision", action_mode="eef_base_delta")
    path = data.stats_path.parent / "phase2" / "normalization_stats.npy"
    write_statistics(path, stats)
    with pytest.raises(ValueError, match="requires slots 0 through 9"):
        _dataset(data, normalization_stats_path=path, unify_action_map=["34-43"], **options)
    dataset = _dataset(data, normalization_stats_path=path, unify_action_map=list(ACTION_MAP), **options)
    state, _, _ = dataset.index.read(dataset.episodes[0])
    start = 1
    sample = dataset[start]
    anchor = data.kinematics.to_eef10(state[start])
    targets = data.kinematics.to_eef10(state[start + 1:])
    count = len(targets)

    # Explicit independent base-frame multiplication; a body-frame or incremental delta fails.
    def matrix(values):
        a, b = values[..., 3:6], values[..., 6:9]
        return np.stack((a, b, np.cross(a, b)), axis=-1)

    normalized = sample["action"][:count, :10].numpy()
    transform = dataset.phase2_transform
    delta = transform.unnormalize(normalized)
    np.testing.assert_allclose(delta[:, :3], targets[:, :3] - anchor[:3], atol=1e-6)
    expected_rotation = Rotation.from_matrix(matrix(targets) @ matrix(anchor).T).as_matrix()
    np.testing.assert_allclose(delta[:, 3:9], expected_rotation[:, :, :2].transpose(0, 2, 1).reshape(-1, 6), atol=2e-6)
    np.testing.assert_allclose(delta[:, 9], targets[:, 9], atol=1e-6)
    np.testing.assert_allclose(transform.decode_actions(normalized, anchor), targets, atol=2e-6)
    np.testing.assert_allclose(transform.normalize(anchor), sample["proprio"][0, :10], atol=1e-6)
    cfg = OmegaConf.create({"dataloader": {**options, "type": "univtac", "unify_action": True,
                                          "unify_action_map": list(ACTION_MAP)}})
    normalizer = _build_normalizer(cfg, str(path.parent))
    np.testing.assert_array_equal(normalizer.normalize(anchor), sample["proprio"][0].numpy())
    np.testing.assert_array_equal(normalizer.unnormalize(sample["action"][:count].numpy()), delta)
    assert sample["action_mask"][:count, :10].all() and not sample["action_mask"][count:].any()
    assert not sample["action_mask"][:, 10:].any() and not sample["action"][:, 10:].any()
    assert not sample["action"][count:].any()
    assert sample["proprio_mask"][0, :10].all() and not sample["proprio_mask"][0, 10:].any()
    assert not sample["proprio"][0, 10:].any()
    assert dataset[-1]["action_mask"].sum() == 10
    assert stats["eef_base_delta"]["q99"].shape == (32, 10)
    assert stats["eef_base_delta_state"]["q99"].shape == (10,)
    assert stats["eef_base_delta"]["q99"][1, 1] > stats["eef_base_delta"]["q99"][0, 1]
    expected_states = data.kinematics.to_eef10(np.concatenate([data.states[i] for i in sorted(data.train_ids)]))
    np.testing.assert_allclose(stats["eef_base_delta_state"]["q99"][:3], np.quantile(expected_states[:, :3], .99, axis=0))
