"""Live Bench2Dex tacmaps -> the unified latent TouchWAM observation contract."""

import numpy as np
import pytest

pytest.importorskip("cv2")
from touchwam.tactile.bench2dex_online import REGIONS, SITES, NativeHistory, unpack_observation  # noqa: E402


def contract():
    return dict(
        schema="tactile_regions_v1", model_version="touchwam_regions_v1", codec="tactile_intensity_v1",
        history=4, fps=20, future_stride=4, future_frames=8, map_size=32,
        prediction="latent", future_clock="dataset",
        region_names=list(reversed(REGIONS)), sensor_names=["sharpa_real", "bench2dex_sim"],
        observation_encoder=dict(
            kind="unified_tactile_v1",
            sensors=[dict(name="DIGIT"), dict(name="SharpaWave")]))


def frame(value):
    return dict(tacmap={site: np.full((240, 240), value, dtype=np.uint8) for site in SITES})


def test_history_round_trips_with_a_valid_suffix():
    history = NativeHistory(contract())
    history.append(0.0, frame(0))
    packet, valid, _ = history.append(0.05, frame(255))
    assert valid[:, 0].tolist() == [False, False, True, True]
    fields = unpack_observation(packet, contract())
    assert fields["tactile_maps"].shape == (4, 10, 1, 32, 32)
    assert fields["tactile_observation_maps"].shape == (4, 10, 1, 224, 224)
    assert fields["tactile_region_ids"].tolist() == [9 - i for i in range(10)]
    assert fields["tactile_sensor_ids"].tolist() == [1] * 10
    assert fields["tactile_encoder_ids"].tolist() == [1] * 10
    assert fields["tactile_maps"][-1].min() == 1.0 and fields["tactile_maps"][:3].max() == 0.0


def test_history_must_advance_at_20_hz():
    history = NativeHistory(contract())
    history.append(0.0, frame(0))
    with pytest.raises(ValueError, match="20 Hz"):
        history.append(0.2, frame(0))


def test_rejects_a_checkpoint_with_a_different_tactile_contract():
    with pytest.raises(ValueError, match="20 Hz"):
        NativeHistory(dict(contract(), fps=30))
