"""Phase-2 tactile inputs: encoder-format array stores (scripts/data/export_tactile.py), their collation and
the unified encoder's routes for three-channel contact maps and one force per region."""
import hashlib
import json

import numpy as np
import pytest
import torch

from touchwam.data.modality_sampler import CODEC_STRIDE, MODALITY_CODES, TACTILE_CODEC_CODES
from touchwam.models.architectures.touchwam.unified import UnifiedObservationEncoder, normalize_unified_spec
from touchwam.tactile.array_store import ArrayTactileStore
from touchwam.tactile.regions import (CONTACT3_CODEC, INTENSITY_CODEC, POINTS_CODEC, REGION_NAMES,
                                     collate_regions, observation_batch_shape)
from touchwam.tactile_encoder.model import ELEMENT_CHANNELS, SENSORS

FPS = 10.0
LENGTHS = (5, 4)  # two episodes on one shard
PADS = [dict(region="right.palm", shape=[3, 4]), dict(region="right.thumb.tip", shape=[2, 2])]
TIPS = ["right.thumb.tip", "right.index.tip"]
MEASURED = [True, True, True, False, False, False]
HISTORY = (-0.3, -0.1, 0.0)
FUTURE = (0.1, 0.2, 0.3)
SENSOR_NAMES = ("HumanTouchGlove", "XelaUSkin", "WujiHand2")
ENCODERS = [dict(name="Glove", kind="matrix", input_shape=[16, 16], sensor="HumanTouchGlove"),
            dict(name="Xela", kind="matrix", input_shape=[16, 16], sensor="XelaUSkin"),
            dict(name="Wuji", kind="points", measured=MEASURED, sensor="WujiHand2")]


def publication(tmp_path, kind, *, measured=None, unmeasured_row=None):
    """A one-bucket export: row r of the shard holds the value r + 1 (normal) everywhere."""
    raw = tmp_path / "raw" / "b0"
    (raw / "meta").mkdir(parents=True)
    (raw / "meta/info.json").write_text(json.dumps({"fps": FPS}))
    root = tmp_path / kind
    (root / "shards").mkdir(parents=True)
    rows = sum(LENGTHS)
    r = np.arange(rows, dtype=np.float32) + 1
    meta = dict(fps=FPS)
    if kind == "points":
        meta.update(schema="tactile_point_arrays_v1", sensor="WujiHand2", regions=TIPS,
                    measured=measured or [MEASURED] * len(TIPS))
        values = np.zeros((rows, len(TIPS), 6), np.float32)
        values[..., 0] = r[:, None] / 10
        values[..., 1] = -0.4
        values[..., 3] = 0.7  # a channel the sensor does not measure
        n = len(TIPS)
    else:
        elements = sum(h * w for h, w in (p["shape"] for p in PADS))
        if kind == "pressure":
            meta.update(schema="tactile_pressure_arrays_v1", sensor="HumanTouchGlove", channels=1, scale=1.0, pads=PADS)
            values = np.repeat(r[:, None], elements, 1)
        else:
            meta.update(schema="tactile_pressure_arrays_v1", sensor="XelaUSkin", channels=3, scale=None, pads=PADS)
            values = np.zeros((rows, elements, 3), np.float32)
            values[..., 0] = r[:, None] / 10
            values[..., 1] = -0.4
            values[..., 2] = 0.6
        n = len(PADS)
    valid = np.ones((rows, n), bool)
    if unmeasured_row is not None:
        valid[unmeasured_row, 0] = False
    np.save(root / "shards/b0_values.npy", values)
    np.save(root / "shards/b0_valid.npy", valid)
    np.save(root / "shards/b0_ends.npy", np.cumsum(LENGTHS))
    info = hashlib.sha256((raw / "meta/info.json").read_bytes()).hexdigest()
    meta["shards"] = [dict(bucket="b0", fps=FPS, info_sha256=info, episodes=[0, 1], values="shards/b0_values.npy",
                           valid="shards/b0_valid.npy", ends="shards/b0_ends.npy")]
    (root / "manifest.json").write_text(json.dumps(meta))
    return root, raw


def store(tmp_path, kind, encoder, **kwargs):
    root, raw = publication(tmp_path, kind, **kwargs)
    return ArrayTactileStore(root, "b0", raw, size=8, history_times=HISTORY, future_times=FUTURE,
                             encoder_name=encoder, future_observations=True)


def test_pressure_pads_sit_in_the_canvas_corner_and_windows_stay_causal_inside_the_segment(tmp_path):
    s = store(tmp_path, "pressure", "Glove", unmeasured_row=6)
    assert s.codec == INTENSITY_CODEC and s.observation_hw == (16, 16)
    w = s.window(1, 0.2)  # episode 1 = shard rows 5..8; reference at its row 2
    obs = w["tactile_observation_maps"]
    assert obs.shape == (3, 2, 1, 16, 16)
    # History -0.3 s is before the episode; -0.1 s is the unmeasured row 6 (never a measured zero).
    assert w["tactile_valid"].tolist() == [[False, False], [False, True], [True, True]]
    v = 8.0  # shard row 7 holds the value 8; v / (v + scale)
    assert torch.allclose(obs[2, 0, 0, :3, :4], torch.full((3, 4), v / (v + 1)))
    assert obs[2, 0, 0, 3:].abs().sum() == 0 and obs[2, 0, 0, :, 4:].abs().sum() == 0
    assert w["tactile_observation_spatial_valid"][1, 0].sum() == 4
    # Future: the nearest row strictly after the reference, never past the episode end.
    assert w["future_tactile_valid"].tolist() == [[True, True], [False, False], [False, False]]
    assert w["future_tactile_observation_maps"].shape == (3, 2, 1, 16, 16)
    assert torch.isnan(w["future_tactile_source_times_s"][1:]).all()
    # 32 px targets are the pad averaged over its own support.
    assert torch.allclose(w["tactile_maps"][2, 0][w["tactile_spatial_valid"][0]], torch.tensor(v / (v + 1)))
    # A segment boundary hides the rows outside it.
    cut = s.window(1, 0.2, segment_start_s=0.15)
    assert cut["tactile_valid"][:, 1].tolist() == [False, False, True]
    with pytest.raises(ValueError, match="outside the episode segment"):
        s.window(1, 0.4)


def test_contact3_maps_keep_signed_tangential_channels_around_no_shear(tmp_path):
    s = store(tmp_path, "contact3", "Xela")
    assert s.codec == CONTACT3_CODEC
    w = s.window(0, 0.0)
    obs = w["tactile_observation_maps"][-1, 0]  # row 0: normal 0.1, tangential -0.4 / 0.6
    assert obs.shape == (3, 16, 16)
    assert torch.allclose(obs[0, :3, :4], torch.tensor(0.1)) and obs[0, 3:].abs().sum() == 0
    assert torch.allclose(obs[1, :3, :4], torch.tensor(0.3)) and torch.allclose(obs[2, :3, :4], torch.tensor(0.8))
    assert (obs[1:, 3:] == 0.5).all()  # no shear outside the pad
    assert w["tactile_maps"].shape == (3, 2, 1, 8, 8)  # targets: the normal channel only


def test_points_are_six_element_channels_at_one_by_one(tmp_path):
    s = store(tmp_path, "points", "Wuji")
    assert s.codec == POINTS_CODEC and s.observation_hw == (1, 1)
    w = s.window(0, 0.1)
    obs = w["tactile_observation_maps"]
    assert obs.shape == (3, 2, 6, 1, 1)
    assert torch.allclose(obs[-1, :, 0, 0, 0], torch.tensor(0.2)) and torch.allclose(obs[-1, :, 1, 0, 0], torch.tensor(-0.4))
    assert torch.allclose(w["tactile_maps"][-1, :, 0], torch.full((2, 8, 8), 0.2))


def test_stores_refuse_other_buckets_and_mixed_point_channels(tmp_path):
    root, raw = publication(tmp_path, "points")
    (raw / "meta/info.json").write_text(json.dumps({"fps": 30.0}))
    with pytest.raises(ValueError, match="another meta/info.json"):
        ArrayTactileStore(root, "b0", raw)
    mixed = [MEASURED, [True, False, False, False, False, False]]
    root, raw = publication(tmp_path / "m", "points", measured=mixed)
    with pytest.raises(ValueError, match="one measured row"):
        ArrayTactileStore(root, "b0", raw)


def spec(**settings):
    settings = {**dict(width=32, heads=4, local_depth=1, global_depth=1, out_width=12, elements=True), **settings}
    return normalize_unified_spec(dict(kind="unified_tactile_v1", initialization="random", chunk_cells=6,
                                       sensors=ENCODERS, settings=settings))[0]


def sample(s, episode=0, reference=0.2):
    out = s.window(episode, reference)
    out["training_modality"] = "video_tactile"
    return out


def batch(spec_, samples, codec=INTENSITY_CODEC):
    return collate_regions(samples, map_size=8, history=len(HISTORY), future_frames=len(FUTURE),
                           region_names=REGION_NAMES, sensor_names=SENSOR_NAMES, codec=codec,
                           observation_map_size=observation_batch_shape(samples, spec_),
                           encoder_names=[x["name"] for x in spec_["sensors"]], future_observation=True)


def test_points_collate_and_enter_the_encoder_as_elements(tmp_path):
    torch.manual_seed(0)
    sp = spec()
    s = store(tmp_path, "points", "Wuji")
    b = batch(sp, [sample(s, 0, 0.2), sample(s, 1, 0.1)])
    maps = b["tactile_observation_maps"]
    assert maps.shape == (2, 3, 2, 6, 1, 1)
    encoder = UnifiedObservationEncoder(sp, REGION_NAMES)
    times = torch.tensor(HISTORY, dtype=torch.float32)
    valid = b["tactile_valid"] & b["tactile_layout_present"][:, None]
    args = (b["tactile_observation_spatial_valid"], b["tactile_encoder_ids"], b["tactile_region_ids"], times)
    tokens, observed = encoder.encode(maps, valid, *args)
    assert tokens.shape == (2, 3, 2, 4, 12) and torch.equal(observed, valid) and observed.any()
    # The same clip given to the encoder directly as one element per region.
    registry = encoder.registry_ids[b["tactile_region_ids"].clamp_min(0)]
    sensors = torch.full((2, 2), SENSORS.index("WujiHand2"))
    raw = encoder.encoder("points", None, observed, None, registry, sensors, times[None].expand(2, -1), elements=dict(
        values=maps[..., 0, 0][:, :, :, None], measured=torch.tensor(MEASURED).expand(2, 2, -1),
        positions=torch.zeros(2, 2, 1, 2), valid=torch.ones(2, 2, 1, dtype=torch.bool)))
    torch.testing.assert_close(tokens, raw.masked_fill(~observed[..., None, None], 0), rtol=1e-5, atol=1e-6)
    # Channels the sensor does not measure are not read; signed channels may be negative, the normal may not.
    other = maps.clone()
    other[:, :, :, 3:] = -0.9
    torch.testing.assert_close(encoder.encode(other, valid, *args)[0], tokens, rtol=0, atol=0)
    other[:, :, :, 1] = 0.9
    assert not torch.allclose(encoder.encode(other, valid, *args)[0][observed], tokens[observed])
    other[:, :, :, 0] = -0.1
    with pytest.raises(ValueError, match="outside their range"):
        encoder.encode(other, valid, *args)


def test_contact3_collates_three_observation_channels_and_shear_reaches_the_tokens(tmp_path):
    torch.manual_seed(0)
    sp = spec()
    s = store(tmp_path, "contact3", "Xela")
    b = batch(sp, [sample(s, 0, 0.2), sample(s, 1, 0.2)])
    maps = b["tactile_observation_maps"]
    assert maps.shape == (2, 3, 2, 3, 16, 16) and b["tactile_maps"].shape == (2, 3, 2, 1, 8, 8)
    encoder = UnifiedObservationEncoder(sp, REGION_NAMES)
    times = torch.tensor(HISTORY, dtype=torch.float32)
    valid = b["tactile_valid"] & b["tactile_layout_present"][:, None]
    args = (b["tactile_observation_spatial_valid"], b["tactile_encoder_ids"], b["tactile_region_ids"], times)
    tokens, observed = encoder.encode(maps, valid, *args)
    assert torch.isfinite(tokens).all() and observed.any()
    flat = maps.clone()
    flat[:, :, :, 1:] = 0.5
    assert not torch.allclose(encoder.encode(flat, valid, *args)[0][observed], tokens[observed])
    # One microbatch has one observation channel count (the sampler groups sources by codec).
    glove = store(tmp_path / "g", "pressure", "Glove")
    with pytest.raises(ValueError, match="channel counts"):
        batch(sp, [sample(s), sample(glove)])


def test_point_sensors_need_the_elements_encoder_and_a_measured_normal():
    with pytest.raises(ValueError, match="elements setting"):
        spec(elements=False)
    bad = [dict(ENCODERS[2], measured=[False, True, True, False, False, False])]
    with pytest.raises(ValueError, match="normal first"):
        normalize_unified_spec(dict(kind="unified_tactile_v1", initialization="random", sensors=bad,
                                    settings=dict(width=32, heads=4, local_depth=1, global_depth=1, out_width=12,
                                                  elements=True)))
    with pytest.raises(ValueError, match="Only point sensors"):
        normalize_unified_spec(dict(kind="unified_tactile_v1", initialization="random",
                                    sensors=[dict(ENCODERS[0], measured=MEASURED)],
                                    settings=dict(width=32, heads=4, local_depth=1, global_depth=1, out_width=12)))
    assert len(ELEMENT_CHANNELS) == 6


def test_sampler_codes_stay_unique_per_modality_and_codec():
    codes = {CODEC_STRIDE * m + c for m in MODALITY_CODES.values() for c in TACTILE_CODEC_CODES.values()}
    assert len(codes) == len(MODALITY_CODES) * len(TACTILE_CODEC_CODES)
    assert max(TACTILE_CODEC_CODES.values()) < CODEC_STRIDE


def test_a_v2_train_split_that_counts_the_delivery_keeps_sparse_episode_indices():
    from touchwam.data.phase2_eef import _whole_delivery

    assert _whole_delivery("0:3836", 3836) and _whole_delivery("0:723", 722)
    assert not _whole_delivery("0:100", 3836) and not _whole_delivery("5:3836", 3836) and not _whole_delivery("x", 1)


def test_mixture_records_nested_source_configs_with_root_interpolations():
    from omegaconf import OmegaConf

    from touchwam.data.mixture import _plain_config

    cfg = OmegaConf.create({"dataloader": {"_tactile": "/data/tactile", "datasets": {
        "wuji": {"dataset_dir": "/raw/wuji", "tactile": {"store": "arrays", "root": "${dataloader._tactile}/Wuji"}}}}})
    copied = {k: v for k, v in cfg.dataloader.datasets.wuji.items()}  # as MixtureDataset's split/seed defaults
    copied["seed"] = 42
    assert _plain_config(copied)["tactile"]["root"] == "/data/tactile/Wuji"
