"""Tests for DexJoCo phase-2 adaptation (hand slots, relative actions, configs, real data)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from scipy.spatial.transform import Rotation as R

from touchwam.data.dexjoco_phase2 import (
    ALLEGRO_SLOT_OFFSETS,
    DEXJOCO_UNIFY_MAP,
    LEFT_HAND_PERM,
    LEFT_HAND_SIGN,
    RAW,
    RIGHT_HAND_PERM,
    RIGHT_HAND_SIGN,
    STEPS,
    DexJoCoPhase2Mixture,
    canonical50_to_dexjoco_action,
    compose50,
    dexjoco_action_to_canonical50,
    dexjoco_state_to_canonical50,
    load_stats,
    relative50,
    resolve_task_cameras,
)
from touchwam.data.registry import build_dataset, list_registered_datasets
from touchwam.data.transforms.normalize import NormMode, Normalizer, load_mode_stats
from touchwam.data.utils.unify_action import parse_unify_spec
from touchwam.tactile.registry import HAND_BASE, HAND_SLOT_NAMES

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_DATA_ROOT = Path(os.environ.get("DEXJOCO_DATA_ROOT", ""))
RAND_OBJ_ROOT = (_DATA_ROOT / "DexJoCo-Datasets-LeRobot/dexjoco_lerobot_datasets") if _DATA_ROOT.is_dir() else Path("__missing__")
RAND_FULL_ROOT = (_DATA_ROOT / "DexJoCo-Datasets-LeRobot/dexjoco_lerobot_datasets_rand_full") if _DATA_ROOT.is_dir() else Path("__missing__")
RAND_OBJ_STATS = (_DATA_ROOT / "dexjoco_phase2_stats/dexjoco_rand_obj_relative_stats_v1.npy") if _DATA_ROOT.is_dir() else Path("__missing__")
RAND_FULL_STATS = (_DATA_ROOT / "dexjoco_phase2_stats/dexjoco_rand_full_relative_stats_v1.npy") if _DATA_ROOT.is_dir() else Path("__missing__")


def test_unify_map_matches_24_slot_hand_vocabulary():
    dst = parse_unify_spec(DEXJOCO_UNIFY_MAP)
    assert len(dst) == RAW == 50
    expected_left_hand = [HAND_BASE["left"] + o for o in ALLEGRO_SLOT_OFFSETS]
    expected_right_hand = [HAND_BASE["right"] + o for o in ALLEGRO_SLOT_OFFSETS]
    assert dst[0:9].tolist() == list(range(0, 9))
    assert dst[9:25].tolist() == expected_left_hand
    assert dst[25:34].tolist() == list(range(34, 43))
    assert dst[34:50].tolist() == expected_right_hand

    slot_names = [HAND_SLOT_NAMES[o] for o in ALLEGRO_SLOT_OFFSETS]
    assert slot_names == [
        "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_IP",
        "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
        "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
        "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    ]
    # Unused slots stay out of unify map: grippers (9, 43), thumb_MCP_AA (13, 47), pinky/wrist.
    for unused in (9, 13, 27, 33, 43, 47, 61, 67):
        assert unused not in set(dst.tolist())


def test_allegro_left_right_joint_perm_and_abduction_sign():
    # Right raw order: [ff0..3, mf0..3, rf0..3, th0..3]
    right_names = [f"{f}j{k}" for f in ("ff", "mf", "rf", "th") for k in range(4)]
    # Left raw order in DexJoCo: [rf0..3, mf0..3, ff0..3, th0..3]
    left_names = [f"{f}j{k}" for f in ("rf", "mf", "ff", "th") for k in range(4)]

    expected_semantic = [
        "thj0", "thj1", "thj2", "thj3",
        "ffj1", "ffj0", "ffj2", "ffj3",
        "mfj1", "mfj0", "mfj2", "mfj3",
        "rfj1", "rfj0", "rfj2", "rfj3",
    ]
    assert [right_names[i] for i in RIGHT_HAND_PERM] == expected_semantic
    assert [left_names[i] for i in LEFT_HAND_PERM] == expected_semantic

    # Only left j0 abduction joints (canonical indices 5, 9, 13) are negated.
    assert np.all(RIGHT_HAND_SIGN == 1.0)
    expected_left_sign = np.ones(16)
    expected_left_sign[[5, 9, 13]] = -1.0
    np.testing.assert_array_equal(LEFT_HAND_SIGN, expected_left_sign)


@pytest.mark.parametrize("dual_arm", [False, True])
def test_canonical_relative_compose_roundtrip(dual_arm: bool):
    rng = np.random.default_rng(123 if dual_arm else 456)
    n = 32

    def rand_rotvec(m):
        return R.random(m, random_state=rng).as_rotvec()

    r_pos_s = rng.normal(size=3)
    r_rv_s = rand_rotvec(1)[0]
    r_q_s = R.from_rotvec(r_rv_s).as_quat(scalar_first=True)
    r_hand_s = rng.uniform(-0.4, 1.4, size=16)

    r_pos_a = rng.normal(size=(n, 3))
    r_rv_a = rand_rotvec(n)
    r_hand_a = rng.uniform(-0.4, 1.4, size=(n, 16))

    if dual_arm:
        l_pos_s = rng.normal(size=3)
        l_rv_s = rand_rotvec(1)[0]
        l_q_s = R.from_rotvec(l_rv_s).as_quat(scalar_first=True)
        l_hand_s = rng.uniform(-0.4, 1.4, size=16)

        l_pos_a = rng.normal(size=(n, 3))
        l_rv_a = rand_rotvec(n)
        l_hand_a = rng.uniform(-0.4, 1.4, size=(n, 16))

        state = np.concatenate([r_pos_s, r_q_s, l_pos_s, l_q_s, r_hand_s, l_hand_s])
        same_action = np.concatenate([r_pos_s, r_rv_s, r_hand_s, l_pos_s, l_rv_s, l_hand_s])
        actions = np.concatenate([r_pos_a, r_rv_a, r_hand_a, l_pos_a, l_rv_a, l_hand_a], axis=1)
    else:
        state = np.concatenate([r_pos_s, r_q_s, r_hand_s])
        same_action = np.concatenate([r_pos_s, r_rv_s, r_hand_s])
        actions = np.concatenate([r_pos_a, r_rv_a, r_hand_a], axis=1)

    c_state = dexjoco_state_to_canonical50(state, dual_arm=dual_arm)
    c_same = dexjoco_action_to_canonical50(same_action, dual_arm=dual_arm)
    np.testing.assert_allclose(c_state, c_same, atol=1e-6)

    c_actions = dexjoco_action_to_canonical50(actions, dual_arm=dual_arm)
    rel = relative50(c_actions, c_state, dual_arm=dual_arm)
    assert np.isfinite(rel).all()
    if not dual_arm:
        np.testing.assert_array_equal(rel[:, :25], 0.0)

    # Zero relative action at anchor recovers anchor pose.
    rel_zero = relative50(c_state[None, :], c_state, dual_arm=dual_arm)
    np.testing.assert_allclose(rel_zero[0, 25:28], 0.0, atol=1e-6)
    np.testing.assert_allclose(rel_zero[0, 28:34], [1, 0, 0, 0, 1, 0], atol=1e-6)

    recovered_c = compose50(rel, c_state, dual_arm=dual_arm)
    np.testing.assert_allclose(recovered_c, c_actions, atol=1e-6)

    recovered_a = canonical50_to_dexjoco_action(recovered_c, dual_arm=dual_arm)
    assert recovered_a.shape == actions.shape
    # Position & hand joints exact; rotation matrices exact (rotvec may differ by sign at pi).
    np.testing.assert_allclose(recovered_a[:, :3], actions[:, :3], atol=1e-6)
    np.testing.assert_allclose(
        R.from_rotvec(recovered_a[:, 3:6]).as_matrix(),
        R.from_rotvec(actions[:, 3:6]).as_matrix(),
        atol=1e-6,
    )
    np.testing.assert_allclose(recovered_a[:, 6:22], actions[:, 6:22], atol=1e-6)
    if dual_arm:
        np.testing.assert_allclose(recovered_a[:, 22:25], actions[:, 22:25], atol=1e-6)
        np.testing.assert_allclose(
            R.from_rotvec(recovered_a[:, 25:28]).as_matrix(),
            R.from_rotvec(actions[:, 25:28]).as_matrix(),
            atol=1e-6,
        )
        np.testing.assert_allclose(recovered_a[:, 28:44], actions[:, 28:44], atol=1e-6)


def test_camera_resolution():
    assert resolve_task_cameras({"features": {
        "observation.images.ego": {},
        "observation.images.wrist_left": {},
        "observation.images.wrist_right": {},
    }}) == ("observation.images.ego", "observation.images.wrist_left", "observation.images.wrist_right")
    assert resolve_task_cameras({"features": {
        "observation.images.ego_right": {},
        "observation.images.wrist": {},
    }}) == ("observation.images.ego_right", "__missing_left__", "observation.images.wrist")
    assert resolve_task_cameras({"features": {
        "observation.images.random_camera": {},
        "observation.images.wrist": {},
    }}) == ("observation.images.random_camera", "__missing_left__", "observation.images.wrist")


def test_registry_category_and_hydra_config():
    assert "dexjoco_phase2" in list_registered_datasets()

    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        cfg = compose(
            config_name="experiment/posttrain_sim/dexjoco_phase2",
            overrides=["dataloader.text_cache_dir=null"],
        )
    assert cfg.dataloader.type == "dexjoco_phase2"
    assert cfg.dataloader.action_space == "relative"
    assert list(cfg.dataloader.expected_modalities) == ["video_action"]
    assert list(cfg.dataloader.unify_action_map) == DEXJOCO_UNIFY_MAP
    assert cfg.model.architecture.tactile.future_clock == "dataset"


@pytest.mark.skipif(
    not (RAND_OBJ_ROOT.is_dir() and RAND_OBJ_STATS.is_file() and RAND_FULL_ROOT.is_dir() and RAND_FULL_STATS.is_file()),
    reason="DexJoCo datasets or precomputed stats not mounted on this host",
)
@pytest.mark.parametrize(
    "root,stats_path,task_name,dual_arm,expected_valid_dims",
    [
        (RAND_OBJ_ROOT, RAND_OBJ_STATS, "water_plant", False, 25),
        (RAND_OBJ_ROOT, RAND_OBJ_STATS, "click_mouse", False, 25),
        (RAND_OBJ_ROOT, RAND_OBJ_STATS, "bimanual_assembly", True, 50),
        (RAND_FULL_ROOT, RAND_FULL_STATS, "water_plant", False, 25),
        (RAND_FULL_ROOT, RAND_FULL_STATS, "bimanual_assembly", True, 50),
    ],
)
def test_real_dexjoco_sample_and_normalizer_parity(root, stats_path, task_name, dual_arm, expected_valid_dims):
    cfg = {
        "type": "dexjoco_phase2",
        "dataset_root": str(root),
        "stats_path": str(stats_path),
        "action_space": "relative",
        "normalize_mode": "quantile",
        "action_mode": "eef",
        "source_kind": "robot",
        "expected_modalities": ["video_action"],
        "unify_action": True,
        "unify_action_map": list(DEXJOCO_UNIFY_MAP),
        "unify_state_map": list(DEXJOCO_UNIFY_MAP),
        "task_name": task_name,
        "height": 384,
        "width": 320,
        "text_cache_dir": None,
    }
    ds = build_dataset(cfg, split="train")
    assert isinstance(ds, DexJoCoPhase2Mixture)
    assert len(ds) > 100
    assert len(ds.encode_cache_prompts()) >= 1
    sig = ds.encode_cache_text_signature()
    assert sig["dataset"] == "dexjoco_phase2"

    sample = ds[10]
    assert sample["training_modality"] == "video_action"
    assert len(sample["video"]) == 9
    assert sample["video"][0].size == (320, 384)
    assert sample["action"].shape == (STEPS, 80)
    assert sample["proprio"].shape == (1, 80)
    assert torch.isfinite(sample["action"]).all()
    assert torch.isfinite(sample["proprio"]).all()
    assert int(sample["action_mask"][0].sum()) == expected_valid_dims
    assert int(sample["proprio_mask"][0].sum()) == expected_valid_dims
    if not dual_arm:
        # Left slots [0..33] must be masked and zeroed for single-arm tasks.
        assert not sample["action_mask"][:, :34].any()
        assert not sample["proprio_mask"][:, :34].any()
        assert (sample["action"][:, :34] == 0).all()

    # Check deploy-side Normalizer compatibility on step-wise stats.
    mode_stats = load_mode_stats(str(stats_path), "eef")
    norm = Normalizer(mode=NormMode.Q99, stats=mode_stats)
    dst = parse_unify_spec(DEXJOCO_UNIFY_MAP)
    raw_normed = sample["action"].numpy()[:, dst]
    unnormed = norm.unnormalize(raw_normed)
    assert unnormed.shape == (STEPS, RAW)
    assert np.isfinite(unnormed).all()
    # Verify export metadata for checkpoint saving.
    exported = ds.normalization_sources_for_config(cfg)
    assert "dexjoco" in exported
    assert Path(exported["dexjoco"]["stats_path"]).is_file()


def test_deploy_server_multiview_video_frames_and_state_mask():
    from omegaconf import OmegaConf

    from touchwam.data.transforms.normalize import NormMode, Normalizer
    from touchwam.serving.model_loader import _UnifyAwareNormalizer
    from touchwam.serving.obs_preprocess import ObsPreprocessor
    from touchwam.serving.server import _infer_video_num_frames
    from touchwam.dexjoco_geometry import canonical50_state_mask

    cfg = OmegaConf.create(dict(dataloader=dict(type="dexjoco_phase2"), inference=dict(height=384, width=320)))
    pre = ObsPreprocessor.from_cfg(cfg)
    assert pre.multiview is True
    assert pre.camera_layout == ["head_camera", "left_wrist_camera", "right_wrist_camera"]
    assert _infer_video_num_frames(cfg.dataloader) == 9

    # Single-arm state_mask zeroes left slots [0..33] AFTER normalization, matching training.
    q01 = np.full(RAW, -0.5, dtype=np.float32)
    q99 = np.full(RAW, 1.5, dtype=np.float32)
    inner = Normalizer(mode=NormMode.Q99, stats={"q01": q01, "q99": q99, "min": q01, "max": q99, "mean": np.zeros(RAW), "std": np.ones(RAW)})
    dst = parse_unify_spec(DEXJOCO_UNIFY_MAP)
    unify_norm = _UnifyAwareNormalizer(inner, dst, 80)

    raw_state = np.zeros(RAW, dtype=np.float32)
    raw_state[25:] = 0.5  # right arm at midpoint -> normalized 0.0; left raw 0.0 would normalize to -0.5 without mask
    u_masked = unify_norm.normalize(raw_state, mask=canonical50_state_mask(dual_arm=False))
    assert u_masked.shape == (80,)
    assert np.all(u_masked[:34] == 0.0)


@pytest.mark.skipif(not RAND_OBJ_ROOT.is_dir(), reason="DexJoCo dataset not mounted")
def test_cached_av1_decoder_bit_exact():
    from touchwam.data.dexjoco_phase2 import _decode_video_frames_cached
    from touchwam.data.utils.video_io import decode_video_frames

    vpath = str(
        RAND_OBJ_ROOT
        / "bimanual_assembly/videos/observation.images.ego/chunk-000/file-000.mp4"
    )
    for start in (100, 101):
        idxs = [start + r for r in range(0, 33, 4)]
        ref = decode_video_frames(vpath, idxs, 256, 320)
        got = _decode_video_frames_cached(vpath, idxs, 256, 320)
        for a, b in zip(ref, got):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


TACTILE_ROOT = (_DATA_ROOT / "DexJoCo-Tactile-DJTFA2") if _DATA_ROOT.is_dir() else Path("__missing__")


def test_dexjoco_tactile_regions_and_encoding():
    from touchwam.dexjoco_tactile import (
        CONTACT3_SHAPE,
        NO_SHEAR,
        dexjoco_pad_names,
        dexjoco_region_names,
        encode_contact3_frames,
        encode_points_frames,
    )
    from touchwam.tactile.registry import REGION_NAMES

    for dual_arm, expected_n in ((False, 16), (True, 32)):
        pads = dexjoco_pad_names(dual_arm)
        regs = dexjoco_region_names(dual_arm)
        assert len(pads) == expected_n
        assert len(regs) == expected_n
        assert len(set(regs)) == expected_n
        assert set(regs) <= set(REGION_NAMES)

    # contact3: zero force -> [0.0, 0.5, 0.5], negative Fn clamped, invalid frame -> exact 0.0
    raw_fc = np.zeros((4, 16, 3, *CONTACT3_SHAPE), dtype=np.float32)
    raw_fc[1, 3, 0, 5, 7] = 2.0  # Fn == scale -> 0.5
    raw_fc[2, 3, :, 5, 7] = [-0.1, 2.0, -2.0]  # negative Fn clamped to 0
    raw_fc[3, 0, :, 0, 0] = [100.0, 50.0, -50.0]
    hv = np.array([False, True, True, True], dtype=bool)
    enc = encode_contact3_frames(raw_fc, scale=2.0, valid=hv)
    assert enc.shape == raw_fc.shape and enc.dtype == np.float32
    assert np.all(enc[0] == 0.0)
    assert np.all((enc >= 0.0) & (enc <= 1.0))
    assert np.isclose(enc[1, 3, 0, 5, 7], 0.5, atol=1e-6)
    assert np.isclose(enc[1, 3, 1, 5, 7], NO_SHEAR, atol=1e-6)
    assert np.isclose(enc[1, 0, 0, 0, 0], 0.0, atol=1e-6)
    assert np.isclose(enc[1, 0, 1, 0, 0], NO_SHEAR, atol=1e-6)
    assert np.isclose(enc[2, 3, 0, 5, 7], 0.0, atol=1e-6)
    assert enc[2, 3, 1, 5, 7] > NO_SHEAR and enc[2, 3, 2, 5, 7] < NO_SHEAR

    # points: Fn in [0, 1], Fu/Fv in [-1, 1], torque channels exact 0
    raw_nf = np.zeros((4, 16, 3), dtype=np.float32)
    raw_nf[1, 3] = [4.0, 0.0, 0.0]
    raw_nf[2, 3] = [-1.0, 3.0, -4.0]
    enc_p = encode_points_frames(raw_nf, scale=4.0, valid=hv)
    assert enc_p.shape == (4, 16, 6, 1, 1) and enc_p.dtype == np.float32
    assert np.all(enc_p[0] == 0.0)
    assert np.isclose(enc_p[1, 3, 0, 0, 0], 0.5, atol=1e-6)
    assert np.isclose(enc_p[2, 3, 0, 0, 0], 0.0, atol=1e-6)
    assert enc_p[2, 3, 1, 0, 0] > 0.0 and enc_p[2, 3, 2, 0, 0] < 0.0
    assert np.all(enc_p[:, :, 3:] == 0.0)


def test_dexjoco_tactile_online_wire_roundtrip():
    from touchwam.dexjoco_tactile import (
        CONTACT3_SHAPE,
        DexJoCoTactileHistory,
        resolve_dexjoco_tactile_contract,
        unpack_dexjoco_tactile_packet,
    )
    from touchwam.tactile.registry import REGION_NAMES

    base_contract = {
        "history": 4,
        "future_frames": 8,
        "map_size": 32,
        "fps": 30,
        "region_names": list(REGION_NAMES),
        "sensor_names": ["sharpa_real", "WujiHand2"],
        "observation_encoder": {
            "kind": "unified_tactile_v1",
            "sensors": [{"name": "WujiHand2", "kind": "points", "measured": [True, True, True, False, False, False]}],
        },
    }
    # Pure VA phase-2 checkpoint with only WujiHand2 must NOT auto-enable tactile.
    assert resolve_dexjoco_tactile_contract(base_contract, auto=True) is None
    assert resolve_dexjoco_tactile_contract(base_contract, representation="points", auto=False)["representation"] == "points"

    vat_contract = {
        **base_contract,
        "sensor_names": ["sharpa_real", "WujiHand2", "dexjoco_djtfa2"],
        "observation_encoder": {
            "kind": "unified_tactile_v1",
            "sensors": [
                {"name": "WujiHand2", "kind": "points", "measured": [True, True, True, False, False, False]},
                {"name": "DexJoCoPad", "kind": "matrix", "input_shape": [10, 14], "sensor": "XelaUSkin"},
            ],
        },
    }
    auto_cfg = resolve_dexjoco_tactile_contract(vat_contract, auto=True)
    assert auto_cfg is not None and auto_cfg["representation"] == "contact3"
    assert auto_cfg["encoder_name"] == "DexJoCoPad" and auto_cfg["sensor_name"] == "dexjoco_djtfa2"

    for rep, dual_arm in (("contact3", False), ("contact3", True), ("points", True)):
        n = 32 if dual_arm else 16
        hist = DexJoCoTactileHistory(dual_arm=dual_arm, representation=rep)
        fc = np.zeros((n, 3, *CONTACT3_SHAPE), dtype=np.float32)
        fc[3, 0, 2, 4] = 3.0
        nf = fc.sum(axis=(-2, -1))
        pkt1 = hist.append(0.0, force_canonical=fc, net_force=nf)
        fields1 = unpack_dexjoco_tactile_packet(pkt1, vat_contract)
        assert fields1["tactile_valid"].shape == (4, n)
        assert fields1["tactile_valid"][-1].all() and not fields1["tactile_valid"][:-1].any()
        assert fields1["tactile_maps"].shape == (4, n, 1, 32, 32)
        if rep == "contact3":
            assert fields1["tactile_observation_maps"].shape == (4, n, 3, 10, 14)
        else:
            assert fields1["tactile_observation_maps"].shape == (4, n, 6, 1, 1)


@pytest.mark.skipif(not (RAND_OBJ_ROOT.is_dir() and TACTILE_ROOT.is_dir()), reason="DexJoCo data or tactile not mounted")
@pytest.mark.parametrize("rep,expected_codec,expected_shape,expected_ch", [
    ("contact3", "tactile_contact3_v1", (10, 14), 3),
    ("points", "tactile_points_v1", (1, 1), 6),
])
def test_dexjoco_tactile_real_data_and_mixed_batch_collate(rep, expected_codec, expected_shape, expected_ch):
    from touchwam.data.dexjoco_phase2 import DexJoCoPhase2Mixture
    from touchwam.tactile.regions import collate_regions
    from touchwam.tactile.registry import REGION_NAMES

    stats_path = RAND_OBJ_STATS
    if not stats_path.is_file():
        pytest.skip("Relative stats not present")

    cfg = {
        "type": "dexjoco_phase2",
        "dataset_root": str(RAND_OBJ_ROOT),
        "stats_path": str(stats_path),
        "action_space": "relative",
        "normalize_mode": "quantile",
        "action_mode": "eef",
        "unify_action": True,
        "unify_action_map": list(DEXJOCO_UNIFY_MAP),
        "unify_state_map": list(DEXJOCO_UNIFY_MAP),
        "tasks": ["water_plant", "bimanual_assembly"],
        "tactile_root": str(TACTILE_ROOT),
        "tactile_representation": rep,
    }
    ds = DexJoCoPhase2Mixture.from_config(cfg, split="train")
    assert ds.training_modality == "video_action_tactile"
    assert ds.tactile_codec == expected_codec
    assert ds.tactile_observation_shape == expected_shape

    # Sample single-arm at start=0 (partial history) and dual-arm at start=10 (full history).
    s_single = ds.datasets[0][0]
    s_dual = ds.datasets[1][10]
    assert s_single["tactile_valid"].shape == (4, 16)
    assert s_single["tactile_valid"][-1].all() and not s_single["tactile_valid"][:-1].any()
    assert s_dual["tactile_valid"].shape == (4, 32) and s_dual["tactile_valid"].all()
    assert s_dual["tactile_observation_maps"].shape == (4, 32, expected_ch, *expected_shape)
    assert s_dual["future_tactile_observation_maps"].shape == (32, 32, expected_ch, *expected_shape)
    assert s_dual["future_tactile_context_valid"].shape == (32, 32) and s_dual["future_tactile_context_valid"].all()

    enc_names = ["SharpaWave", "TouchScaleForce", "HumanTouchGlove", "WujiHand2", "DexJoCoPad"]
    sensor_names = ["sharpa_real", "WujiHand2", "dexjoco_djtfa2"]
    collated = collate_regions(
        [s_single, s_dual],
        map_size=32,
        history=4,
        future_frames=8,
        region_names=REGION_NAMES,
        sensor_names=sensor_names,
        codec=expected_codec,
        observation_map_size=expected_shape,
        encoder_names=enc_names,
        future_observation=True,
        future_context=4,
    )
    assert collated["tactile_observation_maps"].shape == (2, 4, 32, expected_ch, *expected_shape)
    assert collated["tactile_layout_present"][0, :16].all() and not collated["tactile_layout_present"][0, 16:].any()
    assert collated["tactile_layout_present"][1].all()


def test_dexjoco_tactile_experiment_config_composition():
    from hydra import compose, initialize_config_dir

    cfg_dir = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        va_cfg = compose(config_name="experiment/posttrain_sim/dexjoco_phase2")
        vat_cfg = compose(config_name="experiment/posttrain_sim/dexjoco_tactile_phase2")

    assert va_cfg.dataloader.tactile_root is None
    assert list(va_cfg.dataloader.expected_modalities) == ["video_action"]

    assert vat_cfg.dataloader.tactile_root is not None
    assert list(vat_cfg.dataloader.expected_modalities) == ["video_action_tactile"]
    assert vat_cfg.dataloader.tactile_representation == "contact3"
    assert vat_cfg.training.initialize_touch_sensor is True
    assert list(vat_cfg.model.architecture.tactile.sensor_names)[-1] == "dexjoco_djtfa2"
    assert vat_cfg.model.architecture.tactile.observation_encoder.sensors[-1].name == "DexJoCoPad"
