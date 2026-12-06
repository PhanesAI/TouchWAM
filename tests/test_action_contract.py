"""ActionContract: SE(3) chunk geometry, normalization parity with training, regimes, digests, loading.

Pure numpy / CPU. The eef_base_delta tables come from the training-side statistics code
(``finish_group``) so parity is checked against the very functions the reader trains with.
"""
import json

import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from touchwam import pose_delta
from touchwam.data import eef_base_delta as E
from touchwam.data.transforms.normalize import load_mode_stats, stats_block_key
from touchwam.serving.contract import (ActionContract, DimensionGroup, NormTable, contract_from_config)
from touchwam.geometry import se3_chunk

T = 32


# --------------------------------------------------------------------------- fixtures


def pose_rows(n, seed, blocks, width):
    rng = np.random.default_rng(seed)
    out = rng.normal(size=(n, width))
    for b in blocks:
        out[:, b:b + 3] = rng.normal(size=(n, 3)) * 0.3
        out[:, b + 3:b + 9] = se3_chunk.rot6d(Rotation.random(n, random_state=seed + b).as_matrix())
    return out


def near(anchor, n, seed, blocks, scale=0.02):
    """Absolute rows that move a little from ``anchor`` (inside the statistics range)."""
    rng = np.random.default_rng(seed)
    out = np.repeat(anchor[None], n, 0) + rng.normal(size=(n, anchor.shape[0])) * 0.01
    for b in blocks:
        out[:, b:b + 3] = anchor[b:b + 3] + rng.normal(size=(n, 3)) * scale
        r0 = se3_chunk.rot_matrices(anchor[b + 3:b + 9])
        dr = Rotation.from_rotvec(rng.normal(size=(n, 3)) * scale).as_matrix()
        out[:, b + 3:b + 9] = se3_chunk.rot6d(dr @ r0)
    return out


@pytest.fixture(scope="module")
def delta_stats():
    rng = np.random.default_rng(0)
    dp = rng.normal(size=(2000, T, 6)) * 0.03
    dev = np.abs(rng.normal(size=(2000, T, 2))) * 0.02
    state = rng.normal(size=(3000, E.WIDTH))
    action = rng.normal(size=(3000, E.WIDTH))
    state[:, E.GRIPS] = action[:, E.GRIPS] = rng.uniform(0, 1, size=(3000, 2))
    return {"schema": E.SCHEMA, "steps": T, "groups": {"sharpa@20": E.finish_group(dp, dev, state, action, T),
                                                      "*": E.finish_group(dp * 2, dev * 2, state, action, T)}}


@pytest.fixture(scope="module")
def delta_contract(delta_stats):
    return E.action_contract_from_stats(delta_stats, "sharpa@20")


def delta_state(seed=3):
    s = pose_rows(1, seed, (0, 34), E.WIDTH)[0]
    s[E.HANDS] = np.clip(s[E.HANDS], -1, 1)  # inside the finger quantiles (no clipping)
    s[E.GRIPS] = 0.5
    return s


# --------------------------------------------------------------------------- geometry


@pytest.mark.parametrize("blocks,width", [((0,), 10), ((0, 34), 68), ((0, 29), 58)])
def test_compose_inverts_relative_including_nan_slots(blocks, width):
    anchor = pose_rows(1, 1, blocks, width)[0]
    target = pose_rows(T, 2, blocks, width)
    target[5, blocks[0] + 4] = np.nan  # one invalid pose row in the first block
    target[7, 9] = np.nan  # a NaN outside the pose blocks passes through
    rel = se3_chunk.relative(target, anchor, blocks)
    back = se3_chunk.compose(rel, anchor, blocks)
    finite = np.isfinite(target)
    finite[5, blocks[0]:blocks[0] + 9] = False  # one invalid value invalidates its block row
    np.testing.assert_allclose(back[finite], target[finite], atol=1e-9)
    assert np.isnan(back[5, blocks[0]:blocks[0] + 9]).all()  # the whole invalid block row
    assert np.isnan(back[7, 9])
    if len(blocks) > 1:  # other blocks of the invalid row are untouched
        np.testing.assert_allclose(back[5, blocks[1]:blocks[1] + 9], target[5, blocks[1]:blocks[1] + 9], atol=1e-9)
    same = se3_chunk.relative(anchor, anchor, blocks)
    for b in blocks:
        np.testing.assert_allclose(same[b:b + 9], [0, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-12)


def test_invalid_anchor_block_is_nan_and_other_block_survives():
    anchor = pose_rows(1, 4, (0, 34), 68)[0]
    anchor[34 + 2] = np.nan  # right arm absent
    target = pose_rows(4, 5, (0, 34), 68)
    rel = se3_chunk.relative(target, anchor, (0, 34))
    assert np.isnan(rel[:, 34:43]).all() and np.isfinite(rel[:, :9]).all()
    np.testing.assert_allclose(se3_chunk.compose(rel, anchor, (0, 34))[:, :9], target[:, :9], atol=1e-9)


def test_anchor_blocks_follow_a_different_state_layout():
    action = pose_rows(6, 7, (0,), 10)
    state = np.concatenate([np.zeros(5), pose_rows(1, 8, (0,), 9)[0]])  # pose at offset 5 of a 14-D state
    rel = se3_chunk.relative(action, state, (0,), anchor_blocks=(5,))
    np.testing.assert_allclose(se3_chunk.compose(rel, state, (0,), anchor_blocks=(5,)), action, atol=1e-9)
    with pytest.raises(ValueError):
        se3_chunk.relative(action, state, (0,), rotation="flange_right_mul")


def _legacy_relative(target, anchor):  # the pre-refactor eef_base_delta.relative, verbatim
    out = np.asarray(target, np.float64).copy()
    for _, b in E.SIDES:
        a = np.asarray(anchor[b:b + 9], np.float64)
        t = out[:, b:b + 9]
        ok = np.isfinite(t).all(1) & bool(np.isfinite(a).all())
        if not ok.any():
            out[:, b:b + 9] = np.nan
            continue
        r0 = se3_chunk.rot_matrices(a[3:9])
        rt = se3_chunk.rot_matrices(np.where(ok[:, None], t[:, 3:9], se3_chunk.ID6))
        rel = np.concatenate([t[:, :3] - a[:3], se3_chunk.rot6d(rt @ r0.T)], axis=1)
        out[:, b:b + 9] = np.where(ok[:, None], rel, np.nan)
    return out


def test_training_geometry_is_bitwise_unchanged_and_pose_delta_reexports():
    anchor = delta_state()
    target = pose_rows(T, 9, (0, 34), 68)
    target[3, 36] = np.nan
    np.testing.assert_array_equal(E.relative(target, anchor), _legacy_relative(target, anchor))
    assert pose_delta.compose is se3_chunk.compose and pose_delta.relative is se3_chunk.relative
    finite = pose_rows(T, 10, (0, 29), 58)
    a58 = pose_rows(1, 11, (0, 29), 58)[0]
    from touchwam.data import bench2dex_phase2 as B
    np.testing.assert_allclose(B.compose58(B.relative58(finite, a58), a58), finite, atol=1e-9)


# --------------------------------------------------------------------------- normalization tables


def test_stepwise_table_parity_with_training_apply_and_invert(delta_stats, delta_contract):
    g = delta_stats["groups"]["sharpa@20"]["action"]
    q01, q99, clip = (np.asarray(g[k], np.float32).astype(np.float64) for k in ("q01", "q99", "clip"))
    assert clip[E.XYZ].tolist() == [E.REL_CLIP] * 6 and clip[E.ROT].tolist() == [E.REL_CLIP] * 12
    rng = np.random.default_rng(1)
    x = rng.normal(size=(T, E.WIDTH)) * 0.2
    x[:, E.XYZ] *= 10  # far outside: exercises the +-2 clip of the relative pose
    table = delta_contract.action_table
    y = table.normalize(np.pad(x, ((0, 0), (0, 12))))[:, :E.WIDTH]
    np.testing.assert_array_equal(y, E.apply_table(x, q01, q99, clip))
    assert np.abs(y[:, E.XYZ]).max() == pytest.approx(2.0) and np.abs(y[:, E.HANDS]).max() <= 1.0
    for n in (1, 7, T):
        z = rng.uniform(-2, 2, size=(n, 80))
        np.testing.assert_array_equal(table.unnormalize(z)[:, :E.WIDTH], E.invert_table(z[:, :E.WIDTH], q01, q99))
    with pytest.raises(ValueError, match="longer than the 32-step"):
        table.unnormalize(np.zeros((T + 1, 80)))
    with pytest.raises(ValueError, match="longer than the 32-step"):
        delta_contract.from_model(np.zeros((T + 1, 80)), delta_state())


@pytest.mark.parametrize("mode", ["quantile", "minmax", "zscore", "none"])
def test_norm_table_modes_match_training_formula(mode):
    from touchwam.data.utils.normalization import apply_normalization
    rng = np.random.default_rng(2)
    stats = {"q01": -rng.uniform(1, 2, 5), "q99": rng.uniform(1, 2, 5), "min": -np.ones(5) * 3,
             "max": np.ones(5) * 3, "mean": rng.normal(size=5), "std": rng.uniform(0.5, 1.5, 5)}
    table = NormTable.from_stats(mode, stats, width=5)
    x = rng.normal(size=(4, 5)) * 3
    yaml_mode = {"quantile": "quantile", "minmax": "min-max", "zscore": "z-score", "none": None}[mode]
    np.testing.assert_allclose(table.normalize(x), apply_normalization(x, stats, yaml_mode), atol=1e-12)
    inside = x if mode in ("zscore", "none") else np.clip(x, -0.9, 0.9)
    np.testing.assert_allclose(table.unnormalize(table.normalize(inside)), inside, atol=1e-9)


# --------------------------------------------------------------------------- regimes


def test_hybrid_bimanual_eef_base_delta_roundtrip_and_parity(delta_stats, delta_contract):
    c = delta_contract
    assert (c.model_dim, c.action_raw_dim, c.state_raw_dim, c.pose_blocks) == (80, 68, 68, (0, 34))
    assert c.is_relative and c.normalization_layout == "unified_80_stepwise" and c.horizon == T
    assert [g.kind for g in c.groups].count("relative_pose") == 2
    anchor = delta_state()
    target = near(anchor, T, 12, (0, 34))
    y = c.to_model_actions(target, anchor)
    # Training: relative -> apply_table -> scatter (68 -> 80)
    g = delta_stats["groups"]["sharpa@20"]["action"]
    q01, q99, clip = (np.asarray(g[k], np.float32).astype(np.float64) for k in ("q01", "q99", "clip"))
    expected = E.apply_table(E.relative(target, anchor), q01, q99, clip)
    np.testing.assert_allclose(y[:, :68], expected, atol=1e-6)
    assert not y[:, 68:].any() and not c.action_active_mask[68:].any()
    rep, absolute = c.from_model(y, anchor)
    np.testing.assert_allclose(rep, E.invert_table(expected, q01, q99), atol=1e-5)
    np.testing.assert_allclose(absolute, E.compose(rep, anchor), atol=1e-12)
    np.testing.assert_allclose(absolute, target, atol=1e-4)  # unclipped: the chunk comes back
    # proprio: absolute state through the 1-D state table (rot6d identity), scattered
    s = delta_contract.state_table
    proprio, mask = c.to_model_proprio(anchor)
    np.testing.assert_allclose(proprio[:68], E.apply_table(anchor, s.lo[:68], s.hi[:68], s.clip[:68]), atol=1e-6)
    assert mask[:68].all() and not mask[68:].any()


def test_single_arm_robot_in_the_bimanual_contract_keeps_the_right_arm_nan(delta_contract):
    c = delta_contract
    anchor = delta_state()
    anchor[34:68] = np.nan  # a one-arm robot: right slots never valid
    target = near(np.nan_to_num(anchor), T, 13, (0,))
    target[:, 34:] = np.nan
    proprio, mask = c.to_model_proprio(anchor)
    assert not mask[34:].any() and not proprio[34:].any() and mask[:10].all()
    valid = np.isfinite(anchor)
    valid[9] = False  # client says the left gripper reading is invalid
    _, mask = c.to_model_proprio(anchor, valid)
    assert not mask[9]
    y = c.to_model_actions(target, anchor)
    assert np.isfinite(y).all() and not y[:, 34:].any()
    _, absolute = c.from_model(y, anchor)
    assert np.isnan(absolute[:, 34:43]).all() and np.isfinite(absolute[:, :34]).all()
    np.testing.assert_allclose(absolute[:, :9], target[:, :9], atol=1e-4)


def test_absolute_joint_regime_matches_legacy_normalizer(tmp_path):
    from touchwam.serving.model_loader import _build_normalizer
    rng = np.random.default_rng(4)
    stats = {"joint": {"q01": -rng.uniform(1, 2, 7), "q99": rng.uniform(1, 2, 7), "mean": np.zeros(7),
                       "std": np.ones(7), "min": -np.ones(7) * 3, "max": np.ones(7) * 3}}
    np.save(tmp_path / "normalization_stats.npy", stats, allow_pickle=True)
    dl = {"normalize_mode": "quantile", "action_mode": "joint"}
    c = contract_from_config(dl, stats, model_dim=7)
    legacy = _build_normalizer(OmegaConf.create({"dataloader": dl}), str(tmp_path))
    y = rng.uniform(-1, 1, size=(16, 7)).astype(np.float32)
    rep, absolute = c.from_model(y)
    assert rep is absolute and c.representation == "absolute" and c.anchor is None
    np.testing.assert_allclose(absolute, legacy.unnormalize(y), atol=1e-5)
    state = rng.normal(size=7)
    np.testing.assert_allclose(c.to_model_proprio(state)[0], legacy.normalize(state.astype(np.float32)), atol=1e-6)


def test_absolute_eef_unified_regime_with_binary_dims_matches_legacy(tmp_path):
    from touchwam.serving.model_loader import _build_normalizer
    rng = np.random.default_rng(5)
    stats = {"eef": {"mean": rng.normal(size=20), "std": rng.uniform(0.5, 2, 20), "q01": -np.ones(20),
                     "q99": np.ones(20), "min": -np.ones(20), "max": np.ones(20)}}
    np.save(tmp_path / "normalization_stats.npy", stats, allow_pickle=True)
    dl = {"normalize_mode": "z-score", "action_mode": "eef", "unify_action": True,
          "unify_action_map": ["0-9", "32-41"], "binary_action_dims": [9, 19]}
    c = contract_from_config(dl, stats, model_dim=80)
    legacy = _build_normalizer(OmegaConf.create({"dataloader": dl}), str(tmp_path))
    assert c.action_slots == tuple(range(10)) + tuple(range(32, 42))
    assert c.action_active_mask.sum() == 20 and c.binary_dims == (9, 19)
    y = rng.normal(size=(8, 80)).astype(np.float32)
    np.testing.assert_allclose(c.from_model(y)[1], legacy.unnormalize(y), atol=1e-5)
    assert set(np.unique(c.from_model(y)[1][:, [9, 19]])) <= {-1.0, 1.0}
    state = rng.normal(size=20)
    np.testing.assert_allclose(c.to_model_proprio(state)[0], legacy.normalize(state.astype(np.float32)), atol=1e-5)
    # prefix: binary commands stay in the raw +-1 space, the rest normalizes; inactive slots zero
    prefix = c.to_model_actions(c.from_model(y)[1][:3])
    np.testing.assert_allclose(prefix[:, list(c.action_slots)], np.where(
        np.isin(np.arange(20), [9, 19]), np.where(y[:3, list(c.action_slots)] > 0.5, 1, -1),
        y[:3, list(c.action_slots)]), atol=1e-5)
    assert not prefix[:, ~c.action_active_mask].any()


def test_single_arm_relative_eef_regime():
    rng = np.random.default_rng(6)
    stats = {"eef": {"q01": np.tile(-np.r_[np.full(3, .05), np.full(6, .05), 0], (T, 1)) + np.r_[np.zeros(3), se3_chunk.ID6, 0],
                     "q99": np.tile(np.r_[np.full(3, .05), np.full(6, .05), 1], (T, 1)) + np.r_[np.zeros(3), se3_chunk.ID6, 0],
                     "clip": np.r_[np.full(9, 2.0), 1.0]},
             "eef_state": {"q01": -np.ones(10), "q99": np.ones(10)}}
    dl = {"normalize_mode": "quantile", "action_mode": "eef", "action_representation": "chunk_relative",
          "pose_blocks": [0]}
    c = contract_from_config(dl, stats, model_dim=10)
    assert c.is_relative and c.pose_blocks == (0,) and c.horizon == T
    anchor = pose_rows(1, 14, (0,), 10)[0]
    anchor[9] = 0.4
    target = near(anchor, 12, 15, (0,), scale=0.01)
    target[:, 9] = rng.uniform(0, 1, 12)
    _, back = c.from_model(c.to_model_actions(target, anchor), anchor)
    np.testing.assert_allclose(back, target, atol=1e-6)
    with pytest.raises(ValueError, match="anchor"):
        c.from_model(np.zeros((4, 10)))


def test_state_dim_differs_from_action_dim():
    rng = np.random.default_rng(7)
    stats = {"asymmetric_action": {"q01": -np.ones(15), "q99": np.ones(15) * 2},
             "asymmetric_action_state": {"q01": -np.ones(19) * 2, "q99": np.ones(19) * 4}}
    dl = {"normalize_mode": "quantile", "action_mode": "asymmetric_action", "unify_action": True,
          "unify_action_map": ["0-14"], "unify_state_map": ["20-38"]}
    c = contract_from_config(dl, stats, model_dim=80)
    assert (c.action_raw_dim, c.state_raw_dim) == (15, 19)
    state = rng.uniform(-2, 4, 19)
    proprio, mask = c.to_model_proprio(state)
    np.testing.assert_allclose(proprio[20:39], (state + 2) / 6 * 2 - 1, atol=1e-6)
    assert mask[20:39].all() and mask.sum() == 19
    with pytest.raises(ValueError, match="19-D"):
        c.to_model_proprio(np.zeros(15))
    assert c.from_model(np.zeros((4, 80)))[1].shape == (4, 15)


def test_affine_group_roundtrip():
    stats = {"joint": {"q01": -np.ones(4), "q99": np.ones(4)}}
    groups = (DimensionGroup("arm", (0, 1, 2), "absolute"),
              DimensionGroup("grip", slice(3, 4), "affine", affine_scale=0.04, affine_offset=0.0))
    base = contract_from_config({"normalize_mode": "quantile", "action_mode": "joint"}, stats, model_dim=4)
    c = ActionContract(**{**{k: getattr(base, k) for k in (
        "model_dim", "action_raw_dim", "state_raw_dim", "action_slots", "state_slots", "action_table",
        "state_table", "normalize_mode")}, "groups": groups})
    x = np.array([[0.1, -0.2, 0.3, 0.02]])
    np.testing.assert_allclose(c.from_model(c.to_model_actions(x))[1], x, atol=1e-9)
    assert c.from_model(np.ones((1, 4)))[1][0, 3] == pytest.approx(0.04)
    with pytest.raises(ValueError, match="cover"):
        ActionContract(**{**{k: getattr(base, k) for k in (
            "model_dim", "action_raw_dim", "state_raw_dim", "action_slots", "state_slots", "action_table",
            "state_table")}, "groups": groups[:1]})


# --------------------------------------------------------------------------- digest and serialization


def test_contract_sha_binds_statistics_and_survives_serialization(delta_stats, delta_contract, tmp_path):
    again = E.action_contract_from_stats(delta_stats, "sharpa@20", source="phase2/group_sharpa@20")
    assert again.contract_sha == delta_contract.contract_sha  # the source name is not part of the digest
    changed = json.loads(json.dumps(delta_stats))
    changed["groups"]["sharpa@20"]["action"]["q99"][3][0] += 1e-3
    assert E.action_contract_from_stats(changed, "sharpa@20").contract_sha != delta_contract.contract_sha
    pooled = E.action_contract_from_stats(delta_stats, "*")
    assert pooled.contract_sha != delta_contract.contract_sha
    path = delta_contract.save(tmp_path / "action_contract.json")
    loaded = ActionContract.load(path)
    assert loaded.contract_sha == delta_contract.contract_sha
    assert loaded.public_summary()["contract_sha"] == delta_contract.contract_sha
    tampered = json.loads(path.read_text())
    tampered["action_table"]["q99"][0][0] += 0.5
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="digest mismatch"):
        ActionContract.load(path)


# --------------------------------------------------------------------------- checkpoint loading (4 layers)


def write_delta_checkpoint(root, delta_stats, groups=("sharpa@20", "*")):
    """A phase-2 mixture checkpoint dir: config.yaml + normalization package, one source per group."""
    from touchwam.data.utils.normalization_package import save_normalization_package
    sources = {}
    for g in groups:
        cfg = dict(type="snapshot_eef_base_delta", action_mode="eef_base_delta", unify_action=True,
                   normalize_mode="quantile", normalization_layout="unified_80_stepwise", anchor="chunk_start",
                   rotation="base_left_mul", statistics_group=g, num_frames=T + 1)
        sources[f"phase2/group_{g}"] = dict(config=cfg, training_modality="video_action", stats_path=None,
                                            stats_payload=E.group_payload(delta_stats, g))
    save_normalization_package(root, sources)
    OmegaConf.save(OmegaConf.create({"dataloader": {"type": "mixture"}}), root / "config.yaml")
    return root


def test_layer1_2_stats_block_and_width_for_stepwise_layouts(tmp_path, delta_stats):
    from touchwam.serving.model_loader import _infer_raw_dim
    np.save(tmp_path / "normalization_stats.npy", E.group_payload(delta_stats, "sharpa@20"), allow_pickle=True)
    assert stats_block_key("eef_base_delta", "unified_80_stepwise") == "eef"
    assert load_mode_stats(str(tmp_path / "normalization_stats.npy"), "eef_base_delta") is None
    stats = load_mode_stats(str(tmp_path / "normalization_stats.npy"), "eef_base_delta", "unified_80_stepwise")
    assert np.asarray(stats["q01"]).shape == (T, 80)

    class Inner:
        pass
    inner = Inner()
    inner.stats = {"q01": np.zeros((T, 80))}
    assert _infer_raw_dim(inner) == 80  # the width, not the T=32 rows


def test_layer3_legacy_build_normalizer_uses_rowwise_contract(tmp_path, delta_stats, delta_contract):
    from touchwam.serving.model_loader import _build_normalizer
    write_delta_checkpoint(tmp_path, delta_stats)
    from touchwam.serving.model_loader import _resolve_normalization_source
    cfg, stats_dir = _resolve_normalization_source(OmegaConf.load(tmp_path / "config.yaml"), str(tmp_path), "phase2",
                                                   statistics_group="sharpa@20")
    norm = _build_normalizer(cfg, stats_dir)
    y = np.random.default_rng(8).uniform(-2, 2, size=(5, 80))  # a 5-step chunk of a 32-step table
    np.testing.assert_allclose(norm.unnormalize(y), delta_contract.from_model(y, output_space="model")[0])
    assert norm._dst_index.tolist() == list(range(68)) and norm._unify_dim == 80


def test_layer4_statistics_group_resolution_and_unseen_robot_refusal(tmp_path, delta_stats, delta_contract):
    from touchwam.serving.model_loader import _resolve_normalization_source, resolve_action_contract
    write_delta_checkpoint(tmp_path, delta_stats)
    base = OmegaConf.load(tmp_path / "config.yaml")
    cfg, d = _resolve_normalization_source(base, str(tmp_path), None, embodiment={"robot_type": "sharpa", "fps": 20.0})
    assert cfg.normalization_source == "phase2/group_sharpa@20"
    contract = resolve_action_contract(cfg, str(tmp_path), d, model_dim=80, source=cfg.normalization_source)
    assert contract.contract_sha == delta_contract.contract_sha and contract.source == "phase2/group_sharpa@20"
    cfg, _ = _resolve_normalization_source(base, str(tmp_path), "phase2", embodiment="sharpa@20")
    assert cfg.normalization_source == "phase2/group_sharpa@20"
    with pytest.raises(ValueError, match="No dedicated statistics group for robot embodiment 'franka@15'.*--statistics-group"):
        _resolve_normalization_source(base, str(tmp_path), "phase2", embodiment="franka@15")
    cfg, _ = _resolve_normalization_source(base, str(tmp_path), "phase2", statistics_group="*",
                                           embodiment="franka@15")
    assert cfg.normalization_source == "phase2/group_*"
    with pytest.raises(ValueError, match="not one of"):
        _resolve_normalization_source(base, str(tmp_path), "phase2", statistics_group="franka@15")
    with pytest.raises(ValueError, match="requires normalization_source"):
        _resolve_normalization_source(base, str(tmp_path), "phase2")
    with pytest.raises(ValueError, match="holds statistics group"):
        _resolve_normalization_source(base, str(tmp_path), "phase2/group_*", statistics_group="sharpa@20")


def test_action_contract_json_takes_precedence(tmp_path, delta_stats, delta_contract):
    from touchwam.serving.model_loader import _resolve_normalization_source, resolve_action_contract
    write_delta_checkpoint(tmp_path, delta_stats)
    cfg, d = _resolve_normalization_source(OmegaConf.load(tmp_path / "config.yaml"), str(tmp_path), "phase2",
                                           statistics_group="sharpa@20")
    pooled = E.action_contract_from_stats(delta_stats, "*")
    pooled.save(tmp_path / "action_contract.json")
    with pytest.raises(ValueError, match="serves statistics group"):
        resolve_action_contract(cfg, str(tmp_path), d)
    delta_contract.save(tmp_path / "action_contract.json")
    assert resolve_action_contract(cfg, str(tmp_path), d).contract_sha == delta_contract.contract_sha


def test_absolute_checkpoint_without_a_derivable_contract_falls_back(tmp_path):
    from touchwam.serving.model_loader import resolve_action_contract
    cfg = OmegaConf.create({"dataloader": {"normalize_mode": "quantile", "action_mode": "joint"}})
    assert resolve_action_contract(cfg, str(tmp_path)) is None  # no stats: legacy path raises its own error
    assert resolve_action_contract(cfg, str(tmp_path), mode="off") is None
    unnorm = OmegaConf.create({"dataloader": {"normalize_mode": None, "action_mode": "joint", "unify_action": False}})
    assert resolve_action_contract(unnorm, str(tmp_path), model_dim=20) is None  # unnormalized absolute preserves legacy pass-through
    rel = OmegaConf.create({"dataloader": {"normalize_mode": "quantile", "action_mode": "eef_base_delta",
                                           "normalization_layout": "unified_80_stepwise", "unify_action": True}})
    with pytest.raises(ValueError):
        resolve_action_contract(rel, str(tmp_path), mode="off")  # relative never falls back


def test_unnormalized_non_unified_absolute_checkpoint_ignores_unused_stats_file(tmp_path):
    from touchwam.serving.model_loader import resolve_action_contract

    np.save(
        tmp_path / "normalization_stats.npy",
        {"joint": {"q01": -np.ones(7), "q99": np.ones(7)}},
        allow_pickle=True,
    )
    unnorm = OmegaConf.create({"dataloader": {"normalize_mode": None, "action_mode": "joint", "unify_action": False}})
    assert resolve_action_contract(unnorm, str(tmp_path), model_dim=20) is None


def test_single_source_action_contract_json_rejects_mismatched_or_unbound_source(tmp_path, delta_stats):
    from touchwam.serving.model_loader import _resolve_normalization_source, resolve_action_contract

    write_delta_checkpoint(tmp_path, delta_stats)
    cfg, d = _resolve_normalization_source(
        OmegaConf.load(tmp_path / "config.yaml"), str(tmp_path), "phase2", statistics_group="sharpa@20"
    )
    # 1. File stamped with source A refuses request for source B.
    stamped = E.action_contract_from_stats(delta_stats, "sharpa@20", source="phase2/group_other")
    path = stamped.save(tmp_path / "action_contract.json")
    with pytest.raises(ValueError, match="serves source"):
        ActionContract.load(path, source="phase2/group_sharpa@20")
    with pytest.raises(ValueError, match="serves source"):
        resolve_action_contract(cfg, str(tmp_path), d, source="phase2/group_sharpa@20")

    # 2. Unstamped file (source=None) refuses a mixture source request instead of silently applying.
    unstamped = E.action_contract_from_stats(delta_stats, "sharpa@20", source=None)
    unstamped.save(path)
    with pytest.raises(ValueError, match="with no source tag"):
        resolve_action_contract(cfg, str(tmp_path), d, source="phase2/group_sharpa@20")

    # 3. Matching source succeeds.
    matching = E.action_contract_from_stats(delta_stats, "sharpa@20", source="phase2/group_sharpa@20")
    matching.save(path)
    loaded = resolve_action_contract(cfg, str(tmp_path), d, source="phase2/group_sharpa@20")
    assert loaded.contract_sha == matching.contract_sha


def test_unseen_embodiment_error_only_suggests_pooled_star_when_present(tmp_path, delta_stats):
    from touchwam.serving.model_loader import _resolve_normalization_source

    write_delta_checkpoint(tmp_path, delta_stats, groups=("sharpa@20",))
    base = OmegaConf.load(tmp_path / "config.yaml")
    with pytest.raises(ValueError) as exc:
        _resolve_normalization_source(base, str(tmp_path), "phase2", embodiment="franka@15")
    assert "No dedicated statistics group for robot embodiment 'franka@15'" in str(exc.value)
    assert "'*'" not in str(exc.value)


def test_offline_contract_normalizer_preserves_narrower_active_action_mask():
    from types import SimpleNamespace
    import torch

    from touchwam.serving.model_loader import _ContractNormalizer
    from touchwam.models.architectures.base import BaseTouchWAMArchitecture

    stats = {"joint": {"q01": -np.ones(3), "q99": np.ones(3)}}
    base = contract_from_config(
        {"normalize_mode": "quantile", "action_mode": "joint", "unify_action": True, "unify_action_map": ["0-2"]},
        stats,
        model_dim=5,
    )
    # Narrower active mask: slot 1 is mapped but inactive!
    narrow = ActionContract(
        model_dim=5,
        action_raw_dim=3,
        state_raw_dim=3,
        action_slots=(0, 1, 2),
        state_slots=(0, 1, 2),
        action_table=base.action_table,
        state_table=base.state_table,
        action_active=(True, False, True, False, False),
    )
    dummy = SimpleNamespace(normalizer=_ContractNormalizer(narrow), action_dim=5)
    inactive = BaseTouchWAMArchitecture._resolve_inactive_action_dims(dummy, None, torch.device("cpu"))
    assert inactive.tolist() == [False, True, False, True, True]
