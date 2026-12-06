"""Phase-2 Bench2Dex fine-tune: relative-pose geometry, the client's composition of relative chunks,
the unified tactile service contract and the 20 Hz metadata migration.

The policy tests use BENCH2DEX_ASSETS like tests/test_bench2dex_policy.py and skip without it.
"""

import copy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from touchwam import pose_delta
from tests.test_bench2dex_policy import assets, kin, observation, sample_q  # noqa: F401 (fixture)

HANDS = (0, 29)


def random_rows(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in HANDS:
        r = Rotation.random(n, random_state=seed).as_matrix()
        rows += [rng.normal(size=(n, 3)), pose_delta.rot6d(r), rng.normal(size=(n, 20))]
    return np.concatenate(rows, axis=1)


def test_relative_pose_roundtrip_and_identity():
    target, anchor = random_rows(32, 0), random_rows(1, 1)[0]
    rel = pose_delta.relative(target, anchor, HANDS)
    assert np.abs(pose_delta.compose(rel, anchor, HANDS) - target).max() < 1e-9
    same = pose_delta.relative(anchor[None], anchor, HANDS)[0]
    for b in HANDS:
        assert np.allclose(same[b:b + 3], 0) and np.allclose(same[b + 3:b + 9], [1, 0, 0, 0, 1, 0])
    joints = [i for i in range(58) if not any(b <= i < b + 9 for b in HANDS)]
    assert np.array_equal(rel[:, joints], target[:, joints])


def chunk_client(actions):
    class Client:
        def __init__(self):
            self.payloads = []

        def ping(self):
            return {"representation": "eef"}

        def reset(self):
            pass

        def predict_once(self, payload):
            self.payloads.append(payload)
            return {"action": actions[0].tolist(), "actions": actions.tolist()}

    return Client()


@pytest.mark.parametrize("space", ["relative", "absolute"])
def test_client_composes_relative_chunks_with_the_request_state(kin, tmp_path, space):  # noqa: F811
    q = sample_q(kin)
    state = kin.state(q, kin.active).astype(np.float64)
    offsets = kin.offsets
    # "Stay": zero translation and identity rotation (relative) or the state itself (absolute).
    stay = pose_delta.relative(np.repeat(state[None], 4, 0), state, offsets) if space == "relative" else \
        np.repeat(state[None], 4, 0)
    # A relative chunk that also moves 2 cm up on the left hand at its last step.
    stay[-1, offsets[0] + 2] += 0.02
    from benchmarks.bench2dex.policy import TouchWAMPolicy
    policy = TouchWAMPolicy(assets(tmp_path, action_space=space), client=chunk_client(stay))
    seen = []
    policy.kinematics.joint_action = lambda action, q, names: seen.append(np.asarray(action)) or q
    for _ in range(4):
        policy.get_action(observation(kin, q))
    assert len(seen) == 4 and policy.server_requests == 1
    assert np.abs(seen[0] - state).max() < 1e-5
    expected = state.copy()
    expected[offsets[0] + 2] += 0.02
    assert np.abs(seen[-1] - expected).max() < 1e-5


def test_relative_actions_refuse_per_step_requests(kin, tmp_path, monkeypatch):  # noqa: F811
    from benchmarks.bench2dex.policy import TouchWAMPolicy
    monkeypatch.setenv("TOUCHWAM_OBSERVATION_STRIDE", "step")
    with pytest.raises(ValueError, match="chunk requests"):
        TouchWAMPolicy(assets(tmp_path, action_space="relative"), client=chunk_client(np.zeros((1, 54))))


def unified_contract(**change):
    c = dict(schema="tactile_regions_v1", model_version="touchwam_regions_v1", codec="tactile_intensity_v1",
             history=4, fps=20, future_stride=4, future_frames=8, map_size=32, prediction="latent",
             future_clock="dataset rows", sensor_names=["sharpa_real", "bench2dex_sim"],
             region_names=["left.thumb.tip", "right.thumb.tip", "left.index.tip"],
             observation_encoder=dict(kind="unified_tactile_v1", sensors=[{"name": "SharpaWave"}, {"name": "X"}]))
    c.update(change)
    return c


def test_unified_tactile_contract():
    from touchwam.tactile.bench2dex_online import validate_contract
    regions, sensors, encoders = validate_contract(unified_contract(), ["right.thumb.tip", "left.thumb.tip"],
                                                   normalization={"ignored": True})
    assert regions.tolist() == [1, 0] and sensors.tolist() == [1, 1] and encoders.tolist() == [0, 0]
    for change in (dict(future_stride=2), dict(fps=30), dict(prediction="maps"), dict(history=3)):
        with pytest.raises(ValueError):
            validate_contract(unified_contract(**change), ["left.thumb.tip"])


def test_phase2_metadata_migration_moves_only_the_fps():
    from touchwam.models.architectures.touchwam.bench2dex_migration import POLICY_PHASE2, validate_metadata
    old = dict(fps=30, future_clock="dataset", prediction="latent", future_stride=4, history=4,
               observation_encoder=dict(kind="unified_tactile_v1"))
    meta = dict(model_version="touchwam_regions_v1", tactile_spec=json.dumps(old))
    target = copy.deepcopy(old)
    target["fps"] = 20
    audit = validate_metadata(meta, dict(meta, tactile_spec=json.dumps(target)), POLICY_PHASE2)
    assert audit["target_tactile_spec"]["fps"] == 20
    bad = dict(target, future_stride=2)
    with pytest.raises(ValueError, match="future_stride"):
        validate_metadata(meta, dict(meta, tactile_spec=json.dumps(bad)), POLICY_PHASE2)
    with pytest.raises(ValueError, match="identity"):
        validate_metadata(meta, dict(meta, model_version="other", tactile_spec=json.dumps(target)), POLICY_PHASE2)


@pytest.mark.parametrize("reader", ["bench2dex_touchwam_native", "bench2dex_touchwam_phase2"])
def test_server_composes_the_three_bench2dex_cameras(reader):
    """The phase-2 reader trains on the same three-camera canvas as the native one; a server that
    treated it as single-view fed the stretched head camera alone (multi-view eval near 0 %)."""
    from omegaconf import OmegaConf

    from touchwam.serving.obs_preprocess import ObsPreprocessor
    cfg = OmegaConf.create(dict(dataloader=dict(type=reader), inference=dict(height=384, width=320)))
    pre = ObsPreprocessor.from_cfg(cfg)
    assert pre.multiview and pre.camera_layout == ["cam_stereo_left", "cam_wrist_left", "cam_wrist_right"]


# --------------------------------------------------------------------------- named hand slots


def table_manifest(robot_key):
    """A per-task release manifest of ``robot_key`` with the hand joints in the slot table's order."""
    from touchwam.data.bench2dex_embodiment import _ranges
    from touchwam.data.bench2dex_phase2 import SLOT_TABLE
    rows = json.loads(SLOT_TABLE.read_text())["robots"][robot_key]["sides"]
    k = [len(rows["left"]), len(rows["right"])]
    front = _ranges(list(range(9)) + list(range(10, 10 + k[0])) + list(range(34, 43)) + list(range(44, 44 + k[1])))
    emb = dict(robot_key=robot_key, hand_dofs=k, unify_action_map=front,
               hand_slot_semantics="front_aligned_active_joints",
               sides={s: dict(hand_joints=[r[0] for r in rows[s]]) for s in ("left", "right")})
    return dict(unify_action_map=front, embodiment=emb), rows


def test_named_slots_follow_the_table_and_release_mode_is_unchanged():
    from touchwam.data.bench2dex_phase2 import Layout
    from touchwam.data.utils.unify_action import parse_unify_spec
    manifest, rows = table_manifest("multi_ur5_schunk_hand_with_flange")
    release = Layout(manifest)
    assert release.unify_map == manifest["unify_action_map"] and (release.sign == 1).all()
    named = Layout(manifest, "named")
    dst = parse_unify_spec(named.unify_map)
    k = len(rows["left"])
    assert dst[:9].tolist() == list(range(9)) and dst[9 + k:18 + k].tolist() == list(range(34, 43))
    assert dst[9:9 + k].tolist() == [10 + r[1] for r in rows["left"]]
    assert dst[18 + k:].tolist() == [44 + r[1] for r in rows["right"]]
    assert named.sign[9:9 + k].tolist() == [r[2] for r in rows["left"]]
    assert (named.sign[named.pose] == 1).all() and (named.sign == -1).any()
    x = np.random.default_rng(0).normal(size=(5, named.raw_dim))
    assert np.array_equal(named.signed(named.signed(x)), x)


def test_every_bench2dex_robot_has_a_valid_named_layout():
    from touchwam.data.bench2dex_phase2 import SHARPA, SLOT_TABLE, Layout
    for robot in json.loads(SLOT_TABLE.read_text())["robots"]:
        if robot == SHARPA:
            continue
        layout = Layout(table_manifest(robot)[0], "named")
        assert layout.raw_dim == 18 + sum(len(v) for v in json.loads(SLOT_TABLE.read_text())["robots"][robot]["sides"].values())


def test_named_slots_refuse_a_release_with_other_joints():
    from touchwam.data.bench2dex_phase2 import Layout
    manifest, _ = table_manifest("multi_panda_with_allegro")
    manifest["embodiment"]["sides"]["left"]["hand_joints"] = list(reversed(manifest["embodiment"]["sides"]["left"]["hand_joints"]))
    with pytest.raises(ValueError, match="slot table joints differ"):
        Layout(manifest, "named")


def test_client_applies_the_joint_sign_to_proprio_and_actions(kin, tmp_path):  # noqa: F811
    q = sample_q(kin)
    state = kin.state(q, kin.active).astype(np.float64)
    sign = np.ones(len(state))
    sign[[10, 12, 40]] = -1                     # hand joints of both hands
    model_view = state * sign
    stay = pose_delta.relative(np.repeat(model_view[None], 2, 0), model_view, kin.offsets)
    from benchmarks.bench2dex.policy import TouchWAMPolicy
    client = chunk_client(stay)
    policy = TouchWAMPolicy(assets(tmp_path, action_space="relative", raw_joint_sign=sign.astype(int).tolist()),
                           client=client)
    seen = []
    policy.kinematics.joint_action = lambda action, q, names: seen.append(np.asarray(action)) or q
    policy.get_action(observation(kin, q))
    assert np.abs(np.asarray(client.payloads[0]["state"]) - model_view).max() < 1e-6
    assert np.abs(seen[0] - state).max() < 1e-5
    bad = sign.copy()
    bad[0] = -1
    with pytest.raises(ValueError, match="only flip hand joints"):
        TouchWAMPolicy(assets(tmp_path / "x", action_space="relative", raw_joint_sign=bad.astype(int).tolist())
                      if (tmp_path / "x").mkdir() is None else None, client=chunk_client(stay))


def test_named_slot_map_survives_hydra_overrides():
    """A bare "12" in a Hydra list override becomes the int 12 and no longer equals the map."""
    from omegaconf import OmegaConf

    from touchwam.data.bench2dex_phase2 import Layout
    layout = Layout(table_manifest("multi_ur5_schunk_hand_with_flange")[0], "named")
    cfg = OmegaConf.from_dotlist([f"m=[{','.join(layout.unify_map)}]"])
    assert list(cfg.m) == layout.unify_map


def test_min_max_joint_range_keeps_rare_motion_and_centres_constant_joints():
    from touchwam.data.bench2dex_phase2 import _range
    v = np.zeros((1000, 3))
    v[:, 0] = 0.2                      # constant joint
    v[:5, 1] = 0.9                     # rests at 0, moves in 0.5 % of the frames
    v[:, 2] = np.linspace(-1, 1, 1000)
    lo, hi = _range(v, "min_max")
    assert np.allclose([lo[0], hi[0]], [-0.3, 0.7])
    assert hi[1] == 0.9 and lo[1] == 0.0
    assert np.allclose([lo[2], hi[2]], [-1, 1])
    qlo, qhi = _range(v, "quantile")
    assert qhi[1] == 0.0               # the old band lost the motion
