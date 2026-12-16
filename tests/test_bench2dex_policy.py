"""IK geometry, the model service contract and tactile history, on the real Sharpa URDF.

BENCH2DEX_ASSETS names a directory holding robot.urdf and active_dof_maps.yml (any
evaluation export or the data's prepared directory); without it these tests skip.
"""

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from benchmarks.bench2dex.policy import ARMS, CAMERAS, ROBOT, TouchWAMPolicy, SharpaKinematics
from benchmarks.bench2dex.runtime import TASKS, TOUCHWAM_VERSION

ASSETS = Path(os.environ.get("BENCH2DEX_ASSETS", "/nonexistent"))
PROMPT = "place the can onto the tray"


@pytest.fixture
def kin():
    if not (ASSETS / "robot.urdf").exists():
        pytest.skip("BENCH2DEX_ASSETS is required")
    return SharpaKinematics(ASSETS / "robot.urdf", ASSETS / "active_dof_maps.yml")


def assets(tmp_path, **metadata):
    for filename in ("robot.urdf", "active_dof_maps.yml"):
        (tmp_path / filename).symlink_to(ASSETS / filename)
    (tmp_path / "benchmark_metadata.json").write_text(json.dumps(
        dict(dict(task_prompts=dict.fromkeys(TASKS, PROMPT)), **metadata)))
    return tmp_path


def sample_q(kin):
    values = {n: np.mean(kin.limits[n]) for n in kin.active}
    for arm in ARMS:
        values.update(zip(arm, [0.2, 0.3, -0.3, -1.0, 0.4, 0.7, -0.2]))
    return np.array([values[n] for n in kin.active])


def test_fk_ik_roundtrip_and_runtime_order(kin):
    from touchwam.data.bench2dex_eef import convert_joints

    q = sample_q(kin)
    target = q.copy()
    target[:7] += np.array([0.03, -0.02, 0.01, 0.03, -0.01, 0.01, 0.02])
    target[27:34] -= 0.02
    expected = convert_joints(target[None], kin.active, kin.fk, kin.hands)[0]
    np.testing.assert_allclose(kin.state(target, kin.active), expected, atol=1e-7)
    order = np.random.default_rng(19).permutation(54)
    names = [kin.active[i] for i in order]
    actual = kin.joint_action(expected, q[order], names)
    np.testing.assert_allclose(kin.state(actual, names), expected, atol=1e-4)
    assert all(d["accepted"] for d in kin.last_diagnostics)
    assert np.max(np.abs(actual - q[order])) < 0.1


def test_unreachable_or_degenerate_pose_holds_arm_and_clips_fingers(kin):
    q = sample_q(kin)
    action = kin.state(q, kin.active)
    action[:3] = [5, 5, 5]
    action[32:38] = 0
    action[9:29] = 100
    actual = kin.joint_action(action, q, kin.active)
    lookup = dict(zip(kin.active, actual))
    original = dict(zip(kin.active, q))
    for arm in ARMS:
        np.testing.assert_allclose([lookup[n] for n in arm], [original[n] for n in arm], atol=1e-6)
    assert kin.ik_failures == 2
    for n in kin.hands[0]:
        assert abs(lookup[n] - kin.limits[n][1]) < 1e-6
    kin.reset()
    assert kin.last_command is None and kin.ik_failures == 0


def test_raw_training_command_is_reconstructed_then_physically_clipped(kin):
    # Recorded task32 commands bend A4 past its -120 degree stop. FK of that
    # command is unreachable under physical bounds even though the simulator
    # accepts joint commands and saturates at the stop.
    q = sample_q(kin)
    arm = ARMS[0]
    command = np.array([-1.844, -0.812, -0.374, -2.370, -0.626, -0.800, 0.070])
    for name, value in zip(arm, command):
        q[kin.active.index(name)] = np.clip(value, *kin.limits[name])
    raw = q.copy()
    raw[kin.active.index("A4")] = command[3]
    target = kin.state(raw, kin.active)
    kin.joint_action(target, q, kin.active)
    assert not kin.last_diagnostics[0]["accepted"]
    fixed = SharpaKinematics(ASSETS / "robot.urdf", ASSETS / "active_dof_maps.yml",
                            command_limits={"A4": [-2.71, kin.limits["A4"][1]]})
    output = fixed.joint_action(target, q, kin.active)
    assert fixed.ik_failures == 0 and fixed.projected_arm_targets == 1
    assert fixed.last_diagnostics[0]["projected_to_physical_limits"]
    for name, value in zip(kin.active, output):
        assert kin.limits[name][0] - 1e-6 <= value <= kin.limits[name][1] + 1e-6
    # Even with train-command reconstruction, genuinely unreachable model
    # poses still hold the previous physical arm target.
    target[:3] = [5, 5, 5]
    held = fixed.joint_action(target, output, kin.active)
    assert not fixed.last_diagnostics[0]["accepted"]
    for name in arm:
        i = kin.active.index(name)
        assert abs(held[i] - output[i]) < 1e-6
    fixed.reset()
    assert fixed.projected_arm_targets == 0 and fixed.last_ik_command is None


def test_invalid_command_bounds_fail_closed(kin):
    for bounds in ({"A4": [0, 1]}, {"A4": [float("nan"), 3]}, {"left_index_DIP": [-3, 3]}):
        with pytest.raises(ValueError, match="command limit|Command limits"):
            SharpaKinematics(ASSETS / "robot.urdf", ASSETS / "active_dof_maps.yml", command_limits=bounds)


def observation(kin, q, prompt=PROMPT, size=16):
    return dict(robot_key=ROBOT, language=prompt, joint_action={"qpos": q, "joint_names": kin.active},
                observation={c: {"rgb": np.zeros((size, size, 3), np.uint8)} for c in CAMERAS})


def test_wire_images_state_and_reset(kin, tmp_path):
    q = sample_q(kin)
    images = {c: np.random.default_rng(i).integers(0, 256, (240, 320, 3), np.uint8) for i, c in enumerate(CAMERAS)}

    class Client:
        resets = 0

        def ping(self):
            return {"representation": "eef"}

        def reset(self):
            self.resets += 1

        def predict_once(self, payload):
            self.payload = payload
            return {"action": kin.state(q, kin.active).tolist()}

    client = Client()
    policy = TouchWAMPolicy(assets(tmp_path), client=client)
    assert not policy.requires_tactile
    obs = dict(observation(kin, q), observation={c: {"rgb": rgb} for c, rgb in images.items()})
    assert policy.get_action(obs).shape == (54,)
    sent = client.payload["images"]
    for wire, camera in zip(("head_camera", "left_wrist_camera", "right_wrist_camera"), CAMERAS):
        decoded = Image.open(io.BytesIO(base64.b64decode(sent[wire])))
        np.testing.assert_array_equal(np.asarray(decoded), images[camera])
    np.testing.assert_allclose(client.payload["state"], kin.state(q, kin.active), atol=1e-6)
    policy.reset_model(seed=42)
    assert client.resets == 1 and policy.t == 0 and policy.kinematics.last_command is None
    with pytest.raises(ValueError, match="instruction differs"):
        policy.get_action(dict(obs, language="wrong task"))


def test_checkpoint_identity_is_bound_to_the_service(kin, tmp_path):
    identity = {"filename": "checkpoint_step_11000.safetensors", "sha256": "test-digest"}
    root = assets(tmp_path, checkpoint_filename=identity["filename"], checkpoint_sha256=identity["sha256"])

    class Client:
        def ping(self):
            return {"representation": "eef", "checkpoint": identity}

    policy = TouchWAMPolicy(root, client=Client(), smoke_hold=True)
    assert policy.get_action(observation(kin, sample_q(kin))).shape == (54,)
    identity["filename"] = "checkpoint_step_6000.safetensors"
    with pytest.raises(ValueError, match="checkpoint differs"):
        TouchWAMPolicy(root, client=Client())


def test_touchwam_requires_its_tactile_service_and_streams_live_history(kin, tmp_path):
    from touchwam.tactile.bench2dex_online import NORMALIZATION, REGIONS, SITES, unpack_observation

    contract = dict(schema="tactile_regions_v1", model_version=TOUCHWAM_VERSION, codec="tactile_intensity_v1",
                    history=4, fps=20, future_stride=4, future_frames=8, map_size=32, prediction="latent",
                    future_clock="dataset",
                    region_names=list(REGIONS), sensor_names=["bench2dex_sim"],
                    observation_encoder=dict(kind="unified_tactile_v1", image_size=224,
                                             sensors=[dict(name="SharpaWave")]))
    root = assets(tmp_path, model_version=TOUCHWAM_VERSION)
    q = sample_q(kin)

    class Client:
        tactile = contract

        def ping(self):
            return {"representation": "eef", "tactile": self.tactile}

        def predict_once(self, payload):
            self.payload = payload
            return {"action": kin.state(q, kin.active)}

        def reset(self):
            pass

    client = Client()
    policy = TouchWAMPolicy(root, client=client)
    assert policy.requires_tactile
    with pytest.raises(ValueError, match="live tactile"):
        policy.get_action(observation(kin, q))
    frame = dict(tacmap={site: np.full((240, 240), 200, np.uint8) for site in SITES})
    for t in range(6):
        policy.get_action(dict(observation(kin, q), tactile=frame, tactile_timestamp_s=t / 20))
    fields = unpack_observation(client.payload["bench2dex_tactile_v1"], contract)
    assert np.asarray(fields["tactile_valid"]).all()
    assert policy.tactile_diagnostics["observation_frames"] == 6
    assert policy.tactile_diagnostics["full_history_frames"] == 3
    policy.reset_model()
    assert policy.tactile_diagnostics["observation_frames"] == 0
    client.tactile = {}
    with pytest.raises(ValueError, match="tactile model service"):
        TouchWAMPolicy(root, client=client)
    client.tactile = dict(contract, model_version="touchwam_v2")
    with pytest.raises(ValueError, match="tactile"):
        TouchWAMPolicy(root, client=client)


def test_chunk_observation_sends_cameras_only_when_the_server_replans(kin, tmp_path, monkeypatch):
    q = sample_q(kin)
    state = kin.state(q, kin.active)

    class Client:
        def __init__(self):
            self.payloads = []

        def ping(self):
            return {"representation": "eef"}

        def reset(self):
            pass

        def predict_once(self, payload):
            self.payloads.append(payload)
            return {"action": state.tolist(), "actions": [state.tolist()] * 4}

    root = assets(tmp_path)
    client = Client()
    policy = TouchWAMPolicy(root, client=client)
    assert policy.needs_camera_observation()
    needed = []
    for _ in range(9):
        needed.append(policy.needs_camera_observation())
        assert policy.get_action(observation(kin, q)).shape == (54,)
    # One request per four executed actions; the steps in between need no images.
    assert needed == [True, False, False, False, True, False, False, False, True]
    assert len(client.payloads) == 3 == policy.server_requests and policy.t == 9
    assert all(p["take_chunk"] is True for p in client.payloads)
    policy.reset_model()
    assert policy.needs_camera_observation() and policy.server_requests == 0

    monkeypatch.setenv("TOUCHWAM_OBSERVATION_STRIDE", "step")
    client = Client()
    policy = TouchWAMPolicy(root, client=client)
    for _ in range(3):
        assert policy.needs_camera_observation()
        policy.get_action(observation(kin, q))
    assert len(client.payloads) == 3 and all("take_chunk" not in p for p in client.payloads)
    monkeypatch.setenv("TOUCHWAM_OBSERVATION_STRIDE", "sometimes")
    with pytest.raises(ValueError, match="TOUCHWAM_OBSERVATION_STRIDE"):
        TouchWAMPolicy(root, client=client)


def test_sync_executor_chunk_matches_stepwise_actions():
    from touchwam.serving.executors import SyncInferenceExecutor

    class Engine:
        calls = 0

        def generate(self, conditions):
            self.calls += 1
            return {"actions": np.arange(32 * 3, dtype=np.float32).reshape(32, 3) + 1000 * self.calls}

    stepwise = SyncInferenceExecutor(Engine(), inference_horizon=16)
    expected = np.stack([stepwise.predict_action({}) for _ in range(32)])
    chunked = SyncInferenceExecutor(Engine(), inference_horizon=16)
    first, second = chunked.predict_chunk({}), chunked.predict_chunk({})
    assert first.shape == (16, 3) and chunked.engine.calls == 2
    np.testing.assert_array_equal(np.concatenate([first, second]), expected)
    # A chunk request after some single steps returns only what is left of that plan.
    mixed = SyncInferenceExecutor(Engine(), inference_horizon=16)
    head = np.stack([mixed.predict_action({}) for _ in range(5)])
    np.testing.assert_array_equal(np.concatenate([head, mixed.predict_chunk({})]), expected[:16])


def test_tactile_is_sampled_only_for_the_frames_a_request_sends(kin, tmp_path):
    from benchmarks.bench2dex.runtime import tactile_gap
    from touchwam.tactile.bench2dex_online import NORMALIZATION, REGIONS, SITES

    contract = dict(schema="tactile_regions_v1", model_version=TOUCHWAM_VERSION, codec="tactile_intensity_v1",
                    history=4, fps=20, future_stride=4, future_frames=8, map_size=32, prediction="latent",
                    future_clock="dataset",
                    region_names=list(REGIONS), sensor_names=["bench2dex_sim"],
                    observation_encoder=dict(kind="unified_tactile_v1", image_size=224,
                                             sensors=[dict(name="SharpaWave")]))
    root = assets(tmp_path, model_version=TOUCHWAM_VERSION)
    q = sample_q(kin)
    state = kin.state(q, kin.active)

    class Client:
        def __init__(self):
            self.packets = []

        def ping(self):
            return {"representation": "eef", "tactile": contract}

        def reset(self):
            pass

        def predict_once(self, payload):
            self.packets.append(payload["bench2dex_tactile_v1"])
            return {"action": state.tolist(), "actions": [state.tolist()] * 16}

    def frame(t):  # a different image every step, so a wrong or stale frame would show
        return dict(tacmap={site: np.full((240, 240), (7 * t + i) % 251, np.uint8) for i, site in enumerate(SITES)})

    def rollout(sample_everything):
        client = Client()
        policy = TouchWAMPolicy(root, client=client)
        sampled = []
        for t in range(40):
            wanted = policy.needs_tactile_observation()
            sampled.append(wanted)
            raw = frame(t) if wanted or sample_everything else None
            policy.get_action(dict(observation(kin, q), tactile=raw, tactile_timestamp_s=t / 20))
        return policy, client, sampled

    every, every_client, _ = rollout(True)
    sparse, sparse_client, sampled = rollout(False)
    # Requests at steps 0, 16 and 32; each needs its own step and the three before it.
    assert [t for t, wanted in enumerate(sampled) if wanted] == [0, 13, 14, 15, 16, 29, 30, 31, 32]
    assert len(sparse_client.packets) == 3
    # The model receives exactly the same tactile history either way.
    assert [p["data"] for p in sparse_client.packets] == [p["data"] for p in every_client.packets]
    assert [p["valid"] for p in sparse_client.packets] == [p["valid"] for p in every_client.packets]
    d = sparse.tactile_diagnostics
    assert (d["observation_frames"], d["skipped_frames"], d["requests"], d["requests_with_full_history"]) == (9, 31, 3, 2)
    assert tactile_gap(d, 40) is None and tactile_gap(every.tactile_diagnostics, 40) is None
    assert "skipped" in tactile_gap(d, 41)
    assert tactile_gap(dict(d, requests_with_full_history=1), 40) == "a model request was sent without a full tactile history"
    assert tactile_gap(dict(every.tactile_diagnostics, full_history_frames=30), 40) == "history was not continuous"
    # A frame that is required cannot be withheld.
    client = Client()
    policy = TouchWAMPolicy(root, client=client)
    with pytest.raises(ValueError, match="live tactile"):
        policy.get_action(dict(observation(kin, q), tactile=None, tactile_timestamp_s=0.0))
