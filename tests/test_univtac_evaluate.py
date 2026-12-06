"""CPU checks for causal tactile deployment, bounded IK and honest eval counts."""

import json
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from omegaconf import OmegaConf
from safetensors.numpy import save_file
import torch

from benchmarks.univtac.evaluate import EvaluationOutOfMemory, _save, inspect_inputs, parser, run_episodes, summarize
from benchmarks.univtac.evaluate import main as evaluate_main
from benchmarks.univtac.policy import (
    FrankaInverseKinematics, InverseKinematicsError, Policy, UniVTACObservationAdapter, rotation_from_6d,
)
from touchwam.data.transforms.multiview import format_prompt_for_inference
from touchwam.data.univtac import CAMERA_LAYOUT, TACTILE_SENSOR
from touchwam.data.utils.franka_kinematics import FrankaKinematics
from touchwam.tactile.registry import REGION_NAMES
from tests.test_univtac_kinematics import panda_urdf


@pytest.fixture
def kinematics(panda_urdf):
    tree = ET.parse(panda_urdf)
    limits = [(-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -.0698),
              (-2.8973, 2.8973), (-.0175, 3.7525), (-2.8973, 2.8973)]
    for joint, (lower, upper) in zip(tree.getroot().findall("joint"), limits):
        ET.SubElement(joint, "limit", lower=str(lower), upper=str(upper))
    tree.write(panda_urdf)
    return FrankaKinematics(panda_urdf)


@pytest.fixture
def joint8():
    return np.array([0.1, .3, -.1, -1.5, .1, 1.8, .7, .02], dtype=np.float32)


@pytest.fixture
def cfg(kinematics):
    return OmegaConf.create({
        "dataloader": {"type": "univtac", "modality": "visuotactile", "num_frames": 33,
                       "multiview": True, "camera_layout": list(CAMERA_LAYOUT), "height": 96, "width": 64,
                       "unify_action": True, "unify_action_map": ["34-43"],
                       "urdf_path": str(kinematics.urdf_path)},
        "model": {"architecture": {"tactile": {
            "history": 4, "future_frames": 8, "future_stride": 3, "fps": 30,
            "rgb_enabled": True, "rgb_map_size": 16,
            "region_names": list(REGION_NAMES), "sensor_names": ["other", TACTILE_SENSOR],
            "observation_encoder": {"image_size": 24, "sensors": [{"name": "GelSightMini", "kind": "image"}]},
        }}},
    })


def observation(joints, value=255):
    def rgb(color):
        return np.broadcast_to(np.array(color, dtype=np.uint8), (20, 30, 3)).copy()
    return {"observation": {"head": {"rgb": rgb([20, 40, 60])}, "wrist": {"rgb": rgb([80, 100, 120])}},
            "tactile": {"left_tactile": {"rgb_marker": rgb([value, 0, 0])},
                        "right_tactile": {"rgb_marker": rgb([0, 0, value])}},
            "embodiment": {"joint": torch.tensor(np.r_[joints, joints[-1]])}}


def test_rotation_projection_and_degenerate_rejection():
    matrix = rotation_from_6d([2, 0, 0, .4, 3, 0])
    np.testing.assert_allclose(matrix, np.eye(3))
    with pytest.raises(ValueError, match="parallel"):
        rotation_from_6d([1, 0, 0, 2, 0, 0])
    with pytest.raises(ValueError, match="finite"):
        rotation_from_6d([np.nan] * 6)


def test_ik_reaches_nearby_pose_and_preserves_gripper_metres(kinematics, joint8):
    desired = joint8 + np.array([.03, -.02, .01, -.02, .02, .02, -.01, -.007])
    target = kinematics.to_eef10(desired)
    solver = FrankaInverseKinematics(kinematics)
    result = solver.solve(target, joint8)
    np.testing.assert_allclose(kinematics.to_eef10(result)[:9], target[:9], atol=5e-4)
    assert result[7] == pytest.approx(desired[7], abs=1e-7)
    assert np.all(result[:7] >= solver.lower) and np.all(result[:7] <= solver.upper)


def test_ik_refuses_unreachable_targets_and_unified_model_output(kinematics, joint8):
    target = kinematics.to_eef10(joint8)
    target[:3] = 5
    with pytest.raises(InverseKinematicsError, match="rejected"):
        FrankaInverseKinematics(kinematics, max_nfev=30).solve(target, joint8)
    with pytest.raises(ValueError, match="EEF10"):
        FrankaInverseKinematics(kinematics).solve(np.zeros(80), joint8)


def test_live_history_matches_causal_dataset_clock_and_right_layout(cfg, kinematics, joint8):
    adapter = UniVTACObservationAdapter(cfg, kinematics, source_fps=10)
    first = adapter.encode(observation(joint8), "insert the peg")
    assert first["tactile_maps"].shape == (1, 4, 2, 3, 16, 16)
    assert first["tactile_observation_maps"].shape == (1, 4, 2, 3, 24, 24)
    assert first["tactile_valid"][0, :, 0].tolist() == [False, False, False, True]
    assert first["tactile_maps"][0, -1, 0, 0].eq(1).all()
    assert first["tactile_maps"][0, -1, 0, 1:].eq(0).all()
    assert first["tactile_sensor_ids"].tolist() == [[1, 1]]
    assert first["tactile_encoder_ids"].tolist() == [[0, 0]]
    assert not any(key.startswith("future_") for key in first)
    np.testing.assert_allclose(first["state"], kinematics.to_eef10(joint8))
    pixels = np.asarray(first["image"])
    assert np.all(pixels[:64] == [20, 40, 60])
    assert np.all(pixels[64:, :32] == 0)
    assert np.all(pixels[64:, 32:] == [80, 100, 120])
    second = adapter.encode(observation(joint8, value=0), "insert the peg")
    assert second["timestamp_s"] == .1
    assert second["tactile_valid"].all()
    assert second["tactile_maps"][0, :3, 0, 0].eq(1).all()
    # Black is observed data, not missing tactile contact/availability.
    assert second["tactile_maps"][0, 3].eq(0).all()
    adapter.reset()
    reset = adapter.encode(observation(joint8, value=0), "insert the peg")
    assert reset["timestamp_s"] == 0
    assert reset["tactile_valid"][0, :, 0].tolist() == [False, False, False, True]


@pytest.mark.parametrize("field", ["wrist", "left_tactile", "right_tactile"])
def test_required_live_camera_and_tactile_are_never_replaced(cfg, kinematics, joint8, field):
    obs = observation(joint8)
    del obs["observation" if field == "wrist" else "tactile"][field]
    adapter = UniVTACObservationAdapter(cfg, kinematics, source_fps=10)
    with pytest.raises(ValueError, match="missing"):
        adapter.encode(obs, "insert")


def test_optical_depth_cannot_silently_replace_rgb(cfg, kinematics, joint8):
    obs = observation(joint8)
    obs["tactile"]["left_tactile"]["rgb_marker"] = np.zeros((20, 30), dtype=np.float32)
    with pytest.raises(ValueError, match="uint8 RGB"):
        UniVTACObservationAdapter(cfg, kinematics, source_fps=10).encode(obs, "insert")


def test_policy_sends_one_joint_command_through_existing_task_api(cfg, kinematics, joint8):
    policy = Policy.__new__(Policy)
    policy.adapter = UniVTACObservationAdapter(cfg, kinematics, source_fps=10)
    policy.ik = FrankaInverseKinematics(kinematics)
    encoded = []
    policy.model = SimpleNamespace(predict_action=lambda obs: encoded.append(obs) or kinematics.to_eef10(joint8))
    commands = []
    task = SimpleNamespace(instruction="insert", device="cpu",
                           take_action=lambda command, action_type: commands.append((command, action_type)) or (True, False))
    assert policy.eval(task, observation(joint8)) is False
    assert len(commands) == 1 and commands[0][1] == "qpos"
    assert commands[0][0].shape == (8,)
    assert encoded[0]["tactile_valid"][0, -1].all()


def test_relative_targets_use_one_measured_anchor_until_replan_and_reset(cfg, kinematics, joint8):
    cfg.dataloader.action_mode = "eef_base_delta"
    cfg.dataloader.unify_action_map = ["0-9"]
    policy = Policy.__new__(Policy)
    policy.adapter = UniVTACObservationAdapter(cfg, kinematics, source_fps=10)
    targets, anchors = [], []

    def predict_chunk(encoded):
        anchors.append(encoded["state"].copy())
        return np.array([[.01, 0, 0, 1, 0, 0, 0, 1, 0, -1],
                         [.02, 0, 0, 1, 0, 0, 0, 1, 0, 1]], np.float32)

    policy.model = SimpleNamespace(reset=lambda: None, predict_chunk=predict_chunk)
    policy.ik = SimpleNamespace(reset=lambda: None, solve=lambda action, joints: targets.append(action.copy()) or joints)
    task = SimpleNamespace(device="cpu", instruction="insert the peg", take_action=lambda *a, **kw: (True, False))
    policy.reset()
    moved = joint8.copy()
    moved[0] += .3
    for joints in (joint8, moved, moved):
        policy.eval(task, observation(joints))
    assert len(anchors) == 2
    np.testing.assert_allclose(targets[0][:3], anchors[0][:3] + [.01, 0, 0], atol=1e-6)
    np.testing.assert_allclose(targets[1][:3], anchors[0][:3] + [.02, 0, 0], atol=1e-6)
    np.testing.assert_allclose(targets[2][:3], anchors[1][:3] + [.01, 0, 0], atol=1e-6)
    assert [target[9] for target in targets] == [-1, 1, -1]
    policy.reset()
    policy.eval(task, observation(joint8))
    assert len(anchors) == 3
    np.testing.assert_allclose(targets[-1], targets[0], atol=1e-6)


def test_policy_keeps_umt5_and_decoder_off_the_gpu_through_the_loader(cfg, kinematics, monkeypatch):
    from touchwam.serving import engine, executors, model_loader, policy as deploy_policy, server

    architecture = object()
    loaded = {}

    def load(checkpoint, **options):
        loaded.update(options)
        return cfg, architecture

    def make_engine(config, *, architecture):
        assert config.optimization.decode_video is False
        assert config.optimization.prompt_embed_file == "/run/prompt_embeds.safetensors"
        return architecture

    monkeypatch.setattr(model_loader, "load_from_checkpoint_dir", load)
    monkeypatch.setattr(server, "merge_deploy_cfg", OmegaConf.merge)
    monkeypatch.setattr(engine, "JointInferenceEngine", make_engine)
    monkeypatch.setattr(executors, "resolve_execution_config", lambda cfg: None)
    monkeypatch.setattr(deploy_policy, "TouchWAMPolicy", lambda *args, **kwargs: object())
    policy = Policy({"checkpoint": "unused", "checkpoint_name": "checkpoint_step_10000.safetensors",
                     "device": "cuda:0", "prompt_embed_file": "/run/prompt_embeds.safetensors", "dataset_fps": 10})
    assert loaded == dict(device="cuda:0", ckpt_name="checkpoint_step_10000.safetensors", text_encoder_device=None,
                          prompt_embed_file="/run/prompt_embeds.safetensors", offload_vae_decoder=True)
    assert policy.placement["decoder_offloaded"] is True


class FakeTask:
    def __init__(self):
        self.cfg = SimpleNamespace(step_lim=2)
        self.cleaned = []
        self.plan_success = True
    def reset(self, seed, instructions=None):
        self.seed, self.instruction = seed, "insert"
        self.take_action_cnt = self.step_count = 0
        self.eval_success = False
    def _get_observations(self):
        return {}
    def check_early_stop(self):
        return False
    def clean_cache(self, result):
        self.cleaned.append(result)


class FakePolicy:
    def reset(self):
        pass
    def eval(self, task, observation):
        if task.seed == 12:
            raise InverseKinematicsError("unreachable")
        task.take_action_cnt += 1
        task.step_count += 1
        task.eval_success = task.seed == 10


def test_rollouts_bound_seeds_and_count_ik_errors_as_unsuccessful():
    task = FakeTask()
    records = run_episodes(task, FakePolicy(), episodes=3, start_seed=10, instructions=["insert"])
    assert [record["status"] for record in records] == ["success", "failed", "error"]
    assert [record["seed"] for record in records] == [10, 11, 12]
    assert summarize(records)["success_rate"] == pytest.approx(1 / 3)
    assert summarize(records)["error_episodes"] == 1
    assert summarize([])["success_rate"] is None
    assert task.cleaned == ["success", "failed", "error"]


def test_nonadvancing_policy_does_not_loop_forever():
    policy = SimpleNamespace(reset=lambda: None, eval=lambda task, obs: None)
    records = run_episodes(FakeTask(), policy, episodes=1, start_seed=1, instructions=["insert"])
    assert records[0]["status"] == "error"
    assert "did not advance" in records[0]["error"]


def test_oom_saves_failed_seed_releases_memory_and_leaves_remaining_unattempted():
    task = FakeTask()
    saved, released = [], []

    def oom(*args):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 40 MiB")

    policy = SimpleNamespace(reset=lambda: None, eval=oom,
                             release_episode_memory=lambda: released.append(task.seed))
    with pytest.raises(EvaluationOutOfMemory, match="Seed 10"):
        run_episodes(task, policy, episodes=100, start_seed=10, instructions=["insert"],
                     on_episode=lambda records: saved.extend(records))
    assert len(saved) == 1 and saved[0]["status"] == "error"
    assert saved[0]["stop_reason"] == "out_of_memory"
    assert summarize(saved, 100)["pending_episodes"] == 99
    assert released == [10] and task.cleaned == ["error"]


def test_policy_episode_memory_release_clears_partial_vae_cache(monkeypatch):
    events = []
    policy = Policy.__new__(Policy)
    policy.reset = lambda: events.append("reset")
    policy.model = SimpleNamespace(engine=SimpleNamespace(architecture=SimpleNamespace(
        video_backbone=SimpleNamespace(vae=SimpleNamespace(model=SimpleNamespace(
            clear_cache=lambda: events.append("vae")))))))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    policy.release_episode_memory()
    assert events == ["reset", "vae", "empty"]


def test_expert_rejects_are_explicit_and_not_reported_as_policy_success():
    task = FakeTask()
    task.play_once = lambda: None
    task.check_success = lambda: False
    task.plan_success = False
    records = run_episodes(task, FakePolicy(), episodes=2, start_seed=10, instructions=["insert"], expert_check=True)
    assert [record["status"] for record in records] == ["expert_rejected", "expert_rejected"]
    summary = summarize(records)
    assert summary["evaluated_episodes"] == 0
    assert summary["expert_rejected_episodes"] == 2
    assert summary["success_rate"] is None


def test_progress_uses_requested_denominator_and_keeps_completed_rate_separate():
    records = [{"status": "success"}, {"status": "setup_error"}, {"status": "error"}]
    summary = summarize(records, requested_episodes=100)
    assert summary["success_rate"] == .01
    assert summary["success_rate_denominator"] == 100
    assert summary["completed_success_rate"] == pytest.approx(1 / 3)
    assert summary["pending_episodes"] == 97
    assert summary["setup_error_episodes"] == 1
    assert summary["error_episodes"] == 2
    assert summarize([], 100)["success_rate"] == 0
    with pytest.raises(ValueError, match="smaller"):
        summarize(records, 2)


def test_failed_pre_move_does_not_call_policy_or_skip_seed():
    task = FakeTask()
    task.plan_success = False
    policy = SimpleNamespace(reset=lambda: pytest.fail("Failed setup must not reach policy"))
    records = run_episodes(task, policy, episodes=2, start_seed=10, instructions=["insert"])
    assert [record["seed"] for record in records] == [10, 11]
    assert all(record["status"] == "setup_error" and record["actions"] == 0 for record in records)
    assert all(record["setup_attempts"] == 1 for record in records)
    assert summarize(records, 2)["error_episodes"] == 2
    assert task.cleaned == ["setup_error", "setup_error"]


def test_failed_motion_is_an_error_and_stops_rollout():
    task = FakeTask()

    def fail_motion(task, observation):
        task.take_action_cnt += 1
        task.plan_success = False

    policy = SimpleNamespace(reset=lambda: None, eval=fail_motion)
    records = run_episodes(task, policy, episodes=1, start_seed=10, instructions=["insert"])
    assert records[0]["status"] == "error"
    assert records[0]["error_phase"] == "policy"
    assert records[0]["actions"] == 1


def test_interruption_is_saved_before_propagating():
    task = FakeTask()
    saved = []

    def interrupt(*args):
        raise KeyboardInterrupt

    policy = SimpleNamespace(reset=lambda: None, eval=interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_episodes(task, policy, episodes=100, start_seed=10, instructions=["insert"],
                     on_episode=lambda records: saved.extend(records))
    assert len(saved) == 1 and saved[0]["status"] == "interrupted"
    assert summarize(saved, 100)["pending_episodes"] == 99
    assert task.cleaned == ["interrupted"]


def test_video_encoder_failure_is_not_counted_as_success():
    task = FakeTask()
    task.cfg.video_frequency = 2
    task.video_handler = SimpleNamespace(ffmpeg=SimpleNamespace(returncode=1))
    records = run_episodes(task, FakePolicy(), episodes=1, start_seed=10, instructions=["insert"])
    assert records[0]["status_before_cleanup"] == "success"
    assert records[0]["status"] == "error"
    assert summarize(records, 1)["success_rate"] == 0


def test_native_task_metadata_can_be_saved(tmp_path):
    result = tmp_path / "results.json"
    _save(result, {"task_metadata": {"index": np.int64(3), "pose": np.array([1., 2.])},
                   "video": tmp_path / "episode.mp4"})
    saved = json.loads(result.read_text())
    assert saved["task_metadata"] == {"index": 3, "pose": [1., 2.]}
    assert saved["video"] == str(tmp_path / "episode.mp4")


def main_with(args):
    argv = ["--checkpoint", str(args.checkpoint), "--univtac-root", str(args.univtac_root),
            "--write-prompts", str(args.write_prompts)]
    return evaluate_main(argv)


def test_inspection_requires_every_task_prompt_in_the_embed_file(cfg, kinematics, tmp_path, monkeypatch):
    from touchwam.serving import prompt_embeds

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    OmegaConf.save(cfg, ckpt / "config.yaml")
    save_file({"sample": np.zeros(1)}, ckpt / "checkpoint_step_2.safetensors")
    np.save(ckpt / "normalization_stats.npy", {"eef": {}, "eef_state": {}, "univtac_metadata": {
        "kinematics": kinematics.metadata(), "source_fps": 10}})
    sim = tmp_path / "sim"
    for directory in ("envs", "instructions", "task_config"):
        (sim / directory).mkdir(parents=True)
    (sim / "envs/insert_hole.py").write_text("")
    (sim / "instructions/insert_hole.json").write_text(json.dumps({"seen": ["insert"]}))
    (sim / "task_config/clean.yml").write_text(
        "observations:\n  camera: [rgb]\n  embodiment: [joint]\n  tactile: [rgb_marker]\nsensor_type: gsmini\n"
    )
    (ckpt / "prompt_embeds.safetensors").write_bytes(b"read through the fake below")
    rows = {"": None}
    monkeypatch.setattr(prompt_embeds, "load_prompt_embeds", lambda path: SimpleNamespace(rows=rows))
    args = parser().parse_args(["--checkpoint", str(ckpt), "--univtac-root", str(sim), "--check"])
    with pytest.raises(ValueError, match="lacks 1 task prompts"):
        inspect_inputs(args)
    rows[format_prompt_for_inference("insert")] = None
    assert inspect_inputs(args)["prompt_embed_file"] == str(ckpt / "prompt_embeds.safetensors")


def test_cpu_inspection_pins_weight_and_urdf_and_rejects_pretraining(cfg, kinematics, tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    OmegaConf.save(cfg, ckpt / "config.yaml")
    for step in (2, 10):
        save_file({"sample": np.zeros(1)}, ckpt / f"checkpoint_step_{step}.safetensors")
    stats = {"eef": {}, "eef_state": {}, "univtac_metadata": {
        "kinematics": kinematics.metadata(), "source_fps": 10,
    }}
    np.save(ckpt / "normalization_stats.npy", stats)
    sim = tmp_path / "sim"
    for directory in ("envs", "instructions", "task_config"):
        (sim / directory).mkdir(parents=True)
    (sim / "envs/insert_hole.py").write_text("")
    (sim / "instructions/insert_hole.json").write_text(json.dumps({"seen": ["insert"]}))
    (sim / "task_config/clean.yml").write_text(
        "observations:\n  camera: [rgb]\n  embodiment: [joint]\n  tactile: [rgb_marker]\nsensor_type: gsmini\n"
    )
    args = parser().parse_args(["--checkpoint", str(ckpt), "--univtac-root", str(sim), "--check"])
    with pytest.raises(FileNotFoundError):
        inspect_inputs(args)  # Precomputed prompts are the default; online T5 must be asked for.
    args.write_prompts = tmp_path / "prompts.txt"
    assert main_with(args) == 0
    prompts = args.write_prompts.read_text().splitlines()
    assert prompts == [format_prompt_for_inference("insert")]
    args.write_prompts = None
    args.text_encoder_device = "cpu"
    result = inspect_inputs(args)
    assert result["prompt_embed_file"] is None
    assert set(result["evaluator_sha256"]) == {"evaluate.py", "policy.py", "franka_kinematics.py"}
    assert result["checkpoint_name"] == "checkpoint_step_10.safetensors"
    assert result["simulator_runtime_checked"] is False
    assert result["modality"] == "video_action_tactile"
    assert result["requested_episodes"] == 100
    assert result["seeds"] == list(range(1000000, 1000100))
    assert result["inference_horizon"] == 16
    assert result["ik"]["max_joint_step_rad"] == .35
    assert result["livestream"] == 2
    args.checkpoint_name = "../checkpoint_step_2.safetensors"
    with pytest.raises(ValueError, match="basename"):
        inspect_inputs(args)
    args.checkpoint_name = None
    stats["univtac_metadata"]["kinematics"]["urdf_sha256"] = "different"
    np.save(ckpt / "normalization_stats.npy", stats)
    with pytest.raises(ValueError, match="URDF differs"):
        inspect_inputs(args)
    cfg.dataloader.type = "touchwam_mixture"
    OmegaConf.save(cfg, ckpt / "config.yaml")
    with pytest.raises(ValueError, match="fine-tuned"):
        inspect_inputs(args)


def test_cpu_inspection_supports_canonical_model_safetensors(cfg, kinematics, tmp_path):
    ckpt = tmp_path / "released_ckpt"
    ckpt.mkdir()
    OmegaConf.save(cfg, ckpt / "config.yaml")
    save_file({"sample": np.zeros(1)}, ckpt / "model.safetensors")
    stats = {
        "eef": {},
        "eef_state": {},
        "univtac_metadata": {"kinematics": kinematics.metadata(), "source_fps": 10},
    }
    (ckpt / "normalization_stats.json").write_text(json.dumps(stats))
    sim = tmp_path / "sim"
    for directory in ("envs", "instructions", "task_config"):
        (sim / directory).mkdir(parents=True)
    (sim / "envs/insert_hole.py").write_text("")
    (sim / "instructions/insert_hole.json").write_text(json.dumps({"seen": ["insert"]}))
    (sim / "task_config/clean.yml").write_text(
        "observations:\n  camera: [rgb]\n  embodiment: [joint]\n  tactile: [rgb_marker]\nsensor_type: gsmini\n"
    )
    args = parser().parse_args(
        ["--checkpoint", str(ckpt), "--univtac-root", str(sim), "--text-encoder-device", "cpu", "--check"]
    )
    assert inspect_inputs(args)["checkpoint_name"] == "model.safetensors"
    args_explicit = parser().parse_args(
        [
            "--checkpoint", str(ckpt),
            "--checkpoint-name", "model.safetensors",
            "--univtac-root", str(sim),
            "--text-encoder-device", "cpu",
            "--check",
        ]
    )
    assert inspect_inputs(args_explicit)["checkpoint_name"] == "model.safetensors"
