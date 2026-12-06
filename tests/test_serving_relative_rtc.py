"""Serving a chunk-relative checkpoint: compose once per chunk, sync step == chunk, async + RTC timing, wire v2.

A fake architecture stands in for the model (it emits normalized chunks and honours the RTC prefix the
way ``generate_three_stream`` does: the first ``prefix_length`` rows are the frozen prefix); everything
else -- engine, executors, policy, server request handling -- is the production code.
"""
import logging
import threading
import time
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from omegaconf import OmegaConf

from touchwam.data import eef_base_delta as E
from touchwam.serving.contract import ActionContract
from touchwam.serving.engine import JointInferenceEngine
from touchwam.serving.policy import TouchWAMPolicy
from touchwam.serving.server import ERR_CONTRACT_MISMATCH, ERR_PROTOCOL, PolicyServer, WireContractError
from tests.test_action_contract import delta_state, near
from tests.test_action_normalization import _TinyScheduler

H = 12  # generated chunk length (num_frames - 1); the step-wise table covers 32


@pytest.fixture(scope="module")
def contract():
    rng = np.random.default_rng(0)
    dp = rng.normal(size=(2000, 32, 6)) * 0.03
    dev = np.abs(rng.normal(size=(2000, 32, 2))) * 0.02
    state, action = rng.normal(size=(3000, 68)), rng.normal(size=(3000, 68))
    state[:, E.GRIPS] = action[:, E.GRIPS] = rng.uniform(0, 1, size=(3000, 2))
    stats = {"schema": E.SCHEMA, "steps": 32, "groups": {"sharpa@20": E.finish_group(dp, dev, state, action, 32)}}
    return E.action_contract_from_stats(stats, "sharpa@20")


class FakeArchitecture:
    """Normalized chunks per call; background calls can be gated to control inference latency."""

    def __init__(self, contract, gated=False):
        self.action_contract = contract
        self.normalizer = "legacy-normalizer"  # must be detached by the engine
        self.video_scheduler = _TinyScheduler()
        self.action_scheduler = _TinyScheduler()
        self.calls = []
        self.gates = []
        self.gated = gated
        self.lock = threading.Lock()

    def apply_compile_optimizations(self, cfg):
        pass

    def attach_normalizer(self, normalizer):
        self.normalizer = normalizer

    def gate(self, i):
        while len(self.gates) <= i:
            self.gates.append(threading.Event())
        return self.gates[i]

    def generate(self, schedule, prompt, *, proprio=None, action_num_frames=33, active_action_mask=None,
                 action_prefix=None, prefix_length=0, **kwargs):
        with self.lock:
            i = len(self.calls)
            self.calls.append(dict(proprio=None if proprio is None else proprio.numpy().copy(),
                                   active=None if active_action_mask is None else active_action_mask.numpy().copy(),
                                   prefix=None if action_prefix is None else action_prefix.numpy().copy(),
                                   prefix_length=prefix_length))
            gate = self.gate(i)
        if self.gated and i > 0:
            assert gate.wait(10), "test gate never opened"
        rng = np.random.default_rng(100 + i)
        y = rng.uniform(-0.6, 0.6, size=(action_num_frames - 1, self.action_contract.model_dim)).astype(np.float32)
        y[:, ~self.action_contract.action_active_mask] = 0
        if action_prefix is not None:
            y[:prefix_length] = action_prefix[0, :prefix_length].numpy()
        return {"video": None, "actions": y}


def make_engine(contract, gated=False, **inference):
    cfg = OmegaConf.create({"inference": {"denoise_steps": 2, "denoise_mode": "sync", "num_frames": H + 1,
                                          **inference}})
    arch = FakeArchitecture(contract, gated=gated)
    return JointInferenceEngine(cfg=cfg, architecture=arch), arch


def states(n, seed=3):
    """A moving robot: the left wrist drifts 1 cm per step (so every request has another anchor)."""
    base = delta_state(seed)
    out = []
    for t in range(n):
        s = base.copy()
        s[0] += 0.01 * t
        s[35] -= 0.005 * t
        out.append(s)
    return out


def obs(state):
    return {"state": state, "prompt": "pick"}


# --------------------------------------------------------------------------- engine


def test_engine_composes_once_against_the_request_state(contract):
    engine, arch = make_engine(contract)
    assert arch.normalizer is None  # no second unnormalization
    s0 = states(1)[0]
    result = engine.generate({"observation": {"state": s0}, "prompt": "pick"})
    y = result["actions_normalized"]
    rep, absolute = contract.from_model(y, s0)
    np.testing.assert_array_equal(result["actions"], absolute)
    np.testing.assert_array_equal(result["actions_model"], rep)
    np.testing.assert_array_equal(result["anchor_raw"], s0)
    assert result["contract_sha"] == contract.contract_sha and result["actions"].shape == (H, 68)
    np.testing.assert_array_equal(arch.calls[0]["proprio"], contract.to_model_proprio(s0)[0])
    np.testing.assert_array_equal(arch.calls[0]["active"], contract.action_active_mask)
    with pytest.raises(ValueError, match="anchor"):
        engine.generate({"observation": {}, "prompt": "pick"})


def test_engine_refuses_a_chunk_longer_than_the_stepwise_table(contract):
    with pytest.raises(ValueError, match="step-wise normalization covers 32"):
        make_engine(contract, num_frames=34)


# --------------------------------------------------------------------------- sync: step == chunk


def test_sync_step_and_chunk_modes_return_identical_absolute_actions(contract):
    traj = states(24)
    stepper = TouchWAMPolicy(make_engine(contract)[0], {}, {"mode": "sync", "inference_horizon": 8})
    step_actions = [stepper.predict_action(obs(traj[t])) for t in range(24)]
    chunker = TouchWAMPolicy(make_engine(contract)[0], {}, {"mode": "sync", "inference_horizon": 8})
    chunk_actions = []
    t = 0
    while t < 24:  # a chunk client observes only at replans
        chunk = chunker.predict(obs(traj[t]), take_chunk=True)
        chunk_actions.extend(chunk["actions"])
        assert chunk["chunk_offset"] == 0 and chunk["action_space"] == "absolute"
        t += len(chunk["actions"])
    np.testing.assert_array_equal(np.stack(step_actions), np.stack(chunk_actions))
    # every chunk was composed against the state of its own request (steps 0, 8, 16)
    plan = stepper._executor.plan
    np.testing.assert_array_equal(plan.anchor_raw, traj[16])
    assert plan.created_step == 16


# --------------------------------------------------------------------------- async + RTC


def wait_done(executor):
    deadline = time.monotonic() + 10
    while not executor._pending.future.done():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def rtc_policy(contract):
    engine, arch = make_engine(contract, gated=True)
    policy = TouchWAMPolicy(engine, {}, {"mode": "async", "inference_horizon": 8, "inference_delay_steps": 3,
                                    "rtc": True})
    return policy, arch, policy._executor


def run_until_launch(policy, executor, traj):
    """Steps 0..4 run the first plan; step 5 (3 actions left before the horizon) launches the prefetch."""
    out = [policy.predict(obs(traj[t])) for t in range(6)]
    assert executor._pending is not None and executor._pending.launch_step == 5
    assert executor._pending.launch_offset == 5 and executor._pending.prefix_length == 3
    return out


def test_rtc_prefix_is_reanchored_to_the_launch_state(contract):
    traj = states(12)
    policy, arch, ex = rtc_policy(contract)
    first = run_until_launch(policy, ex, traj)
    plan_a = ex.plan
    deadline = time.monotonic() + 10
    while len(arch.calls) < 2:  # the background call records its inputs before waiting on its gate
        assert time.monotonic() < deadline
        time.sleep(0.005)
    launch = arch.calls[1]
    assert launch["prefix_length"] == 3 and launch["prefix"].shape == (1, H, 80)
    expected = contract.to_model_prefix(plan_a.actions_abs[5:8], traj[5])
    np.testing.assert_array_equal(launch["prefix"][0, :3], expected)
    assert not launch["prefix"][0, 3:].any() and not launch["prefix"][0, :, 68:].any()
    # The prefix is NOT the old chunk's own normalized rows: they are relative to the old anchor.
    assert not np.allclose(expected, plan_a.actions_normalized[5:8], atol=1e-3)
    np.testing.assert_array_equal(launch["proprio"], contract.to_model_proprio(traj[5])[0])
    assert [r["chunk_id"] for r in first] == [plan_a.chunk_id] * 6
    arch.gate(1).set()
    wait_done(ex)
    for t in (6, 7):
        policy.predict(obs(traj[t]))
    switched = policy.predict(obs(traj[8]))
    plan_b = ex.plan
    assert switched["chunk_id"] == plan_b.chunk_id != plan_a.chunk_id and switched["chunk_offset"] == 3
    # The new chunk was composed against the launch state; its frozen prefix reproduces what ran meanwhile.
    np.testing.assert_array_equal(plan_b.anchor_raw, traj[5])
    assert plan_b.created_step == 5
    np.testing.assert_allclose(plan_b.actions_abs[:3], plan_a.actions_abs[5:8], atol=2e-4)
    policy.shutdown()


def test_rtc_early_result_is_held_until_the_prefix_has_run(contract):
    traj = states(12)
    policy, arch, ex = rtc_policy(contract)
    run_until_launch(policy, ex, traj)
    plan_a = ex.plan
    arch.gate(1).set()
    wait_done(ex)  # ready after 0 elapsed steps < d = 3
    held = [policy.predict(obs(traj[t])) for t in (6, 7)]
    assert [(r["chunk_id"], r["chunk_offset"]) for r in held] == [(plan_a.chunk_id, 6), (plan_a.chunk_id, 7)]
    np.testing.assert_array_equal(held[0]["action"], plan_a.actions_abs[6])
    adopted = policy.predict(obs(traj[8]))  # elapsed == d: switch, skipping the d executed actions
    assert adopted["chunk_offset"] == 3 and adopted["chunk_id"] != plan_a.chunk_id
    np.testing.assert_array_equal(adopted["action"], ex.plan.actions_abs[3])
    assert ex.stats["last_skip_steps"] == 3 and ex.stats["deadline_misses"] == 0
    policy.shutdown()


def test_rtc_late_result_skips_elapsed_actions_and_keeps_the_launch_anchor(contract, caplog):
    traj = states(14)
    policy, arch, ex = rtc_policy(contract)
    run_until_launch(policy, ex, traj)
    plan_a = ex.plan
    # Not ready at elapsed = d: the old plan keeps running past its horizon (8) on its reserve.
    late = [policy.predict(obs(traj[t])) for t in (6, 7, 8, 9)]
    assert [r["chunk_offset"] for r in late] == [6, 7, 8, 9] and {r["chunk_id"] for r in late} == {plan_a.chunk_id}
    arch.gate(1).set()
    wait_done(ex)
    with caplog.at_level(logging.WARNING):
        adopted = policy.predict(obs(traj[10]))  # elapsed = 5 > d = 3
    assert "missed its deadline" in caplog.text
    assert adopted["chunk_offset"] == 5 and ex.stats["deadline_misses"] == 1
    np.testing.assert_array_equal(ex.plan.anchor_raw, traj[5])  # composed against state(t1), not state(10)
    _, expected = contract.from_model(ex.plan.actions_normalized, traj[5])
    np.testing.assert_array_equal(adopted["action"], expected[5])
    policy.shutdown()


def test_rtc_blocks_only_when_the_old_plan_is_exhausted(contract):
    traj = states(14)
    policy, arch, ex = rtc_policy(contract)
    run_until_launch(policy, ex, traj)
    plan_a = ex.plan
    for t in range(6, 12):  # launch_offset 5 + elapsed 7 = 12 = H_old: every old action is spent
        assert policy.predict(obs(traj[t]))["chunk_id"] == plan_a.chunk_id
    timer = threading.Timer(0.2, arch.gate(1).set)
    timer.start()
    started = time.monotonic()
    adopted = policy.predict(obs(traj[12]))
    assert time.monotonic() - started >= 0.15  # blocked for the result
    assert adopted["chunk_id"] != plan_a.chunk_id and adopted["chunk_offset"] == 7
    assert ex.stats["last_skip_steps"] == 7 and ex.stats["deadline_misses"] == 1
    policy.shutdown()


def test_rtc_needs_a_contract_and_async_mode(contract):
    engine, _ = make_engine(contract)
    with pytest.raises(ValueError, match="requires inference_mode='async'"):
        TouchWAMPolicy(engine, {}, {"mode": "sync", "rtc": True})
    legacy = SimpleNamespace(action_contract=None, generate=lambda c: None)
    with pytest.raises(ValueError, match="action contract"):
        TouchWAMPolicy(legacy, {}, {"mode": "async", "rtc": True})


# --------------------------------------------------------------------------- wire v2


def make_server(contract):
    engine, _ = make_engine(contract)
    server = object.__new__(PolicyServer)
    server.engine = engine
    server.readiness_token = None
    server._init_policy = lambda: None
    server._policy = TouchWAMPolicy(engine, {}, {"mode": "sync", "inference_horizon": 8})
    server._obs_preprocessor = SimpleNamespace(preprocess=lambda x: x)
    server._request_count, server._total_latency = 0, 0.0
    return server


def test_wire_v2_pong_and_response_fields(contract):
    server = make_server(contract)
    pong = server._pong_message()
    assert pong["protocol_version"] == 2 and pong["action_contract"]["contract_sha"] == contract.contract_sha
    assert pong["action_contract"]["representation"] == "chunk_relative"
    s = states(1)[0]
    # Legacy v1 client (no protocol_version) MUST be refused on a chunk_relative checkpoint so it
    # cannot compose relative deltas a second time on top of server-composed absolute actions.
    with pytest.raises(WireContractError) as err:
        server.predict(obs(s))
    assert err.value.code == ERR_PROTOCOL
    assert server._policy._executor.plan is None and server._request_count == 0
    v2 = server.predict({**obs(s), "protocol_version": 2, "contract_sha": contract.contract_sha})
    plan = server._policy._executor.plan
    np.testing.assert_allclose(v2["action"], plan.actions_abs[0])
    assert v2["action_space"] == "absolute" and v2["chunk_offset"] == 0 and v2["contract_sha"] == contract.contract_sha
    model = server.predict({**obs(s), "protocol_version": 2, "output_space": "model",
                            "contract_sha": contract.contract_sha})
    assert model["action_space"] == "chunk_relative" and model["chunk_id"] == v2["chunk_id"]
    np.testing.assert_allclose(model["action"], plan.actions_model[1])


def test_wire_v1_client_remains_allowed_for_absolute_contracts():
    from touchwam.serving.contract import contract_from_config

    stats = {"joint": {"q01": -np.ones(7), "q99": np.ones(7)}}
    abs_contract = contract_from_config({"normalize_mode": "quantile", "action_mode": "joint"}, stats, model_dim=7)
    server = make_server(abs_contract)
    out = server.predict({"state": np.zeros(7, dtype=np.float32), "prompt": "pick"})
    assert out["action_space"] == "absolute" and out["contract_sha"] == abs_contract.contract_sha


def test_served_action_space_follows_the_training_representation(contract):
    from touchwam.serving.model_loader import served_action_space

    def cfg(**dl):
        return OmegaConf.create({"dataloader": dl})

    dexjoco = cfg(type="dexjoco_phase2", action_space="relative", action_mode="eef")
    univtac = cfg(type="univtac", action_mode="eef_base_delta")
    # Not composed on the server (no contract, or an absolute one): the relative targets go out as they are.
    assert served_action_space(dexjoco, SimpleNamespace(is_relative=False)) == "chunk_relative"
    assert served_action_space(univtac, None) == "chunk_relative"
    assert served_action_space({"dataloader": {"action_representation": "chunk_relative"}}) == "chunk_relative"
    # A chunk_relative contract is composed to absolute targets before it leaves the server.
    assert served_action_space(univtac, contract) == "absolute"
    assert served_action_space(cfg(action_mode="joint"), None) == "absolute"
    assert served_action_space(cfg(type="dexjoco_phase2", action_space="absolute", action_mode="eef"), None) == "absolute"
    assert served_action_space(OmegaConf.create({}), None) == "absolute"


def test_uncomposed_relative_checkpoint_is_labelled_chunk_relative():
    from touchwam.serving.contract import contract_from_config

    stats = {"joint": {"q01": -np.ones(7), "q99": np.ones(7)}}
    abs_contract = contract_from_config({"normalize_mode": "quantile", "action_mode": "joint"}, stats, model_dim=7)
    server = make_server(abs_contract)
    server.engine.architecture.repr_contract = {"representation": "eef", "action_space": "chunk_relative"}
    out = server.predict({"state": np.zeros(7, dtype=np.float32), "prompt": "pick", "take_chunk": True})
    assert out["action_space"] == "chunk_relative"
    assert server._pong_message()["action_space"] == "chunk_relative"


def test_default_deploy_yaml_disables_dit_cache(contract):
    from touchwam.serving.server import _load_deploy_yaml

    cfg = _load_deploy_yaml()
    assert cfg.optimization.dit_cache.enabled is False
    # Must initialize JointInferenceEngine without raising on dit_cache.
    cfg.inference.num_frames = H + 1
    engine = JointInferenceEngine(cfg=cfg, architecture=FakeArchitecture(contract))
    assert engine._dit_cache is None


def test_engine_rejects_rtc_on_architecture_with_var_kwargs_but_no_action_prefix(contract):
    class LegacyVarKwargsArch:
        def __init__(self):
            self.action_contract = contract
            self.normalizer = None
            self.video_scheduler = _TinyScheduler()
            self.action_scheduler = _TinyScheduler()

        def apply_compile_optimizations(self, cfg):
            pass

        def attach_normalizer(self, n):
            self.normalizer = n

        def generate(self, schedule, prompt, **extra_pipeline_inputs):
            return {"video": None, "actions": np.zeros((H, 80), dtype=np.float32)}

    cfg = OmegaConf.create({"inference": {"denoise_steps": 2, "denoise_mode": "sync", "num_frames": H + 1}})
    engine = JointInferenceEngine(cfg=cfg, architecture=LegacyVarKwargsArch())
    with pytest.raises(ValueError, match="does not take an RTC action_prefix"):
        engine.generate({
            "observation": {"state": states(1)[0]},
            "prompt": "pick",
            "action_prefix": np.zeros((3, 80), dtype=np.float32),
            "prefix_length": 3,
        })


def test_static_fp8_calibration_fn_runs_through_engine(contract):
    from touchwam.serving.server import _build_static_fp8_calibration_fn

    engine, arch = make_engine(contract)
    calib_fn = _build_static_fp8_calibration_fn(engine)
    calib_fn(0)
    calib_fn(1)
    assert len(arch.calls) == 2


def test_static_fp8_calibration_uses_cached_prompts_and_proprio_attr():
    from touchwam.serving.server import _build_static_fp8_calibration_fn

    seen = []

    class CachedPromptArch:
        action_contract = None
        normalizer = None
        uses_proprioception = True
        action_dim = 12
        video_scheduler = _TinyScheduler()
        action_scheduler = _TinyScheduler()

        def apply_compile_optimizations(self, cfg):
            pass

        def normalize_deploy_proprio(self, proprio):
            return proprio

        def generate(self, schedule, prompt, *, proprio=None, prompt_embed_cache=None, **kwargs):
            assert prompt in prompt_embed_cache
            assert proprio is not None and proprio.shape == (12,)
            seen.append((prompt, proprio.shape))
            return {"video": None, "actions": np.zeros((H, 12), dtype=np.float32)}

    cfg = OmegaConf.create({"inference": {"denoise_steps": 2, "denoise_mode": "sync", "num_frames": H + 1}})
    engine = JointInferenceEngine(cfg=cfg, architecture=CachedPromptArch())
    engine._prompt_embed_cache = {"pick up the red block": object()}
    calib_fn = _build_static_fp8_calibration_fn(engine)
    calib_fn(0)
    calib_fn(1)
    assert seen == [("pick up the red block", (12,)), ("pick up the red block", (12,))]


def test_regional_touchwam_rtc_and_static_fp8_calibration(contract, monkeypatch):
    """Real RegionalTouchWAMArchitecture accepts RTC action_prefix and runs static FP8 calibration."""
    import copy
    import torch

    from touchwam.serving.server import _build_static_fp8_calibration_fn
    from touchwam.models import build_architecture
    from touchwam.models.architectures.base import BaseTouchWAMArchitecture
    from touchwam.tactile.registry import REGION_NAMES
    from tests.test_touchwam import VideoBackbone, tiny_config

    monkeypatch.setattr(
        BaseTouchWAMArchitecture,
        "_init_video_backbone",
        lambda self, cfg: setattr(self, "video_backbone", VideoBackbone(dim=32, num_layers=3, num_heads=4)),
    )

    def _make_regional_arch(obs_enc_cfg=None, prediction="maps"):
        arch_cfg = tiny_config()
        arch_cfg["action_dim"] = contract.model_dim
        arch_cfg["state_dim"] = contract.model_dim
        arch_cfg["tactile"].update(
            codec="tactile_intensity_v1",
            prediction=prediction,
            map_size=16,
            patch_size=8,
            region_names=list(REGION_NAMES),
            sensor_names=["other", "bench2dex_sim"],
            palm_mode="auto",
            palm_dropout=0.0,
            history_dropout=0.0,
        )
        if obs_enc_cfg is not None:
            arch_cfg["tactile"]["observation_encoder"] = obs_enc_cfg
        arch = build_architecture("touchwam_regions", arch_cfg)
        arch.set_dtype_device(torch.float32, torch.device("cpu"))
        arch.init_training_schedulers()
        arch.video_backbone._scheduler = copy.deepcopy(arch.action_scheduler)
        arch.action_contract = contract
        arch.eval()
        return arch

    # 1. Plain regional model: RTC action_prefix accepted by JointInferenceEngine + calibration works.
    arch = _make_regional_arch()
    cfg = OmegaConf.create({
        "inference": {"denoise_steps": 2, "denoise_mode": "sync", "num_frames": H + 1, "height": 32, "width": 32}
    })
    engine = JointInferenceEngine(cfg=cfg, architecture=arch)
    s0 = states(1)[0]
    out = engine.generate({
        "observation": {"state": s0},
        "prompt": "pick",
        "first_frame_image": None,
        "action_prefix": np.zeros((3, contract.model_dim), dtype=np.float32),
        "prefix_length": 3,
    })
    assert out["actions"].shape == (H, 68)

    calib_fn = _build_static_fp8_calibration_fn(engine)
    calib_out = calib_fn(0)
    assert calib_out["actions"].shape == (H, 68)

    # 2. Unified tactile encoder (latent prediction) with sensor 0 missing latent stats -> picks sensor 1!
    uni_arch = _make_regional_arch(
        obs_enc_cfg={
            "kind": "unified_tactile_v1",
            "initialization": "random",
            "settings": {"width": 16, "heads": 2, "local_depth": 1, "global_depth": 1, "out_width": 16},
            "sensors": [
                {"name": "UnmeasuredPad", "kind": "matrix", "input_shape": [4, 4]},
                {"name": "MeasuredPad", "kind": "matrix", "input_shape": [4, 4]},
            ],
        },
        prediction="latent",
    )
    uni_arch.touch_v2.observation_encoder.latent_mean[0].fill_(float("nan"))
    uni_engine = JointInferenceEngine(cfg=cfg, architecture=uni_arch)
    uni_out = _build_static_fp8_calibration_fn(uni_engine)(0)
    assert uni_out["actions"].shape == (H, 68)


def test_serving_profile_forces_compile_disabled_even_when_custom_deploy_yaml_omits_it(tmp_path, monkeypatch):
    from touchwam.serving import server as server_mod

    custom_deploy = tmp_path / "custom_deploy.yaml"
    custom_deploy.write_text("server:\n  host: 127.0.0.1\n  port: 9999\n", encoding="utf-8")
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    captured = {}

    def fake_build_server_from_config(cfg, ckpt_dir, device, ckpt_name, readiness_token):
        training_cfg = OmegaConf.create({"optimization": {"compile": {"enabled": True}}})
        merged = server_mod.merge_deploy_cfg(training_cfg, cfg)
        captured["deploy_compile"] = OmegaConf.select(cfg, "optimization.compile.enabled", default=None)
        captured["merged_compile"] = OmegaConf.select(merged, "optimization.compile.enabled", default=None)
        return SimpleNamespace(cfg=merged, engine=SimpleNamespace(), run=lambda host, port: None)

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(server_mod, "_log_attention_backends", lambda logger: None)
    monkeypatch.setattr(server_mod, "build_server_from_config", fake_build_server_from_config)
    monkeypatch.setattr("touchwam.serving.runtime.attach_serving_runtime", lambda *a, **kw: _NoopCtx())

    server_mod.main(["--config", str(custom_deploy), "--ckpt-dir", str(ckpt_dir), "--profile", "bf16"])
    assert captured["deploy_compile"] is False
    assert captured["merged_compile"] is False


def test_wire_v2_refuses_unsafe_requests_before_advancing_the_executor(contract):
    server = make_server(contract)
    s = states(1)[0]
    with pytest.raises(WireContractError) as err:
        server.predict({**obs(s), "output_space": "model"})  # v1 client asking for deltas
    assert err.value.code == ERR_PROTOCOL
    with pytest.raises(WireContractError) as err:
        server.predict({**obs(s), "protocol_version": 2, "contract_sha": "0" * 64})
    assert err.value.code == ERR_CONTRACT_MISMATCH
    with pytest.raises(WireContractError) as err:
        server.predict({**obs(s), "protocol_version": 2, "state_valid": [0.5] * 68})
    assert err.value.code == ERR_PROTOCOL
    assert server._policy._executor.plan is None and server._request_count == 0  # nothing ran
    ok = server.predict({**obs(s), "protocol_version": 2, "contract_sha": contract.contract_sha,
                         "state_valid": [True] * 68})
    assert ok["contract_sha"] == contract.contract_sha


def test_server_refuses_a_contract_sha_when_serving_without_one():
    server = object.__new__(PolicyServer)
    server.engine = SimpleNamespace(architecture=SimpleNamespace())
    server.readiness_token = None
    assert server._pong_message()["action_contract"] is None
    with pytest.raises(WireContractError):
        server._wire_request({"contract_sha": "abc", "protocol_version": 2})
    assert server._wire_request({"protocol_version": 2, "output_space": "model"})[1] == "model"


# --------------------------------------------------------------------------- prediction recording


def test_recording_keeps_contract_provenance(tmp_path, contract):
    from touchwam.serving.prediction_recording import PredictionRecorder
    from tests.test_prediction_recording import CKPT, NAMES, obs as rec_obs, prediction

    recorder = PredictionRecorder(tmp_path, checkpoint=CKPT, region_names=NAMES, queue_size=1)
    anchor = delta_state()
    anchor[34:] = np.nan  # one-arm robot: NaN slots stay NaN, they are not an error
    y = contract.to_model_actions(near(np.nan_to_num(anchor), 32, 4, (0,)), anchor)
    rep, absolute = contract.from_model(y, anchor)
    result = dict(prediction(), actions=absolute, actions_abs=absolute, actions_model=rep, anchor_raw=anchor,
                  actions_normalized=y, contract_sha=contract.contract_sha)
    recorder.observe(rec_obs(0))
    recorder.prediction(rec_obs(0), result)
    recorder.close()
    path = next(tmp_path.rglob("records.h5"))
    with h5py.File(path) as h:
        group = h["predictions/000000"]
        assert group.attrs["contract_sha"] == contract.contract_sha
        np.testing.assert_array_equal(group["anchor_raw"][()], anchor)
        np.testing.assert_array_equal(group["actions_abs"][()], absolute)
        np.testing.assert_array_equal(group["actions_model"][()], rep)
    bad = PredictionRecorder(tmp_path / "strict", checkpoint=CKPT, region_names=NAMES, queue_size=1)
    with pytest.raises(ValueError, match="Nonfinite"):
        bad.prediction(rec_obs(0), dict(prediction(), actions=absolute))  # legacy result: NaN is a fault
    bad.close()


# --------------------------------------------------------------------------- Bench2Dex client


def test_bench2dex_client_relies_on_a_v2_server_and_composes_only_for_old_servers(contract):
    from benchmarks.bench2dex.policy import TouchWAMPolicy

    policy = object.__new__(TouchWAMPolicy)
    policy.action_space = "relative"
    policy.kinematics = SimpleNamespace(raw_dim=58, offsets=(0, 29))
    summary = dict(contract.public_summary(), action_raw_dim=58, pose_blocks=[0, 29])
    policy.server_contract = policy._server_action_contract({"protocol_version": 2, "action_contract": summary})
    assert not policy.client_composes
    assert policy._wire_fields() == {"protocol_version": 2, "contract_sha": contract.contract_sha}
    policy.server_contract = policy._server_action_contract({"representation": "eef"})  # pre-v2 server
    assert policy.server_contract is None and policy.client_composes and policy._wire_fields() == {}
    with pytest.raises(ValueError, match="pose blocks"):
        policy._server_action_contract({"protocol_version": 2, "action_contract": dict(summary, pose_blocks=[0, 34])})
    policy.action_space = "absolute"
    with pytest.raises(ValueError, match="action_space=absolute"):
        policy._server_action_contract({"protocol_version": 2, "action_contract": summary})


def test_action_contract_roundtrip_through_public_types(contract):
    again = ActionContract.from_dict(contract.to_dict())
    assert again.contract_sha == contract.contract_sha


def test_cli_forwards_statistics_group_embodiment_and_rtc():
    from touchwam.serving.executors import resolve_execution_config
    from touchwam.serving.server import _build_argparser, resolve_deploy_args

    args = _build_argparser().parse_args([
        "--ckpt-dir", "/ckpt", "--statistics-group", "*", "--embodiment", "franka@15", "--action-contract",
        "required", "--inference-mode", "async", "--inference-delay-steps", "3", "inference.rtc.enabled=true"])
    cfg, ckpt = resolve_deploy_args(args)
    assert ckpt == "/ckpt" and (cfg.statistics_group, cfg.embodiment, cfg.action_contract) == ("*", "franka@15", "required")
    assert resolve_execution_config(cfg).rtc is True
    args = _build_argparser().parse_args(["--ckpt-dir", "/ckpt", "--inference-mode", "sync", "inference.rtc.enabled=true"])
    cfg, _ = resolve_deploy_args(args)  # switching to sync drops the async-only RTC flag
    assert resolve_execution_config(cfg).rtc is False
