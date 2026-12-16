"""Serving feeds the model what training fed it (CPU only).

- State validity: either wire field (``state_valid`` or the legacy ``state_mask``) masks a dim on both serving
  paths, and disagreeing fields are refused.
- HandsOn: the 22 unsupervised slots of the 80-D head stay on the analytic noise path during generation.
- Bench2Dex relative contracts follow the robot's own raw layout (not only Sharpa's 58-D one).
- eef_base_delta contracts carry the slots each statistics group measures.
- RTC refuses a checkpoint whose contract calls its chunk-relative actions absolute.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from touchwam.serving.contract import contract_from_config
from touchwam.serving.engine import deploy_state_valid


# --------------------------------------------------------------------------- state validity


def test_state_valid_and_state_mask_are_the_same_signal():
    left_masked = [False] * 25 + [True] * 25
    assert deploy_state_valid({"observation": {"state": np.zeros(50), "state_mask": left_masked}}) == left_masked
    assert deploy_state_valid({"proprio_mask": left_masked}) == left_masked
    assert deploy_state_valid({"state_valid": left_masked}) == left_masked
    assert deploy_state_valid({"observation": {"state_valid": left_masked}}) == left_masked
    # Both present and equal: fine.
    assert deploy_state_valid({"state_valid": left_masked, "observation": {"state_mask": left_masked}}) == left_masked
    assert deploy_state_valid({"observation": {"state": np.zeros(50)}}) is None
    assert deploy_state_valid({}) is None


def test_disagreeing_state_validity_fields_are_refused():
    with pytest.raises(ValueError, match="disagree"):
        deploy_state_valid({"state_valid": [True] * 4, "observation": {"state_mask": [False, True, True, True]}})


def test_the_contract_masks_a_dim_the_client_marks_absent():
    """The DexJoCo single-arm case: absent dims hold zeros that normalize to non-zero values."""
    stats = {"eef": {"q01": np.full(4, 1.0), "q99": np.full(4, 3.0)}}
    c = contract_from_config({"normalize_mode": "quantile", "action_mode": "eef"}, stats, model_dim=4)
    state = np.zeros(4)
    masked = deploy_state_valid({"observation": {"state": state, "state_mask": [False, False, True, True]}})
    fed, mask = c.to_model_proprio(state, masked)
    assert mask.tolist() == [False, False, True, True]
    assert fed.tolist() == [0.0, 0.0, -1.0, -1.0]
    assert c.to_model_proprio(state)[0].tolist() == [-1.0] * 4  # what the old serving path fed


# --------------------------------------------------------------------------- engine wiring


def _legacy_engine():
    """A non-contract architecture that records the mask the engine hands its deploy normalizer."""
    from omegaconf import OmegaConf

    from tests.test_action_normalization import _TinyScheduler
    from touchwam.serving.engine import JointInferenceEngine

    class LegacyArch:
        action_contract = None

        def __init__(self):
            self.normalizer, self.masks = None, []
            self.video_scheduler = self.action_scheduler = _TinyScheduler()

        def apply_compile_optimizations(self, cfg):
            pass

        def attach_normalizer(self, n):
            self.normalizer = n

        def normalize_deploy_proprio(self, proprio, state_mask=None):
            self.masks.append(None if state_mask is None else np.asarray(state_mask, bool).copy())
            return torch.as_tensor(np.asarray(proprio, np.float32))

        def generate(self, schedule, prompt, **kwargs):
            return {"video": None, "actions": np.zeros((12, 80), dtype=np.float32)}

    cfg = OmegaConf.create({"inference": {"denoise_steps": 2, "denoise_mode": "sync", "num_frames": 13}})
    arch = LegacyArch()
    return JointInferenceEngine(cfg=cfg, architecture=arch), arch


@pytest.mark.parametrize("field", ["state_valid", "state_mask"])
def test_legacy_serving_path_honours_either_validity_field(field):
    engine, arch = _legacy_engine()
    mask = [False] * 3 + [True] * 5
    engine.generate({"observation": {"state": np.zeros(8), field: mask}, "prompt": "pick"})
    assert arch.masks[-1].tolist() == mask


def test_contract_serving_path_honours_the_state_mask_of_a_policy_request():
    """End to end through TouchWAMPolicy and JointInferenceEngine.generate: the proprio that reaches the model."""
    from tests.test_serving_relative_rtc import make_engine, states
    from touchwam.data import eef_base_delta as E
    from touchwam.serving.policy import TouchWAMPolicy

    rng = np.random.default_rng(0)   # the chunk-relative contract of tests/test_serving_relative_rtc.py
    dp, dev = rng.normal(size=(2000, 32, 6)) * 0.03, np.abs(rng.normal(size=(2000, 32, 2))) * 0.02
    state, action = rng.normal(size=(3000, 68)), rng.normal(size=(3000, 68))
    state[:, E.GRIPS] = action[:, E.GRIPS] = rng.uniform(0, 1, size=(3000, 2))
    contract = E.action_contract_from_stats(
        {"schema": E.SCHEMA, "steps": 32, "groups": {"sharpa@20": E.finish_group(dp, dev, state, action, 32)}},
        "sharpa@20")
    s0 = states(1)[0]
    mask = np.ones(68, bool)
    mask[10:30] = False                         # left-hand joints the client marks absent
    engine, arch = make_engine(contract)
    TouchWAMPolicy(engine, {}, {"mode": "sync", "inference_horizon": 8}).predict_action(
        {"state": s0, "state_mask": mask.tolist(), "prompt": "pick"})
    np.testing.assert_array_equal(arch.calls[0]["proprio"], contract.to_model_proprio(s0, mask)[0])
    assert not np.array_equal(arch.calls[0]["proprio"], contract.to_model_proprio(s0)[0])


# --------------------------------------------------------------------------- Bench2Dex relative contracts


def _b2d_contract(unify_map, raw_dim):
    stats = {"eef": {"q01": -np.ones((32, raw_dim)), "q99": np.ones((32, raw_dim))},
             "eef_state": {"q01": -np.ones(raw_dim), "q99": np.ones(raw_dim)},
             "bench2dex_phase2": {"clip": np.full(raw_dim, 2.0).tolist()}}
    dl = {"type": "bench2dex_touchwam_phase2", "action_space": "relative", "normalize_mode": "quantile",
          "action_mode": "eef", "unify_action": True, "unify_action_map": unify_map, "unify_state_map": unify_map}
    return contract_from_config(dl, stats, model_dim=80)


def test_bench2dex_relative_contract_follows_the_robot_layout():
    from tests.test_bench2dex_phase2 import table_manifest
    from touchwam.data.bench2dex_phase2 import SLOT_TABLE, Layout

    sharpa = _b2d_contract(["0-8", "10-29", "34-42", "44-63"], 58)
    assert sharpa.is_relative and sharpa.pose_blocks == (0, 29) and sharpa.action_raw_dim == 58
    for robot in json.loads(SLOT_TABLE.read_text())["robots"]:
        if robot == "multi_iiwa7_with_sharpa":
            continue
        layout = Layout(table_manifest(robot)[0], "named")
        c = _b2d_contract(list(layout.unify_map), layout.raw_dim)
        assert c.action_raw_dim == layout.raw_dim and c.pose_blocks == tuple(layout.hands), robot


# --------------------------------------------------------------------------- eef_base_delta valid slots


def test_eef_base_delta_contract_masks_slots_the_group_never_measures():
    from touchwam.data import eef_base_delta as E

    rng = np.random.default_rng(1)
    dp = rng.normal(size=(500, 32, 6)) * 0.03
    dev = np.abs(rng.normal(size=(500, 32, 2))) * 0.02
    state, action = rng.normal(size=(800, 68)), rng.normal(size=(800, 68))
    state[:, E.GRIPS] = action[:, E.GRIPS] = np.nan          # a dexterous hand: no gripper
    state[:, E.HANDS[30:]] = action[:, E.HANDS[30:]] = np.nan  # and fewer right-hand joints than slots
    stats = {"schema": E.SCHEMA, "steps": 32, "groups": {"hand@30": E.finish_group(dp, dev, state, action, 32)}}
    c = E.action_contract_from_stats(stats, "hand@30")
    never = list(E.GRIPS) + list(E.HANDS[30:])
    assert not c.state_active_mask[never].any() and not c.action_active_mask[never].any()
    assert c.state_active_mask[[0, 34]].all() and c.action_active_mask[E.HANDS[:30]].all()
    # A client that sends 0 for the missing gripper no longer feeds the normalized value (-1) as proprio.
    raw = np.zeros(68)
    raw[3:9] = raw[37:43] = [1, 0, 0, 0, 1, 0]
    fed, mask = c.to_model_proprio(raw)
    assert not mask[never].any() and not fed[never].any()


# --------------------------------------------------------------------------- RTC


def test_rtc_refuses_a_contract_that_calls_relative_actions_absolute():
    from touchwam.serving.executors.async_executor import AsyncInferenceExecutor

    stats = {"eef": {"q01": -np.ones(4), "q99": np.ones(4)}}
    absolute = contract_from_config({"normalize_mode": "quantile", "action_mode": "eef"}, stats, model_dim=4)
    ex = AsyncInferenceExecutor.__new__(AsyncInferenceExecutor)
    ex._plan = SimpleNamespace(horizon=32, actions_abs=np.zeros((32, 4)))
    ex._cursor = 0
    ex.engine = SimpleNamespace(action_contract=absolute,
                                architecture=SimpleNamespace(repr_contract={"action_space": "chunk_relative"}))
    with pytest.raises(ValueError, match="chunk_relative action contract"):
        ex._rtc_prefix({"observation": {"state": np.zeros(4)}}, 4)
    ex.engine.architecture.repr_contract = {"action_space": "absolute"}
    assert ex._rtc_prefix({"observation": {"state": np.zeros(4)}}, 4).shape[0] == 4


@pytest.mark.parametrize("width", ["per_dim", "per_value"])
def test_history_checkpoints_take_a_mask_per_dim_or_per_sent_value(width):
    engine, arch = _legacy_engine()
    arch.proprio_history_spec = {"lags": 1}
    dim_mask = [False] * 3 + [True] * 5
    mask = dim_mask if width == "per_dim" else dim_mask + [True] * 8
    engine.generate({"observation": {"state": np.zeros(16), "state_mask": mask}, "prompt": "pick"})
    expected = [dim_mask, dim_mask] if width == "per_dim" else [dim_mask, [True] * 8]
    assert arch.masks[-1].tolist() == expected
    with pytest.raises(ValueError, match="state validity has 5 entries"):
        engine.generate({"observation": {"state": np.zeros(16), "state_mask": [True] * 5}, "prompt": "pick"})
