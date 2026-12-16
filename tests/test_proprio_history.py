"""Proprio history: zero-output start, shapes, mask, dropout, deploy reshape."""
import numpy as np
import pytest
import torch
from torch import nn

from touchwam.models.architectures.base import BaseTouchWAMArchitecture as Base

D, C, K = 6, 8, 4


class Tiny(nn.Module):
    _cfg_get = staticmethod(Base._cfg_get)
    _init_proprio_context = Base._init_proprio_context
    _init_proprio_history = Base._init_proprio_history
    _append_proprio_context_token = Base._append_proprio_context_token

    def __init__(self, history=True, dropout=0.0):
        super().__init__()
        cfg = dict(use_proprioception=True, state_dim=D)
        if history:
            cfg["proprio_history"] = dict(lags=K, stride_rows=5, hidden=16, dropout=dropout)
        self._init_proprio_context(cfg, text_dim=C)


def inputs(b=2):
    g = torch.Generator().manual_seed(0)
    return dict(context=torch.randn(b, 3, C, generator=g), context_mask=torch.ones(b, 3, dtype=torch.bool))


def test_zero_output_start_equals_the_model_without_history():
    torch.manual_seed(0)
    plain, hist = Tiny(history=False), Tiny()
    hist.proprio_encoder.load_state_dict(plain.proprio_encoder.state_dict())
    p = torch.randn(2, 1 + K, D)
    a = plain._append_proprio_context_token(inputs(), p[:, :1])
    b = hist._append_proprio_context_token(inputs(), p)
    assert torch.equal(a["context"], b["context"]) and torch.equal(a["context_mask"], b["context_mask"])
    assert b["context"].shape == (2, 4, C)


def test_history_changes_the_token_once_trained_and_only_through_the_difference():
    m = Tiny()
    nn.init.normal_(m.proprio_history_encoder[2].weight)
    p = torch.randn(2, 1 + K, D)
    still = p.clone()
    still[:, 1:] = still[:, :1]                     # a robot that has not moved
    base = m._append_proprio_context_token(inputs(), still)["context"]
    moved = m._append_proprio_context_token(inputs(), p)["context"]
    assert not torch.allclose(base[:, -1], moved[:, -1]) and torch.equal(base[:, :3], moved[:, :3])


def test_deploy_observation_and_three_dimensional_masks():
    m = Tiny()
    one = m._append_proprio_context_token(inputs(1), torch.randn(1 + K, D))   # engine: [1 + lags, D]
    assert one["context"].shape == (1, 4, C)
    mask = torch.ones(2, 1 + K, D, dtype=torch.bool)
    mask[1] = False
    out = m._append_proprio_context_token(dict(inputs(), _proprio_sample_mask=mask), torch.randn(2, 1 + K, D))
    assert out["context_mask"][:, -1].tolist() == [True, False]
    assert torch.count_nonzero(out["context"][1, -1]) == 0
    with pytest.raises(ValueError):
        m._append_proprio_context_token(inputs(), torch.randn(2, 1, D))     # history model, no history


def test_dropout_only_in_training():
    m = Tiny(dropout=0.5)
    nn.init.normal_(m.proprio_history_encoder[2].weight)
    p = torch.randn(64, 1 + K, D)
    ctx = dict(context=torch.zeros(64, 3, C), context_mask=torch.ones(64, 3, dtype=torch.bool))
    direct = m.proprio_encoder(p[:, 0])
    m.train()
    torch.manual_seed(1)
    dropped = (m._append_proprio_context_token(dict(ctx), p)["context"][:, -1] - direct).abs().sum(-1) < 1e-6
    assert 10 < int(dropped.sum()) < 54
    m.eval()
    kept = (m._append_proprio_context_token(dict(ctx), p)["context"][:, -1] - direct).abs().sum(-1) < 1e-6
    assert not kept.any()


def test_unknown_or_invalid_settings_fail():
    with pytest.raises(ValueError):
        Tiny()._init_proprio_history(dict(proprio_history=dict(lags=2, stride_rows=1, typo=1)), D)
    with pytest.raises(ValueError):
        Tiny()._init_proprio_history(dict(proprio_history=dict(lags=0, stride_rows=1)), D)


def test_client_sends_the_clamped_history():
    from benchmarks.bench2dex.policy import TouchWAMPolicy

    pol = TouchWAMPolicy.__new__(TouchWAMPolicy)
    pol.joint_sign = np.ones(2)                                          # release exports: no flipped joints
    pol.proprio_history = (3, 2)
    pol._states = [np.array([float(t), 10.0 + t]) for t in range(5)]   # steps 0..4, step 4 = now
    rows = np.asarray(pol._payload_state(pol._states[-1])).reshape(4, 2)
    assert rows[:, 0].tolist() == [4.0, 2.0, 0.0, 0.0]                    # lags 2, 4, 6 -> steps 2, 0, 0 (clamped)
    assert rows[:, 1].tolist() == [14.0, 12.0, 10.0, 10.0]
    pol.proprio_history = None
    pol.joint_sign = np.ones(2)
    assert pol._payload_state(np.array([1.0, 2.0])) == [1.0, 2.0]
    pol.joint_sign = np.array([1.0, -1.0])                               # every row in the model's joint signs
    pol.proprio_history = (3, 2)
    rows = np.asarray(pol._payload_state(pol._states[-1])).reshape(4, 2)
    assert rows[:, 1].tolist() == [-14.0, -12.0, -10.0, -10.0]


def test_optimizer_groups_put_the_history_encoder_with_the_proprio_token():
    from touchwam.training.utils.modality_optimizer import build_modality_groups

    class WithGroups(Tiny):
        get_trainable_modules = Base.get_trainable_modules

    m = WithGroups()
    groups = {g["touchwam_stream"]: g for g in build_modality_groups(m)}
    assert set(groups) == {"proprio"}
    assert len(groups["proprio"]["params"]) == len(list(m.parameters()))


def test_prepare_inputs_keeps_the_history_rows():
    from touchwam.models.architectures.base import BaseTouchWAMArchitecture

    src = __import__("inspect").getsource(BaseTouchWAMArchitecture.prepare_inputs)
    assert "proprio_history_spec" in src   # [1 + lags, D] samples pass; stacking gives [B, 1 + lags, D]


def test_history_encoder_gets_its_own_learning_rate_and_is_active_with_actions():
    from touchwam.training.utils.modality_optimizer import ModalityAwareAdamW, build_modality_groups

    class WithGroups(Tiny):
        get_trainable_modules = Base.get_trainable_modules

    m = WithGroups()
    groups = build_modality_groups(m, proprio_history_lr=5e-4)
    by = {g["touchwam_stream"]: g for g in groups}
    assert set(by) == {"proprio", "proprio_history"} and by["proprio_history"]["lr"] == 5e-4 and "lr" not in by["proprio"]
    assert {id(p) for p in by["proprio_history"]["params"]} == {id(p) for p in m.proprio_history_encoder.parameters()}
    opt = ModalityAwareAdamW(groups, lr=5e-5)
    opt.activate("video_action_tactile", "tactile_intensity_v1")
    assert all(g["touchwam_active_in_window"] for g in opt.param_groups)


def test_engine_normalizes_every_history_row_and_anchors_on_the_current_row():
    """Deploy: the flat 1 + lags rows from the client are split, each row goes through the action contract."""
    from tests.test_serving_relative_rtc import make_engine, states
    from touchwam.data import eef_base_delta as E

    rng = np.random.default_rng(0)
    dp, dev = rng.normal(size=(2000, 32, 6)) * 0.03, np.abs(rng.normal(size=(2000, 32, 2))) * 0.02
    st, ac = rng.normal(size=(3000, 68)), rng.normal(size=(3000, 68))
    st[:, E.GRIPS] = ac[:, E.GRIPS] = rng.uniform(0, 1, size=(3000, 2))
    contract = E.action_contract_from_stats(
        {"schema": E.SCHEMA, "steps": 32, "groups": {"g@20": E.finish_group(dp, dev, st, ac, 32)}}, "g@20")
    engine, arch = make_engine(contract)
    arch.proprio_history_spec = {"lags": 1}
    now, before = states(2)
    result = engine.generate({"observation": {"state": np.concatenate([now, before])}, "prompt": "pick"})
    fed = arch.calls[0]["proprio"]
    assert fed.shape == (2, contract.model_dim)
    np.testing.assert_array_equal(fed[0], contract.to_model_proprio(now)[0])
    np.testing.assert_array_equal(fed[1], contract.to_model_proprio(before)[0])
    np.testing.assert_array_equal(result["anchor_raw"], now)
    # A per-sent-value validity masks each row on its own; the anchor uses the current row's validity.
    mask = np.ones(2 * 68, bool)
    mask[68 + 10:68 + 30] = False                 # hand joints of the older row only
    engine.generate({"observation": {"state": np.concatenate([now, before]), "state_mask": mask.tolist()},
                     "prompt": "pick"})
    fed = arch.calls[1]["proprio"]
    np.testing.assert_array_equal(fed[0], contract.to_model_proprio(now)[0])
    np.testing.assert_array_equal(fed[1], contract.to_model_proprio(before, mask[68:])[0])
    assert not np.array_equal(fed[1], contract.to_model_proprio(before)[0])
