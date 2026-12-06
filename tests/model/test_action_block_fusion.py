"""training.action_block_fusion must match the eager action path, on the joint loop and on TouchWAM."""

import pytest
import torch

from touchwam.models.action_backbone import fused_block
from touchwam.models.action_backbone.components import rope_apply_1d
from touchwam.models.action_backbone.separate_action_dit import ActionDiT
from touchwam.models.architectures.dual_system.mot_driver import DualSystemMoTDriver
from tests.model.test_train_fusions import DIM, HEADS, _backbone, _inputs
from tests.test_touchwam_regions import models as regional_models
from tests.test_touchwam_regions import regional_loss_inputs

model = regional_models  # pytest fixture

# RMSNorm computes in float32 even for a float64 model, and the fused kernel sums its
# reduction in another order: agreement is at the float32 level.
TOL = dict(rtol=1e-5, atol=1e-6)
T_ACTION, ACTION_DIM, LAYERS = 4, 6, 2


def _action():
    torch.manual_seed(3)
    return ActionDiT(
        action_dim=ACTION_DIM,
        dim=24,
        ffn_dim=48,
        num_heads=HEADS,
        num_layers=LAYERS,
        video_dim=DIM,
        bridge_layers=(0, 1),
        variant="joint_self_attn",
        attn_head_dim=DIM // HEADS,
        text_dim=16,
        freq_dim=32,
    ).double()


def test_rope_real_matches_complex_rope_apply():
    torch.manual_seed(0)
    x = torch.randn(2, 5, HEADS * 8, dtype=torch.float64)
    freqs = torch.polar(torch.ones(5, 4, dtype=torch.float64), torch.rand(5, 4, dtype=torch.float64))
    head_split = x.reshape(2, 5, HEADS, 8).transpose(1, 2)
    ref = rope_apply_1d(head_split, freqs).transpose(1, 2).flatten(2)
    torch.testing.assert_close(fused_block.rope_real(x, *fused_block.rope_cos_sin(freqs), HEADS), ref)


def _joint_loss(video, action, gc):
    data = _inputs(gc)
    vstate = video.prepare(**data)
    torch.manual_seed(4)
    astate = action.prepare_state(
        torch.randn(2, T_ACTION, ACTION_DIM, dtype=torch.float64),
        torch.tensor([200.0, 700.0], dtype=torch.float64),
        context=data["context"],
        context_mask=data["context_mask"],
    )
    driver = DualSystemMoTDriver(video, action)
    vstate, astate = driver.run_joint_loop(
        vstate, astate, use_gradient_checkpointing=gc, use_gradient_checkpointing_offload=False
    )
    return video.finalize(vstate), action.extract_prediction(astate)


def _grads(module):
    return {n: p.grad.clone() for n, p in module.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("gc", [False, True])
def test_fusion_matches_eager_on_the_joint_loop_without_tactile(gc):
    video, dit = _backbone(LAYERS)
    action = _action()
    results = []
    weights = None
    for fused in (False, True):
        action.set_block_fusion(fused)
        action.zero_grad(set_to_none=True)
        dit.zero_grad(set_to_none=True)
        out_v, out_a = _joint_loss(video, action, gc)
        if weights is None:
            torch.manual_seed(5)
            weights = torch.randn_like(out_v), torch.randn_like(out_a)
        ((out_v * weights[0]).sum() + (out_a * weights[1]).sum()).backward()
        results.append((out_a.detach(), _grads(action)))
    (ref, ref_grads), (out, grads) = results
    assert ref_grads and grads.keys() == ref_grads.keys()
    torch.testing.assert_close(out, ref, **TOL)
    for name in ref_grads:
        torch.testing.assert_close(grads[name], ref_grads[name], msg=name, **TOL)


def test_fused_step_handles_per_token_modulation():
    action = _action()
    torch.manual_seed(6)
    astate = action.prepare_state(
        torch.randn(2, T_ACTION, ACTION_DIM, dtype=torch.float64),
        torch.rand(2, T_ACTION, dtype=torch.float64) * 1000,
        context=torch.randn(2, 5, 16, dtype=torch.float64),
        context_mask=torch.ones(2, 5, dtype=torch.bool),
    )
    assert astate.payload.t_mod.ndim == 4
    action.set_block_fusion(False)
    ref = action.pre_attn_at_layer_for_compile(0, astate)
    action.set_block_fusion(True)
    out = action.pre_attn_at_layer_for_compile(0, astate)
    for a, b in zip(out[:3], ref[:3]):
        torch.testing.assert_close(a, b, **TOL)


def test_fusion_matches_eager_on_touchwam(model):
    _, _, touchwam = model
    touchwam.action_backbone.requires_grad_(True)
    data = regional_loss_inputs()
    results = []
    for fused in (False, True):
        touchwam.action_backbone.set_block_fusion(fused)
        touchwam.zero_grad(set_to_none=True)
        torch.manual_seed(7)
        out = touchwam.compute_loss(**{k: v.clone() if torch.is_tensor(v) else v for k, v in data.items()})
        out["loss"].backward()
        results.append((out, _grads(touchwam.action_backbone)))
    (ref, ref_grads), (fused_out, grads) = results
    assert ref_grads and ref["loss_action"] > 0
    for key in ("loss", "loss_video", "loss_action", "loss_tactile"):
        torch.testing.assert_close(fused_out[key], ref[key], rtol=1e-4, atol=1e-5)
    for name in ref_grads:
        torch.testing.assert_close(grads[name], ref_grads[name], msg=name, rtol=1e-3, atol=1e-4)


def test_frozen_action_blocks_stay_eager():
    action = _action()
    action.blocks[0].ffn._touchwam_no_grad_wrapped = True
    action.set_block_fusion(True)
    assert action._block_fusion is False


def test_fusion_rejects_variants_outside_the_joint_loop():
    action = ActionDiT(
        action_dim=ACTION_DIM,
        dim=24,
        ffn_dim=48,
        num_heads=HEADS,
        num_layers=1,
        video_dim=DIM,
        bridge_layers=(0,),
        variant="joint_cross_attn",
        attn_head_dim=DIM // HEADS,
        text_dim=16,
        freq_dim=32,
    )
    with pytest.raises(ValueError, match="MoT variants"):
        action.set_block_fusion(True)
