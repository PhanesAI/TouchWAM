import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from touchwam.models import build_architecture
from touchwam.models.action_backbone.scheduler import ActionScheduler
from touchwam.models.architectures.base import BaseTouchWAMArchitecture
from touchwam.models.video_backbone.wan_backbone import Wan21
from touchwam.tactile.regions import INTENSITY_CODEC
from touchwam.third_party.wan.models.dit import WanModel
from touchwam.training.utils.modality_optimizer import (
    ModalityAwareAdamW, build_modality_groups, validate_global_modality_layout,
)


def tiny_model(device, dtype, *, rgb_enabled=False):
    def init_video(self, cfg):
        dit = WanModel(dim=96, in_dim=4, out_dim=4, ffn_dim=192, text_dim=32, freq_dim=32,
                       eps=1e-6, patch_size=(1, 2, 2), num_heads=4, num_layers=2,
                       has_image_input=False, seperated_timestep=True, fuse_vae_embedding_in_latents=True)
        self.video_backbone = Wan21(SimpleNamespace(dit=dit, scheduler=ActionScheduler()))

    cfg = dict(action_dim=80, state_dim=80, use_proprioception=True, dim=32, ffn_dim=64,
               num_heads=4, attn_head_dim=24, text_dim=32, video_dim=96, bridge_layers=[0, 1],
               attention_mask_mode="mutual", mot_checkpoint_mixed_attn=False, training_mode="joint_finetune",
               tactile=dict(width=16, heads=4, layers=2, bridge_layers=[0, 1], history_layers=1,
                            map_size=32, patch_size=16, history=4, future_frames=8, future_stride=3,
                            codec=INTENSITY_CODEC))
    if rgb_enabled:
        cfg["tactile"].update(rgb_enabled=True, rgb_map_size=128, rgb_patch_size=64)
    with patch.object(BaseTouchWAMArchitecture, "_init_video_backbone", init_video):
        model = build_architecture("touchwam_regions", cfg)
    model.set_dtype_device(dtype, device)
    model.init_training_schedulers()
    return model


def snapshot_groups(optimizer):
    return {g["touchwam_stream"]: [(p.detach().clone(), copy.deepcopy(optimizer.state.get(p, {})))
                                   for p in g["params"]] for g in optimizer.param_groups}


def check_inactive_groups(optimizer, snapshot, active):
    checked = []
    for group in optimizer.param_groups:
        stream = group["touchwam_stream"]
        if stream in active:
            continue
        for p, (old, state) in zip(group["params"], snapshot[stream]):
            if not torch.equal(p, old):
                raise RuntimeError(f"Inactive {stream} weights changed")
            current = optimizer.state.get(p, {})
            if current.keys() != state.keys() or any(
                not torch.equal(current[k], v) if isinstance(v, torch.Tensor) else current[k] != v
                for k, v in state.items()
            ):
                raise RuntimeError(f"Inactive {stream} optimizer state changed")
        checked.append(stream)
    return checked


def optimizer_fixture(rgb_enabled=False):
    streams = ("video", "action", "proprio", "tactile")
    if rgb_enabled:
        streams += ("tactile_intensity", "tactile_rgb")
    groups = [{"params": [torch.nn.Parameter(torch.ones(5))], "touchwam_stream": stream,
               "touchwam_active_in_window": False} for stream in streams]
    optimizer = ModalityAwareAdamW(groups, lr=0.1, weight_decay=0.2)
    return optimizer


def zero_filled_step(optimizer):
    for group in optimizer.param_groups:
        for p in group["params"]:
            p.grad = torch.zeros_like(p)
    optimizer.step()


def test_zero_filled_inactive_partitions_preserve_weights_moments_and_step():
    opt = optimizer_fixture()
    opt.activate("video_action_tactile")
    for group in opt.param_groups:
        group["params"][0].grad = torch.ones(5)
    opt.step()
    before = snapshot_groups(opt)
    opt.activate("video_only")
    zero_filled_step(opt)
    assert check_inactive_groups(opt, before, {"video"}) == ["action", "proprio", "tactile"]
    assert not torch.equal(opt.param_groups[0]["params"][0], before["video"][0][0])
    assert all(not group["touchwam_active_in_window"] for group in opt.param_groups)


def test_activation_or_survives_accumulation_and_resume():
    opt = optimizer_fixture()
    opt.activate("video_action_tactile")
    opt.activate("video_only")
    saved = copy.deepcopy(opt.state_dict())
    restored = optimizer_fixture()
    restored.load_state_dict(saved)
    assert all(g["touchwam_active_in_window"] for g in restored.param_groups)
    zero_filled_step(restored)
    assert all(g["params"][0] in restored.state for g in restored.param_groups)
    assert all(restored.state[g["params"][0]]["step"] == 1 for g in restored.param_groups)
    restored.activate("video_tactile")
    restored.reset_activation()  # overflow/skipped optimizer boundary
    assert all(not g["touchwam_active_in_window"] for g in restored.param_groups)


def test_groups_cover_parameters_once_and_keep_proprio_base_lr():
    torch.set_num_threads(1)
    model = tiny_model(torch.device("cpu"), torch.float32)
    groups = build_modality_groups(model, action_lr=1e-3, video_lr=1e-4)
    indexed = {g["touchwam_stream"]: g for g in groups}
    assert indexed["action"]["lr"] == 1e-3 and indexed["video"]["lr"] == 1e-4
    assert "lr" not in indexed["proprio"] and "lr" not in indexed["tactile"]
    assert sum(p.numel() for g in groups for p in g["params"]) == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )


def test_trainer_builds_stream_optimizer_and_rejects_accelerate_cpu_replacement():
    from touchwam.training.trainer import TouchWAMTrainer

    trainer = TouchWAMTrainer.__new__(TouchWAMTrainer)
    trainer.architecture = tiny_model(torch.device("cpu"), torch.float32)
    trainer.cfg = SimpleNamespace(training=SimpleNamespace(
        learning_rate=1e-4, weight_decay=0.1, offload_optimizer_device="none"
    ))
    assert trainer.build_optimizer() is trainer._modality_optimizer
    trainer.cfg.training.offload_optimizer_device = "cpu"
    with pytest.raises(ValueError, match="offload_optimizer_device=none"):
        trainer.build_optimizer()


def test_tactile_layout_contract_accepts_different_region_counts_but_rejects_missing_layout():
    assert validate_global_modality_layout([
        {"training_modality": "video_tactile", "tactile_region_names": ["one"]},
        {"training_modality": "video_tactile", "tactile_region_names": ["one", "two"]},
    ], "cpu") == "video_tactile"
    for samples in ([{"training_modality": "video_tactile"}],
                    [{"training_modality": "video_only", "tactile_region_names": ["one"]}],
                    [{"training_modality": "video_only"}, {"training_modality": "video_action"}]):
        with pytest.raises(ValueError, match="global modality"):
            validate_global_modality_layout(samples, "cpu")


def test_rgb_heads_grouped_separately_and_all_parameters_covered_once():
    model = tiny_model(torch.device("cpu"), torch.float32, rgb_enabled=True)
    groups = build_modality_groups(model)
    indexed = {group["touchwam_stream"]: {id(p) for p in group["params"]} for group in groups}
    assert set(indexed) == {"video", "action", "proprio", "tactile", "tactile_intensity", "tactile_rgb"}
    for name, module in model.touch_v2.named_children():
        owner = ("tactile_rgb" if name.startswith("rgb_") else "tactile_intensity"
                 if name in ("input_projection", "spatial_projection", "output") else "tactile")
        assert {id(p) for p in module.parameters() if p.requires_grad} <= indexed[owner]
    assert sum(len(ids) for ids in indexed.values()) == len({id(p) for p in model.parameters() if p.requires_grad})


@pytest.mark.parametrize("codec,head", [("tactile_intensity_v1", "tactile_intensity"),
                                       ("tactile_rgb_v1", "tactile_rgb")])
def test_representation_only_step_preserves_other_adapter_weights_and_moments(codec, head):
    opt = optimizer_fixture(rgb_enabled=True)
    # Seed both adapters' moments so the test catches momentum as well as decay.
    opt.activate("video_action_tactile", "tactile_intensity_v1")
    opt.activate("video_action_tactile", "tactile_rgb_v1")
    for group in opt.param_groups:
        group["params"][0].grad = torch.ones(5)
    opt.step()
    before = snapshot_groups(opt)
    opt.activate("video_tactile", codec)
    zero_filled_step(opt)
    inactive = check_inactive_groups(opt, before, {"video", "tactile", head})
    assert set(inactive) == {"action", "proprio", "tactile_rgb" if head == "tactile_intensity" else "tactile_intensity"}
    for group in opt.param_groups:
        if group["touchwam_stream"] in {"video", "tactile", head}:
            assert opt.state[group["params"][0]]["step"] == 2


def test_accumulation_can_update_both_representations_after_state_restore():
    opt = optimizer_fixture(rgb_enabled=True)
    opt.activate("video_tactile", "tactile_intensity_v1")
    opt.activate("video_tactile", "tactile_rgb_v1")
    restored = optimizer_fixture(rgb_enabled=True)
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    assert {group["touchwam_stream"] for group in restored.param_groups if group["touchwam_active_in_window"]} == {
        "video", "tactile", "tactile_intensity", "tactile_rgb"}
    zero_filled_step(restored)
    assert {group["touchwam_stream"] for group in restored.param_groups if group["params"][0] in restored.state} == {
        "video", "tactile", "tactile_intensity", "tactile_rgb"}


def test_global_layout_rejects_different_codecs_on_same_rank_or_remote_rank(monkeypatch):
    import touchwam.training.utils.modality_optimizer as module

    intensity = dict(training_modality="video_tactile", tactile_region_names=["right.thumb.tip"],
                     tactile_codec="tactile_intensity_v1")
    rgb = dict(intensity, tactile_codec="tactile_rgb_v1")
    for samples in ([intensity, rgb], [dict(intensity, tactile_codec=None)]):
        with pytest.raises(ValueError, match="global modality"):
            validate_global_modality_layout(samples, "cpu")
    monkeypatch.setattr(module.dist, "is_available", lambda: True)
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)

    def remote_rgb(states, local):
        states[0].copy_(local)
        states[1].copy_(local)
        states[1][2] = 3

    monkeypatch.setattr(module.dist, "all_gather", remote_rgb)
    with pytest.raises(ValueError, match="tactile codec"):
        validate_global_modality_layout([intensity], "cpu")
    assert validate_global_modality_layout([rgb], "cpu") == "video_tactile"
