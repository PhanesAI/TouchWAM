"""Shared tiny TouchWAM test fixtures and core Hydra / Wan / bridge contracts (CPU only)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

from touchwam.models import build_architecture, resolve_architecture_config
from touchwam.models.architectures.base import BaseTouchWAMArchitecture
from tests.test_touchwam_trainer import _MockVideoBackbone


class _TrainableVideoBackbone(_MockVideoBackbone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for name in ("dit", "vae", "text_encoder"):
            module = self._modules.pop(f"_{name}")
            self.add_module(name, module)


class VideoBackbone(_TrainableVideoBackbone):
    def prepare(self, **inputs):
        state = super().prepare(**inputs)
        # Deterministic, differentiable observation path, with no real weights.
        x = inputs["latents"].permute(0, 2, 3, 4, 1).flatten(1, 3)
        state.hidden_states = x.repeat(1, 1, self.dim // x.shape[-1])
        state.context = inputs["context"]
        return state

    def finalize(self, state):
        x = self.dit(state.hidden_states)[..., :4]
        return x.transpose(1, 2).reshape(x.shape[0], 4, state.grid_frames, state.grid_height, state.grid_width)

    def preprocess_input_for_inference(self, **kwargs):
        generator = torch.Generator().manual_seed(kwargs["seed"])
        return dict(
            latents=torch.randn(1, 4, 3, 2, 2, generator=generator),
            context=torch.ones(1, 4, self.dim),
            context_mask=torch.ones(1, 4, dtype=torch.bool),
            uncond_context=torch.zeros(1, 4, self.dim),
            first_frame_latents=torch.zeros(1, 4, 1, 2, 2),
        )


def tiny_config():
    return dict(
        action_dim=7,
        state_dim=7,
        use_proprioception=True,
        dim=32,
        ffn_dim=64,
        num_heads=4,
        attn_head_dim=8,
        text_dim=32,
        video_dim=32,
        bridge_layers=[0, 1, 2],
        attention_mask_mode="mutual",
        mot_checkpoint_mixed_attn=False,
        training_mode="new_only",
        tactile=dict(
            width=16,
            heads=4,
            layers=2,
            bridge_layers=[0, 2],
            history_layers=1,
            map_size=8,
            patch_size=4,
            history=2,
            future_frames=2,
            future_stride=1,
        ),
    )


@pytest.fixture
def pair(monkeypatch, tmp_path):
    monkeypatch.setattr(
        BaseTouchWAMArchitecture,
        "_init_video_backbone",
        lambda self, cfg: setattr(self, "video_backbone", VideoBackbone(dim=32, num_layers=3, num_heads=4)),
    )
    cfg = tiny_config()
    base, touch = [build_architecture(name, cfg) for name in ("dual_system_self_attn", "touchwam_regions")]
    for model in (base, touch):
        model.set_dtype_device(torch.float32, torch.device("cpu"))
        model.init_training_schedulers()
    path = tmp_path / "base.safetensors"
    base.save_checkpoint(str(path))
    touch.load_base_checkpoint(str(path))
    return base, touch, path


def inputs(batch=2):
    g = torch.Generator().manual_seed(12)
    maps = torch.rand(batch, 2, 10, 2, 8, 8, generator=g)
    maps[:, :, :, 0] *= 0.015
    maps[:, :, :, 1] = maps[:, :, :, 1] > 0.8
    return dict(
        noisy_actions=torch.randn(batch, 4, 7, generator=g),
        action_timestep=torch.full((batch,), 500.0),
        proprio=torch.randn(batch, 7, generator=g),
        latents=torch.randn(batch, 4, 3, 2, 2, generator=g),
        context=torch.randn(batch, 4, 32, generator=g),
        context_mask=torch.ones(batch, 4, dtype=torch.bool),
        tactile_maps=maps,
        tactile_valid=torch.ones(batch, 2, 10, dtype=torch.bool),
        noisy_tactile=torch.randn(batch, 80, 32, generator=g),
        tactile_timestep=torch.full((batch,), 700.0),
        tactile_future_valid=torch.ones(batch, 80, dtype=torch.bool),
    )


def loss_inputs(batch=2):
    args = inputs(batch)
    return dict(
        input_latents=args["latents"],
        first_frame_latents=args["latents"][:, :, :1].clone(),
        context=args["context"],
        context_mask=args["context_mask"],
        actions=args["noisy_actions"],
        proprio=args["proprio"],
        tactile_maps=args["tactile_maps"],
        tactile_valid=args["tactile_valid"],
        future_tactile_maps=args["tactile_maps"].clone(),
        future_tactile_valid=args["tactile_valid"].clone(),
    )


def open_gates(model):
    with torch.no_grad():
        for block in model.touch_v2.blocks:
            block.video_gate.fill_(0.2)
            block.action_gate.fill_(0.2)


def test_hydra_and_extra_loss_logging():
    from touchwam.training.trainer import TouchWAMTrainer
    from touchwam.training.utils.training_utils import reduce_step_metrics

    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = compose(config_name="experiment/pretrain/touchwam")
        stage2 = compose(
            config_name="experiment/pretrain/touchwam",
            overrides=[
                "model.architecture.training_mode=action_finetune",
                "training.initialize_touch_from_base=false",
            ],
        )
    assert resolve_architecture_config(cfg.model).registry_name == "touchwam_regions"
    assert stage2.model.architecture.training_mode == "action_finetune"
    assert not stage2.training.initialize_touch_from_base

    trainer = object.__new__(TouchWAMTrainer)
    trainer.lambda_video = trainer.lambda_action = 1
    trainer.architecture = SimpleNamespace(
        prepare_inputs=lambda batch: {"actions": 1},
        compute_loss=lambda **kw: {
            "loss": torch.tensor(4.0),
            "loss_tactile": torch.tensor(2.0),
            "loss_tactile_contact": torch.tensor(1.2),
        },
    )
    losses = trainer.compute_loss([{}])
    metrics = reduce_step_metrics(None, losses, torch.tensor(0.0))
    assert metrics["loss_tactile"] == 2.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_wan_ti2v_and_action_forward_backward(monkeypatch, dtype):
    from touchwam.models.action_backbone.scheduler import ActionScheduler
    from touchwam.models.video_backbone.wan_backbone import Wan21
    from touchwam.third_party.wan.models.dit import WanModel
    from tests.test_touchwam_regions import regional_loss_inputs

    def init_video(self, cfg):
        # 24 head dimensions split into three even RoPE axis widths.
        dit = WanModel(
            dim=96,
            in_dim=4,
            out_dim=4,
            ffn_dim=192,
            text_dim=32,
            freq_dim=32,
            eps=1e-6,
            patch_size=(1, 2, 2),
            num_heads=4,
            num_layers=2,
            has_image_input=False,
            seperated_timestep=True,
            fuse_vae_embedding_in_latents=True,
        )
        self.video_backbone = Wan21(SimpleNamespace(dit=dit, scheduler=ActionScheduler()))

    monkeypatch.setattr(BaseTouchWAMArchitecture, "_init_video_backbone", init_video)
    cfg = dict(
        action_dim=7,
        state_dim=7,
        use_proprioception=True,
        dim=32,
        ffn_dim=64,
        num_heads=4,
        attn_head_dim=24,
        text_dim=32,
        bridge_layers=[0, 1],
        attention_mask_mode="mutual",
        mot_checkpoint_mixed_attn=False,
        tactile=dict(
            width=16,
            heads=4,
            layers=2,
            history_layers=1,
            map_size=8,
            patch_size=4,
            history=2,
            future_frames=2,
            future_stride=1,
        ),
    )
    model = build_architecture("touchwam_regions", cfg)
    model.set_dtype_device(dtype, torch.device("cpu"))
    model.init_training_schedulers()
    args = regional_loss_inputs()
    args["input_latents"] = torch.randn(2, 4, 3, 4, 4)
    args["first_frame_latents"] = args["input_latents"][:, :, :1].clone()
    args["fuse_vae_embedding_in_latents"] = True
    args = {
        key: value.to(dtype) if isinstance(value, torch.Tensor) and value.is_floating_point() else value
        for key, value in args.items()
    }
    with torch.backends.mkldnn.flags(enabled=dtype != torch.bfloat16):
        loss = model.compute_loss(**args, use_gradient_checkpointing=True)["loss"]
        loss.backward()
    assert torch.isfinite(loss)
    assert model.touch_v2.input_projection[0].weight.grad.abs().sum() > 0
    assert model.touch_v2.blocks[0].action_gate.grad.abs() > 0


def test_open_write_bridge_keeps_outputs_and_trains_the_write_back(pair):
    from tests.test_touchwam_regions import regional_inputs, regional_loss_inputs

    base, touch, _ = pair
    args = regional_inputs()
    baseline = {key: value for key, value in args.items() if not key.startswith(("tactile", "noisy_tactile"))}
    closed = touch.touch_v2.blocks[0]
    touch.compute_loss(**regional_loss_inputs())["loss"].backward()
    # The scalar gate at zero blocks the whole gradient of the write-back.
    assert closed.write_action.out.weight.grad.abs().sum() == 0
    assert closed.write_video.q.weight.grad.abs().sum() == 0
    touch.zero_grad()

    report = touch.open_write_bridge()
    assert report["touch_bridge_init"] == "zero_output" and len(report["zeroed_tensor_names"]) == 8
    assert set(report["zeroed_tensor_names"]) <= set(touch.state_dict())
    # Same function at this step: touch still writes exactly zero to video and action.
    expected, actual = base(**baseline), touch(**args)
    for a, b in zip(expected, actual[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    touch.compute_loss(**regional_loss_inputs())["loss"].backward()
    for block in touch.touch_v2.blocks:
        assert block.write_action.out.weight.grad.abs().sum() > 0
        assert block.write_video.out.weight.grad.abs().sum() > 0
    diagnostics = touch.training_diagnostics()
    assert diagnostics["touch_action_write_norms"] == [0.0, 0.0]
    assert all(abs(value - 0.7616) < 1e-3 for value in diagnostics["touch_video_gates"])
    # One optimizer step later the observed touch reaches the action prediction.
    optimizer = torch.optim.SGD(touch.parameters(), lr=1.0)
    optimizer.step()
    absent = dict(args, tactile_valid=torch.zeros_like(args["tactile_valid"]))
    assert not torch.equal(touch(**args)[1], touch(**absent)[1])
    with pytest.raises(RuntimeError, match="already open"):
        touch.open_write_bridge()
