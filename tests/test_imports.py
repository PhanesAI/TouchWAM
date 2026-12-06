"""Verify that all touchwam modules can be imported successfully."""


def test_import_touchwam():
    import touchwam  # noqa: F401

    assert hasattr(touchwam, "__version__")


def test_import_data_base():
    from touchwam.data.bases import BaseDataset  # noqa: F401

    assert hasattr(BaseDataset, "__getitem__")
    assert hasattr(BaseDataset, "__len__")


def test_import_data_transforms():
    from touchwam.data.transforms import RotationTransform, build_transforms  # noqa: F401


def test_import_data_init():
    from touchwam.data import BaseDataset  # noqa: F401
    from touchwam.data.bench2dex_phase2 import Bench2DexPhase2Dataset  # noqa: F401
    from touchwam.data.mixture import MixtureDataset  # noqa: F401
    from touchwam.data.touchwam_pretrain import LeRobotVideoIntensityDataset  # noqa: F401


def test_import_inference_base():
    from touchwam.serving.engine import BaseInferenceEngine  # noqa: F401

    assert hasattr(BaseInferenceEngine, "generate")


def test_import_inference_schedule():
    from touchwam.serving.denoise_schedule import (  # noqa: F401
        Schedule,
        make_schedule,
        schedule_sync,
    )


def test_import_inference_joint_engine():
    from touchwam.serving.engine import JointInferenceEngine  # noqa: F401


def test_import_inference_init():
    from touchwam.serving import (  # noqa: F401
        BaseInferenceEngine,
        JointInferenceEngine,
        Schedule,
        make_schedule,
    )


def test_import_training_base():
    from touchwam.training.trainer import TouchWAMTrainer  # noqa: F401

    assert hasattr(TouchWAMTrainer, "compute_loss")
    assert hasattr(TouchWAMTrainer, "train")


def test_import_training_optimizer_groups():
    from touchwam.training.utils.optimizer_groups import build_trainable_parameters  # noqa: F401


def test_import_training_init():
    from touchwam.training import TouchWAMTrainer  # noqa: F401


def test_import_action_dit():
    from touchwam.models.action_backbone.separate_action_dit import (  # noqa: F401
        ActionDiT,
        ActionDiTState,
    )


def test_import_action_scheduler():
    from touchwam.models.action_backbone.scheduler import ActionScheduler

    s = ActionScheduler()
    s.set_timesteps(20, shift=5.0)
    assert len(s.timesteps) == 20


def test_import_model_config():
    from touchwam.third_party.wan.shared.core.loader import ModelConfig  # noqa: F401


def test_import_video_backbone():
    from touchwam.models.video_backbone import Wan21, Wan22Ti2v  # noqa: F401
    from touchwam.third_party.wan.loader import load_wan_components  # noqa: F401


def test_import_architecture_registry():
    from touchwam.models import build_architecture, list_supported_architectures

    supported = list_supported_architectures()
    assert "dual_system_self_attn" in supported
    assert "touchwam_regions" in supported
    assert "touchwam" in supported

    configs = {
        "dual_system_self_attn": {
            "framework": "dual_system",
            "variant": "joint_self_attn",
            "bridge_layers": (0, 1),
            "action_dim": 7,
            "dim": 128,
            "ffn_dim": 256,
            "num_heads": 4,
            "video_dim": 128,
        },
    }

    for arch_name in configs:
        arch = build_architecture(arch_name, configs[arch_name])
        assert arch is not None


def test_wan_dit_block_public_attrs_for_mot():
    """Regression guard for Wan block sub-modules used by MoT pre/post hooks.

    The video pre/post attention split uses these PUBLIC sub-modules:
    ``block.{self_attn, cross_attn, norm1, norm2, norm3, modulation, ffn}``
    and ``self_attn.{q, k, v, o, norm_q, norm_k}``.

    On top of presence, three shape / semantic invariants are checked:
    ``modulation`` shape ``(1, 6, dim)``; ``norm1`` / ``norm2`` with
    ``elementwise_affine=False``; and ``cross_attn.forward`` keeping its
    binary ``(x, y)`` positional signature. A vendored ``wan/`` upgrade
    that changes any of these will trip CI immediately.
    """
    import inspect

    import torch.nn as nn

    from touchwam.third_party.wan.models.dit import DiTBlock

    block = DiTBlock(has_image_input=False, dim=32, num_heads=4, ffn_dim=64, eps=1e-6)
    for name in ("self_attn", "cross_attn", "norm1", "norm2", "norm3", "ffn", "modulation"):
        assert hasattr(block, name), f"DiTBlock missing public attr: {name}"
    for name in ("q", "k", "v", "o", "norm_q", "norm_k"):
        assert hasattr(block.self_attn, name), f"SelfAttention missing public attr: {name}"
    # 6-param AdaLN: the pre/post split assumes the modulation second dim is 6
    # (shift / scale / gate, twice — once for self-attn, once for FFN).
    assert tuple(block.modulation.shape) == (1, 6, 32), (
        f"DiTBlock.modulation shape changed: {tuple(block.modulation.shape)} != (1, 6, 32)"
    )
    # AdaLN is applied externally around norm1 / norm2, so they
    # must keep elementwise_affine=False (no built-in affine bias).
    assert isinstance(block.norm1, nn.LayerNorm) and not block.norm1.elementwise_affine
    assert isinstance(block.norm2, nn.LayerNorm) and not block.norm2.elementwise_affine
    # cross_attn.forward must keep the binary (x, y) signature — the Wan
    # post-attention hook invokes ``block.cross_attn(block.norm3(x), context)``.
    # Some Wan forks use a ternary (x, ctx, context_lens) signature, so if this
    # repo's wan/ ever changes to that shape CI fires here.
    sig = inspect.signature(block.cross_attn.forward)
    n_positional = sum(
        1
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    )
    assert n_positional == 2, (
        f"DiTBlock.cross_attn.forward required positional arg count changed: "
        f"{n_positional} != 2 (Wan post-attn invokes (x, y) — a ternary signature breaks it)"
    )
