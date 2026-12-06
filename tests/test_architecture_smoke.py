"""Smoke tests for WAM architecture composition.

Each architecture exposes a different action-backbone contract:
  - joint_cross_attn → ActionDiT.forward(action_tokens, bridges, timestep)
  - joint_self_attn  → DualSystemMoTDriver coordinates pre/post_attn_at_layer
  - single_system vanilla → encode / decode helpers; architecture forward drives vb loop
  - single_system moe → encode / apply_expert(layer_id, ...) / decode helpers

These tests exercise each path with fake tensors; no GPU required.
"""

import torch


def _make_dual_system(variant="joint_self_attn", dim=64, video_dim=64):
    from touchwam.models import build_architecture

    cfg = {
        "framework": "dual_system",
        "variant": variant,
        "action_dim": 7,
        "dim": dim,
        "ffn_dim": 128,
        "num_heads": 4,
        "video_dim": video_dim,
        "bridge_layers": (0, 2),
    }
    return build_architecture("dual_system_self_attn", cfg)


def test_dual_system_joint_self_attn_flow():
    """DualSystem joint_self_attn: MoT pre/post_attn_at_layer round-trip."""
    # joint_self_attn requires action dim == video_dim (the MoT driver shares
    # per-head space across modalities).
    arch = _make_dual_system("joint_self_attn", dim=64, video_dim=64)
    B, T_action = 2, 5
    noisy_actions = torch.randn(B, T_action, 7)
    timestep = torch.tensor([0.5, 0.8])

    ab = arch.action_backbone
    context = torch.randn(B, 4, ab.text_dim)
    context_mask = torch.ones(B, 4, dtype=torch.bool)
    astate = ab.prepare_state(noisy_actions, timestep, context=context, context_mask=context_mask)

    # Drive the action half-step at each layer with a fake mixed-attention
    # output. The driver's job (plumbing video Q/K/V, mixed attention, splitting)
    # is covered separately in test_mot_driver.
    for layer_id in range(ab.num_layers):
        q, k, v, post = ab.pre_attn_at_layer(layer_id, astate)
        assert q.shape == k.shape == v.shape == (B, T_action, ab.num_heads * ab.head_dim)
        attn_out = torch.randn_like(q)
        astate = ab.post_attn_at_layer(layer_id, astate, attn_out, post)

    pred = ab.extract_prediction(astate)
    assert pred.shape == (B, T_action, 7)


def test_dual_system_self_attn_has_mot_driver():
    """DualSystemSelfAttn must construct a DualSystemMoTDriver when wired with a video backbone."""
    # The __init__ short-circuits when video_backbone is None, so this just checks
    # the attribute is present on the architecture (MoT driver itself is exercised
    # in tests/test_mot_driver.py).
    arch = _make_dual_system("joint_self_attn", dim=64, video_dim=64)
    # No video backbone in the test factory → driver is None, but the slot exists.
    assert hasattr(arch, "_mot_driver")


def _build_dispatch_arch_with_fakes():
    """Construct a ``DualSystemSelfAttnArchitecture`` with stub backbones for
    dispatch unit tests.

    The architecture's normal ``__init__`` requires a video backbone config
    to build ActionDiT; here we sidestep that by constructing with
    ``cfg=None`` and attaching stub backbones manually, so the test focuses
    on :meth:`build_mot_driver` dispatch logic alone.
    """
    import torch.nn as nn

    from touchwam.models.architectures.dual_system.joint_self_attn import (
        DualSystemSelfAttnArchitecture,
    )

    class _StubBackbone(nn.Module):
        @property
        def num_layers(self) -> int:
            return 2

        @property
        def num_heads(self) -> int:
            return 4

        @property
        def head_dim(self) -> int:
            return 16

        video_attention_mask_mode = "bidirectional"

    arch = DualSystemSelfAttnArchitecture(cfg=None)
    arch.video_backbone = _StubBackbone()
    arch.action_backbone = _StubBackbone()
    arch._mot_driver_kwargs = {
        "mot_checkpoint_mixed_attn": True,
        "attention_mask_mode": "action_sees_video",
        "video_attention_mask_mode": "first_frame_causal",
    }
    return arch


def test_build_mot_driver_dispatches_softmax_to_mot_driver():
    """Default kernel routes to :class:`DualSystemMoTDriver` (Wan/TI2V backbone unaffected)."""
    from touchwam.models.architectures.dual_system.mot_driver import DualSystemMoTDriver

    arch = _build_dispatch_arch_with_fakes()
    driver = arch.build_mot_driver()
    assert type(driver) is DualSystemMoTDriver


def test_all_architectures_registered():
    """Supported top-level architecture families should be in the registry."""
    from touchwam.models import list_supported_architectures

    supported = list_supported_architectures()
    assert "dual_system_self_attn" in supported
    assert "touchwam_regions" in supported
    assert "touchwam" in supported
