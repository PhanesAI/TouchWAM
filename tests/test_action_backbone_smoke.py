"""Smoke tests for action backbone components.

Verifies that all action model classes can be imported, instantiated with
small parameters, and produce correct output shapes. No GPU required.
"""

import pytest
import torch


def test_components_import():
    """Shared components should be importable."""
    from touchwam.models.action_backbone.components import (
        ActionEncoder,
        ActionOutputMLP,
        RMSNorm,
        SinusoidalPositionalEncoding,
        TimestepEmbedding,
        TimestepModulation,
        sinusoidal_embedding_1d,
    )

    assert all(
        c is not None
        for c in [
            ActionEncoder,
            ActionOutputMLP,
            RMSNorm,
            SinusoidalPositionalEncoding,
            TimestepEmbedding,
            TimestepModulation,
            sinusoidal_embedding_1d,
        ]
    )


def test_timestep_embedding_shape():
    """TimestepEmbedding should produce (B, dim) from (B,) timestep."""
    from touchwam.models.action_backbone.components import TimestepEmbedding

    te = TimestepEmbedding(freq_dim=32, dim=64)
    t = torch.tensor([0.5, 0.8])
    out = te(t)
    assert out.shape == (2, 64)


def test_timestep_modulation_shape():
    """TimestepModulation should produce (B, n_params, dim)."""
    from touchwam.models.action_backbone.components import TimestepModulation

    mod = TimestepModulation(dim=64, n_params=9)
    t_embed = torch.randn(2, 64)
    out = mod(t_embed)
    assert out.shape == (2, 9, 64)


def test_action_dit_small_instantiate():
    """ActionDiT should instantiate with small parameters."""
    import torch.nn as nn

    from touchwam.models.action_backbone.separate_action_dit import ActionDiT

    dit = ActionDiT(
        action_dim=7,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        video_dim=128,
        bridge_layers=(0, 1),
        variant="joint_cross_attn",
    )
    assert dit.action_dim == 7
    assert dit.num_layers == 2
    assert isinstance(dit.action_encoder, nn.Linear)
    assert dit.action_encoder.in_features == 7
    assert dit.action_encoder.out_features == 64
    assert isinstance(dit.text_embedding, nn.Sequential)
    assert dit.text_embedding[0].in_features == 4096
    assert dit.text_embedding[-1].out_features == 64
    assert isinstance(dit.action_decoder, nn.Linear)
    assert dit.action_decoder.in_features == 64
    assert dit.action_decoder.out_features == 7
    assert not torch.all(dit.action_decoder.weight == 0)
    assert not hasattr(dit, "action_embedding")
    assert not hasattr(dit, "action_output_head")


def test_action_dit_forward_shape():
    """ActionDiT forward should produce (B, T, action_dim)."""
    from touchwam.models.action_backbone.separate_action_dit import ActionDiT

    dit = ActionDiT(
        action_dim=7,
        dim=64,
        ffn_dim=128,
        num_heads=4,
        num_layers=2,
        video_dim=128,
        bridge_layers=(0, 1),
        variant="joint_cross_attn",
    )
    actions = torch.randn(2, 5, 7)
    bridges = {bid: torch.randn(2, 10, 128) for bid in (0, 1)}
    timestep = torch.tensor([0.5, 0.8])

    out = dit(actions, bridges, timestep)
    assert out.shape == (2, 5, 7)


def test_action_dit_joint_cross_attn_context_shape_and_effect():
    """joint_cross_attn should accept action-owned raw text/proprio context."""
    from touchwam.models.action_backbone.separate_action_dit import ActionDiT

    torch.manual_seed(0)
    dit = ActionDiT(
        action_dim=7,
        dim=32,
        ffn_dim=64,
        num_heads=4,
        num_layers=2,
        video_dim=48,
        bridge_layers=(0, 1),
        variant="joint_cross_attn",
        text_dim=16,
    ).eval()
    actions = torch.randn(2, 5, 7)
    bridges = {bid: torch.randn(2, 10, 48) for bid in (0, 1)}
    timestep = torch.tensor([0.5, 0.8])
    context_a = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(11))
    context_b = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(22))
    context_mask = torch.ones(2, 4, dtype=torch.bool)

    with torch.no_grad():
        out_a = dit(actions, bridges, timestep, context=context_a, context_mask=context_mask)
        out_b = dit(actions, bridges, timestep, context=context_b, context_mask=context_mask)

    assert out_a.shape == (2, 5, 7)
    assert not torch.allclose(out_a, out_b, atol=1e-5)


def test_sinusoidal_positional_encoding_shape():
    """SinusoidalPositionalEncoding maps (B, T) timesteps to (B, T, dim)."""
    from touchwam.models.action_backbone.components import SinusoidalPositionalEncoding

    pe = SinusoidalPositionalEncoding(embedding_dim=64)
    t = torch.rand(2, 10)
    out = pe(t)
    assert out.shape == (2, 10, 64)


def test_action_encoder_shape_per_sample_timestep():
    """ActionEncoder should accept (B,) timestep and broadcast to (B, T)."""
    from touchwam.models.action_backbone.components import ActionEncoder

    enc = ActionEncoder(action_dim=14, hidden_dim=64)
    actions = torch.randn(2, 10, 14)
    t = torch.rand(2)
    out = enc(actions, t)
    assert out.shape == (2, 10, 64)


def test_action_encoder_shape_per_token_timestep():
    """ActionEncoder should accept (B, T) timestep directly."""
    from touchwam.models.action_backbone.components import ActionEncoder

    enc = ActionEncoder(action_dim=14, hidden_dim=64)
    actions = torch.randn(2, 10, 14)
    t = torch.rand(2, 10)
    out = enc(actions, t)
    assert out.shape == (2, 10, 64)


def test_action_encoder_timestep_mismatch_raises():
    """ActionEncoder should reject mismatched timestep shapes."""
    from touchwam.models.action_backbone.components import ActionEncoder

    enc = ActionEncoder(action_dim=14, hidden_dim=64)
    actions = torch.randn(2, 10, 14)
    with pytest.raises(ValueError):
        enc(actions, torch.rand(3))
    with pytest.raises(ValueError):
        enc(actions, torch.rand(2, 7))


def test_action_output_mlp_shape():
    """ActionOutputMLP should produce (B, T, action_dim)."""
    from touchwam.models.action_backbone.components import ActionOutputMLP

    head = ActionOutputMLP(input_dim=128, hidden_dim=64, action_dim=14)
    x = torch.randn(2, 10, 128)
    out = head(x)
    assert out.shape == (2, 10, 14)


def test_state_encoder_accepts_single_deploy_state():
    """SingleSystem state encoder should match dual-system's [D] deploy proprio input."""
    from touchwam.models.action_backbone.components import StateEncoder

    enc = StateEncoder(state_dim=14, hidden_dim=64)
    out = enc(torch.randn(14))
    assert out.shape == (1, 1, 64)


def test_action_output_mlp_small_random_init():
    """Weights should be small-random (std=0.02), biases zero on both layers."""
    from touchwam.models.action_backbone.components import ActionOutputMLP

    head = ActionOutputMLP(input_dim=128, hidden_dim=64, action_dim=14)
    assert torch.all(head.layer1.bias == 0)
    assert torch.all(head.layer2.bias == 0)
    for w in (head.layer1.weight, head.layer2.weight):
        assert not torch.all(w == 0), "weights should be small-random, not zero"
        assert w.abs().max() < 0.2, "weights should be small (std ~ 0.02)"


