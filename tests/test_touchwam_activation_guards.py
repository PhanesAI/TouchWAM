"""Activation guards of TactileFlowBlock: identity inside the caps, bounded outside."""

import math

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from touchwam.models.architectures.touchwam.architecture import TouchWAMArchitecture
from touchwam.models.architectures.touchwam.modules import (
    ACTIVATION_GUARD_CAPS,
    CrossAttention,
    TactileFlowBlock,
    _relative_row_cap,
    _row_norm_cap,
)

WIDTH, HEADS, VIDEO, ACTION = 32, 4, 64, 48


def _block(dtype=torch.float32, guards=True):
    torch.manual_seed(7)
    blk = TactileFlowBlock(WIDTH, HEADS, VIDEO, ACTION, action_write="history").to(dtype)
    blk.open_write_bridge()
    with torch.no_grad():  # a trained-like, non-zero write-back
        for w in (blk.write_video, blk.write_action):
            w.out.weight.normal_(0, 0.02)
    if not guards:
        blk.set_activation_guards(None)
    return blk


def _inputs(dtype=torch.float32, scale=1.0, batch=2, s_v=16, s_a=8, s_f=12, s_h=8):
    torch.manual_seed(11)
    return [
        torch.randn(batch, s_f, WIDTH, dtype=dtype) * scale,
        torch.randn(batch, s_h, WIDTH, dtype=dtype) * scale,
        torch.ones(batch, s_f, dtype=torch.bool),
        torch.ones(batch, s_h, dtype=torch.bool),
        torch.randn(batch, WIDTH, dtype=dtype) * scale,
        torch.randn(batch, s_v, VIDEO, dtype=dtype) * 5,
        torch.randn(batch, s_a, ACTION, dtype=dtype) * 5,
    ]


def _run(blk, xs, use_checkpoint=False):
    xs = [x.clone().requires_grad_(x.is_floating_point()) for x in xs]
    fn = lambda *a: blk(*a, clean_video_tokens=4)  # noqa: E731
    out = checkpoint(fn, *xs, use_reentrant=False) if use_checkpoint else fn(*xs)
    loss = sum((o.float() * torch.linspace(-1, 1, o.shape[-1], dtype=torch.float32)).sum() for o in out)
    loss.backward()
    grads = [x.grad for x in xs if x.is_floating_point()] + [p.grad for p in blk.parameters()]
    return out, grads


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_bit_identical_inside_caps(dtype, use_checkpoint):
    """Healthy activations: forward and every gradient are bit-identical with and without guards."""
    ref_blk, g_blk = _block(dtype, guards=False), _block(dtype, guards=True)
    xs = _inputs(dtype)
    with torch.backends.mkldnn.flags(enabled=False) if dtype == torch.bfloat16 else torch.enable_grad():
        out_ref, grad_ref = _run(ref_blk, xs, use_checkpoint)
        out_g, grad_g = _run(g_blk, xs, use_checkpoint)
    for a, b in zip(out_ref, out_g):
        assert torch.equal(a, b)
    for a, b in zip(grad_ref, grad_g):
        assert (a is None and b is None) or torch.equal(a, b)
    stats = g_blk.pop_guard_stats()
    assert stats and all(float(v) <= 1.0 for v in stats.values())  # nothing was binding


def test_eval_mode_records_nothing():
    blk = _block().eval()
    with torch.no_grad():
        blk(*_inputs(), clean_video_tokens=4)
    assert blk.pop_guard_stats() == {}


def test_exploding_block_stays_bounded():
    """The 14k failure pattern (huge time embedding, AdaLN, q/k, residual stream): all bounded, finite."""
    blk = _block()
    with torch.no_grad():
        blk.modulation[1].weight.mul_(300)
        blk.self_attn.q.weight.mul_(200)
        blk.self_attn.k.weight.mul_(200)
        blk.ffn[2].weight.mul_(500)
        for w in (blk.write_video, blk.write_action):
            w.v.weight.mul_(1e3)
            w.out.weight.mul_(1e3)
    xs = _inputs(scale=1e3)
    future, video, action = blk(*xs, clean_video_tokens=4)
    for t in (future, video, action):
        assert torch.isfinite(t).all()
    assert torch.linalg.vector_norm(future, dim=-1).max() <= ACTIVATION_GUARD_CAPS["future"] * (1 + 1e-5)
    dv = torch.linalg.vector_norm(video - xs[5], dim=-1) / torch.linalg.vector_norm(xs[5], dim=-1)
    da = torch.linalg.vector_norm(action - xs[6], dim=-1) / torch.linalg.vector_norm(xs[6], dim=-1)
    assert dv.max() <= ACTIVATION_GUARD_CAPS["video_write"] * (1 + 1e-4)
    assert da.max() <= ACTIVATION_GUARD_CAPS["action_write"] * (1 + 1e-4)
    stats = blk.pop_guard_stats()
    for key in ("time", "shift_a", "scale_a", "self_attn_q", "self_attn_k", "video_write", "action_write"):
        assert float(stats[key]) > 1.0, key  # binding
    unguarded = _block(guards=False)
    unguarded.load_state_dict(blk.state_dict())
    f2, v2, a2 = unguarded(*xs, clean_video_tokens=4)
    assert torch.linalg.vector_norm(v2 - xs[5], dim=-1).max() > 10 * torch.linalg.vector_norm(video - xs[5], dim=-1).max()


def test_logit_bound_per_head():
    attn = CrossAttention(WIDTH, WIDTH, WIDTH, HEADS)
    attn.qk_caps = (3.0, 4.0)
    torch.manual_seed(0)
    q_in, ctx = torch.randn(1, 5, WIDTH) * 1e4, torch.randn(1, 7, WIDTH) * 1e4
    valid = torch.ones(1, 7, dtype=torch.bool)
    captured = {}
    real = torch.nn.functional.scaled_dot_product_attention

    def capture(q, k, v, attn_mask=None):
        captured["q"], captured["k"] = q, k
        return real(q, k, v, attn_mask=attn_mask)

    torch.nn.functional.scaled_dot_product_attention = capture
    try:
        attn(q_in, ctx, valid)
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
    q, k = captured["q"], captured["k"]
    assert torch.linalg.vector_norm(q, dim=-1).max() <= 3.0 * (1 + 1e-5)
    assert torch.linalg.vector_norm(k, dim=-1).max() <= 4.0 * (1 + 1e-5)
    logits = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    assert logits.abs().max() <= 3.0 * 4.0 / math.sqrt(q.shape[-1]) * (1 + 1e-5)


def test_projection_gradients():
    """Outside the cap: radial gradient zero, tangential kept; the reference of the write cap gets none."""
    x = torch.tensor([[3.0, 4.0, 0.0]], requires_grad=True)  # norm 5 > cap 1
    y = _row_norm_cap(x, 1.0)
    assert torch.allclose(torch.linalg.vector_norm(y), torch.tensor(1.0))
    (y * x.detach()).sum().backward()  # upstream gradient along x: radial
    assert x.grad.abs().max() < 1e-6
    x.grad = None
    _row_norm_cap(x, 1.0)[0, 2].backward()  # tangential direction
    assert x.grad[0, 2] > 0
    d = torch.randn(2, 4, 8, requires_grad=True)
    ref = torch.randn(2, 4, 8, requires_grad=True)
    (_relative_row_cap(d * 100, ref, 0.1).sum()).backward()
    assert ref.grad is None
    x = torch.randn(4, 8, requires_grad=True)  # inside the cap: gradient is exactly the identity
    _row_norm_cap(x, 1e6).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_caps_do_not_bind_on_unit_inputs():
    assert all(v > 0 for v in ACTIVATION_GUARD_CAPS.values())
    x = torch.randn(3, 10, 16)
    assert torch.equal(_row_norm_cap(x, 1e3), x)


def test_architecture_guard_metrics():
    blocks = nn.ModuleList([_block(), _block()])
    fake = nn.Module()
    fake.touch_v2 = nn.Module()
    fake.touch_v2.blocks = blocks
    blocks[0](*_inputs(), clean_video_tokens=4)
    with torch.no_grad():
        blocks[1].modulation[1].weight.mul_(1e3)
    blocks[1](*_inputs(), clean_video_tokens=4)
    out = TouchWAMArchitecture.pop_touch_guard_metrics(fake)
    assert set(out) == {f"touch_guard/{k}" for k in ACTIVATION_GUARD_CAPS} | {"touch_guard_binding"}
    assert out["touch_guard/shift_a"] > 1.0 and out["touch_guard_binding"] >= 1
    assert TouchWAMArchitecture.pop_touch_guard_metrics(fake)["touch_guard_binding"] == 0  # cleared


def test_empty_tensors_record_nothing():
    stats = {}
    assert _row_norm_cap(torch.zeros(2, 0, 8), 1.0, stats, "x").shape == (2, 0, 8)
    assert _relative_row_cap(torch.zeros(2, 0, 8), torch.zeros(2, 0, 8), 0.5, stats, "y").shape == (2, 0, 8)
    assert stats == {}


def test_scale_is_clamped_per_element():
    """A single exploding AdaLN scale channel is bounded element-wise, not only by the row norm."""
    blk = _block()
    with torch.no_grad():
        blk.modulation[1].weight.zero_()
        blk.modulation[1].bias.zero_()
        blk.modulation[1].bias[WIDTH + 3] = 12.0  # scale_a channel 3 (row norm 12 < cap 15)
    blk(*_inputs(), clean_video_tokens=4)
    stats = blk.pop_guard_stats()
    assert float(stats["scale_a_abs"]) == pytest.approx(12.0 / ACTIVATION_GUARD_CAPS["scale_a_abs"])
    assert float(stats["scale_a"]) <= 1.0  # the row cap alone would not have bound


def test_output_head_spectral_cap():
    from touchwam.models.architectures.touchwam.modules import OUTPUT_HEAD_SPECTRAL_CAP, _spectral_cap, _spectral_sigma
    torch.manual_seed(3)
    w = torch.randn(16, 32) * 0.05
    assert torch.equal(_spectral_cap(w, OUTPUT_HEAD_SPECTRAL_CAP), w)  # healthy head: unchanged
    big = torch.randn(16, 32) * 50
    assert float(_spectral_sigma(_spectral_cap(big, OUTPUT_HEAD_SPECTRAL_CAP))) <= OUTPUT_HEAD_SPECTRAL_CAP * 1.001
