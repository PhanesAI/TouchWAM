"""Tests for stateless VA-read spectral and bias caps in TactileFlowBlock."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from touchwam.models.architectures.touchwam.modules import (
    READ_VA_CAPS,
    TactileFlowBlock,
    _spectral_cap,
    _spectral_sigma,
    _vector_norm_cap,
)


def _make_block(width=32, heads=4, video_dim=64, action_dim=48, dtype=torch.float32):
    torch.manual_seed(7)
    blk = TactileFlowBlock(width, heads, video_dim, action_dim, action_write="history").to(dtype)
    blk.open_write_bridge()
    return blk


def _make_inputs(batch=2, s_v=16, s_a=8, s_f=12, s_h=8, width=32, video_dim=64, action_dim=48, dtype=torch.float32):
    torch.manual_seed(11)
    return (
        torch.randn(batch, s_f, width, dtype=dtype),
        torch.randn(batch, s_h, width, dtype=dtype),
        torch.ones(batch, s_f, dtype=torch.bool),
        torch.ones(batch, s_h, dtype=torch.bool),
        torch.randn(batch, width, dtype=dtype),
        torch.randn(batch, s_v, video_dim, dtype=dtype),
        torch.randn(batch, s_a, action_dim, dtype=dtype),
    )


def test_spectral_sigma_accuracy_and_edge_cases():
    torch.manual_seed(0)
    # Rectangular (m < n), square (m == n), tall (m > n), and rank-1 spike.
    for shape in [(32, 128), (64, 64), (48, 16)]:
        w = torch.randn(*shape)
        exact = torch.linalg.svdvals(w)[0].item()
        est = _spectral_sigma(w).item()
        assert est == pytest.approx(exact, rel=1e-3)

    # Strong rank-1 spike (like hole_8k..20k)
    w = torch.randn(32, 128) * 0.05
    u = torch.randn(32)
    u = u / u.norm()
    v = torch.randn(128)
    v = v / v.norm()
    w = w + 12.0 * torch.outer(u, v)
    exact = torch.linalg.svdvals(w)[0].item()
    assert _spectral_sigma(w).item() == pytest.approx(exact, rel=1e-4)

    # Near-degenerate top-2 singular values: estimate stays between sigma2 and sigma1.
    q1, _ = torch.linalg.qr(torch.randn(32, 32))
    q2, _ = torch.linalg.qr(torch.randn(32, 32))
    s = torch.linspace(0.5, 2.0, 32)
    s[-2] = 1.99
    s[-1] = 2.00
    w_deg = q1 @ torch.diag(s) @ q2.T
    est_deg = _spectral_sigma(w_deg).item()
    assert 1.989 <= est_deg <= 2.001

    # Huge and tiny scales never overflow/underflow.
    for scale in (1e12, 1e-12):
        w_s = torch.randn(16, 32) * scale
        exact_s = torch.linalg.svdvals(w_s)[0].item()
        est_s = _spectral_sigma(w_s).item()
        assert est_s == pytest.approx(exact_s, rel=1e-3)

    # All-zero matrix is finite and produces finite zero gradient.
    w_zero = torch.zeros(16, 32, requires_grad=True)
    out = _spectral_cap(w_zero, cap=2.0)
    assert torch.equal(out, w_zero)
    out.sum().backward()
    assert torch.isfinite(w_zero.grad).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bit_exact_equivalence_below_caps(dtype):
    blk_capped = _make_block(dtype=dtype)
    blk_raw = _make_block(dtype=dtype)
    blk_raw.load_state_dict(blk_capped.state_dict(), strict=True)
    blk_raw.read_caps = None

    # Confirm all ratios sit strictly below 1.0 at random init.
    ratios = blk_capped.read_cap_ratios()
    assert all(val < 1.0 for val in ratios.values()), ratios

    args_a = _make_inputs(dtype=dtype)
    args_b = tuple(t.clone() for t in args_a)
    out_a = blk_capped(*args_a, clean_video_tokens=4)
    out_b = blk_raw(*args_b, clean_video_tokens=4)
    for a, b in zip(out_a, out_b):
        assert torch.equal(a, b)

    # Gradients are also bit-identical below caps (some x86 CPUs lack DNNL bf16 backward).
    loss_a = sum(t.float().square().mean() for t in out_a)
    loss_b = sum(t.float().square().mean() for t in out_b)
    try:
        loss_a.backward()
        loss_b.backward()
    except RuntimeError as exc:
        if dtype == torch.bfloat16 and "DNNL does not support bf16" in str(exc):
            return
        raise
    for (na, pa), (nb, pb) in zip(blk_capped.named_parameters(), blk_raw.named_parameters()):
        assert na == nb
        assert torch.equal(pa.grad, pb.grad), f"grad mismatch at {na}"


def test_cap_enforces_folded_spectral_and_bias_bounds():
    blk = _make_block()
    with torch.no_grad():
        # Blow up weight directly AND try bypassing via LayerNorm gamma.
        blk.video_read[1].weight.mul_(20.0)
        blk.video_read[0].weight.mul_(3.0)
        blk.video_read[0].bias.fill_(1.0)
        blk.video_read[1].bias.fill_(1.0)
        blk.action_read[1].weight.mul_(20.0)
        blk.action_read[0].bias.fill_(1.0)
        blk.action_read[1].bias.fill_(1.0)
        blk.read_norm.weight.mul_(4.0)
        blk.read_norm.bias.fill_(1.0)
        blk.read_va.q.weight.mul_(15.0)
        blk.read_va.q.bias.fill_(1.0)
        blk.read_va.k.weight.mul_(15.0)

    ratios = blk.read_cap_ratios()
    assert all(val > 1.0 for val in ratios.values()), ratios

    # Check effective folded singular values & bias norms match caps.
    caps = blk.read_caps
    w_vr = _spectral_cap(blk.video_read[1].weight, caps["video_read_weight"], gamma=blk.video_read[0].weight)
    assert torch.linalg.svdvals(w_vr * blk.video_read[0].weight[None])[0].item() == pytest.approx(
        caps["video_read_weight"], rel=1e-3
    )
    w_q = _spectral_cap(blk.read_va.q.weight, caps["read_va_q_weight"], gamma=blk.read_norm.weight)
    assert torch.linalg.svdvals(w_q * blk.read_norm.weight[None])[0].item() == pytest.approx(
        caps["read_va_q_weight"], rel=1e-3
    )
    w_k = _spectral_cap(blk.read_va.k.weight, caps["read_va_k_weight"])
    assert torch.linalg.svdvals(w_k)[0].item() == pytest.approx(caps["read_va_k_weight"], rel=1e-3)
    for b, key in [
        (blk.video_read[0].bias, "video_read_ln_bias"),
        (blk.video_read[1].bias, "video_read_bias"),
        (blk.read_norm.bias, "read_norm_bias"),
        (blk.read_va.q.bias, "read_va_q_bias"),
    ]:
        assert torch.linalg.vector_norm(_vector_norm_cap(b, caps[key])).item() == pytest.approx(caps[key], rel=1e-5)


def test_zero_radial_gradient_when_binding_and_finite_at_zero_bias():
    # Zero-initialized bias must produce finite gradient.
    b0 = torch.zeros(32, requires_grad=True)
    (_vector_norm_cap(b0, cap=0.5) * torch.arange(32, dtype=torch.float32)).sum().backward()
    assert torch.isfinite(b0.grad).all()

    # When binding, Euler homogeneity yields zero radial gradient on W, gamma, and bias.
    torch.manual_seed(3)
    w = (torch.randn(32, 64) * 2.0).requires_grad_(True)
    gamma = (torch.ones(64) * 1.5).requires_grad_(True)
    bias = (torch.randn(32) * 2.0).requires_grad_(True)
    cap_w, cap_b = 2.0, 0.5
    assert _spectral_sigma(w, gamma).item() > cap_w
    assert bias.norm().item() > cap_b

    x = torch.randn(4, 64)
    y = torch.nn.functional.linear(x * gamma, _spectral_cap(w, cap_w, gamma=gamma), _vector_norm_cap(bias, cap_b))
    (y.square().sum()).backward()

    w_radial = (w.grad * w).sum().abs().item() / (w.grad.norm().item() * w.norm().item() + 1e-12)
    g_radial = (gamma.grad * gamma).sum().abs().item() / (gamma.grad.norm().item() * gamma.norm().item() + 1e-12)
    b_radial = (bias.grad * bias).sum().abs().item() / (bias.grad.norm().item() * bias.norm().item() + 1e-12)
    assert w_radial < 1e-4
    assert g_radial < 1e-4
    assert b_radial < 1e-5


def test_gradient_checkpointing_parity_while_binding():
    blk_plain = _make_block()
    with torch.no_grad():
        blk_plain.video_read[1].weight.mul_(12.0)
        blk_plain.read_va.q.weight.mul_(10.0)
        blk_plain.read_va.k.weight.mul_(10.0)
        blk_plain.video_read[0].bias.fill_(0.5)
        blk_plain.read_norm.bias.fill_(0.5)

    blk_ckpt = _make_block()
    blk_ckpt.load_state_dict(blk_plain.state_dict(), strict=True)

    args_a = _make_inputs()
    args_b = tuple(t.clone() for t in args_a)

    out_a = blk_plain(*args_a, clean_video_tokens=4)
    out_b = checkpoint(lambda *xs: blk_ckpt(*xs, clean_video_tokens=4), *args_b, use_reentrant=False)
    for a, b in zip(out_a, out_b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    sum(t.square().mean() for t in out_a).backward()
    sum(t.square().mean() for t in out_b).backward()
    for (na, pa), (nb, pb) in zip(blk_plain.named_parameters(), blk_ckpt.named_parameters()):
        assert na == nb
        torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-5, atol=1e-6, msg=f"mismatch at {na}")


def test_state_dict_keys_unchanged_and_strict_load():
    blk = _make_block()
    keys = set(blk.state_dict().keys())
    assert not any("cap" in k or "parametrizations" in k or "_u" in k for k in keys)
    other = _make_block()
    other.read_caps = None
    blk.load_state_dict(other.state_dict(), strict=True)


def test_caps_prevent_rank1_logit_explosion_under_adamw():
    """Adversarial rank-1 push via AdamW explodes without caps, stays bounded with caps."""
    def run_steps(enable_caps: bool):
        blk = _make_block(width=32, heads=4, video_dim=64, action_dim=32)
        if not enable_caps:
            blk.read_caps = None
        opt = torch.optim.AdamW(blk.parameters(), lr=5e-2, weight_decay=0.01)
        torch.manual_seed(99)
        video = torch.randn(2, 16, 64)
        action = torch.randn(2, 8, 32)
        future = torch.randn(2, 8, 32)
        for _ in range(80):
            opt.zero_grad()
            caps = blk.read_caps
            if caps is None:
                va_v = blk.video_read(video)
                va_a = blk.action_read(action)
                q = blk.read_va.q(blk.read_norm(future))
                k = blk.read_va.k(torch.cat((va_v, va_a), dim=1))
            else:
                va_v = blk._read_proj(
                    blk.video_read, video,
                    weight_cap=caps["video_read_weight"],
                    ln_bias_cap=caps["video_read_ln_bias"],
                    bias_cap=caps["video_read_bias"],
                )
                va_a = blk._read_proj(
                    blk.action_read, action,
                    weight_cap=caps["action_read_weight"],
                    ln_bias_cap=caps["action_read_ln_bias"],
                    bias_cap=caps["action_read_bias"],
                )
                rn = blk.read_norm
                rq = torch.nn.functional.layer_norm(
                    future, rn.normalized_shape, rn.weight,
                    _vector_norm_cap(rn.bias, caps["read_norm_bias"]), rn.eps,
                )
                q = torch.nn.functional.linear(
                    rq,
                    _spectral_cap(blk.read_va.q.weight, caps["read_va_q_weight"], gamma=rn.weight),
                    _vector_norm_cap(blk.read_va.q.bias, caps["read_va_q_bias"]),
                )
                k = torch.nn.functional.linear(
                    torch.cat((va_v, va_a), dim=1),
                    _spectral_cap(blk.read_va.k.weight, caps["read_va_k_weight"]),
                    blk.read_va.k.bias,
                )
            # Adversarial objective: maximize video-vs-action logit separation
            logits = (q @ k.transpose(-1, -2)) / (8.0 ** 0.5)
            loss = -(logits[..., :16].mean() - logits[..., 16:].mean())
            loss.backward()
            opt.step()
        return float(logits.abs().max().item()), float(va_v.abs().max().item())

    uncapped_logit, uncapped_va = run_steps(False)
    capped_logit, capped_va = run_steps(True)
    assert uncapped_logit > 200.0
    assert capped_logit < uncapped_logit * 0.1
    assert capped_va < uncapped_va * 0.25
