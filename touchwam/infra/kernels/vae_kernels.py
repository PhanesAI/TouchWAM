"""Custom Triton NDHWC (channels_last_3d) fused kernels for Wan VideoVAE38.

Uses 64-bit pointer arithmetic throughout (at B=48, T=11, H=192, W=160, C=160 the
padded tensor has 2.595B elements > INT32_MAX).
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _ndhwc_rms_norm_silu_pad_2d_kernel(
    x_ptr,
    in_b_ptr,
    g_ptr,
    b_ptr,
    y_ptr,
    T,
    HW,
    C: tl.constexpr,
    PAD_T: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    scale,
    HAS_IN_BIAS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """2D-grid NDHWC [optional in_bias + RMS_norm + SiLU + optional causal pad_t].

    Grid is ``(cdiv(HW, BLOCK_M), B * (T + PAD_T))`` so ``(b_idx, t_out)`` is scalar
    per CTA and padded prefix frames (``t_out < PAD_T``) store zeros and return early.
    """
    pid_hw = tl.program_id(0)
    bt_out = tl.program_id(1)
    T_out = T + PAD_T
    hw = pid_hw * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    rmask = hw < HW
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]

    out_row_base = bt_out.to(tl.int64) * HW
    out_ptrs = (out_row_base + hw.to(tl.int64))[:, None] * C + cols[None, :]

    if PAD_T > 0:
        b_idx = bt_out // T_out
        t_out = bt_out - b_idx * T_out
        if t_out < PAD_T:
            zeros = tl.zeros([BLOCK_M, BLOCK_C], dtype=y_ptr.dtype.element_ty)
            tl.store(y_ptr + out_ptrs, zeros, mask=mask)
            return
        in_row_base = (b_idx * T + (t_out - PAD_T)).to(tl.int64) * HW
        in_ptrs = (in_row_base + hw.to(tl.int64))[:, None] * C + cols[None, :]
    else:
        in_ptrs = out_ptrs

    x = tl.load(x_ptr + in_ptrs, mask=mask, other=0.0).to(tl.float32)
    if HAS_IN_BIAS:
        ib = tl.load(in_b_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        x = (x + ib[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
    norm_sq = tl.sum(x * x, axis=1)
    inv = tl.rsqrt(tl.maximum(norm_sq, 1e-24)) * scale
    g = tl.load(g_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    y = x * inv[:, None] * g[None, :]
    if HAS_BIAS:
        b = tl.load(b_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        y = y + b[None, :]
    y = y * tl.sigmoid(y)
    tl.store(y_ptr + out_ptrs, y.to(y_ptr.dtype.element_ty), mask=mask)


def triton_ndhwc_rms_norm_silu(
    x: Tensor,
    gamma: Tensor,
    bias,
    scale: float,
    *,
    in_bias: Optional[Tensor] = None,
    pad_t: int = 0,
) -> Tensor:
    """Fused [optional in_bias + RMS_norm + SiLU + optional causal pad_t] in NDHWC."""
    b, c, t, h, w = x.shape
    x_cl = (
        x
        if x.is_contiguous(memory_format=torch.channels_last_3d)
        else x.contiguous(memory_format=torch.channels_last_3d)
    )
    if pad_t > 0:
        y_cl = torch.empty((b, c, t + pad_t, h, w), dtype=x_cl.dtype, device=x_cl.device, memory_format=torch.channels_last_3d)
    else:
        y_cl = torch.empty_like(x_cl)
    hw = h * w
    block_c = triton.next_power_of_2(c)
    block_m = 16 if block_c <= 256 else (8 if block_c <= 512 else 4)
    g_flat = gamma.reshape(c).contiguous()
    has_bias = isinstance(bias, torch.Tensor) and bias.numel() == c
    b_flat = bias.reshape(c).contiguous() if has_bias else g_flat
    has_in_bias = in_bias is not None and in_bias.numel() == c
    ib_flat = in_bias.reshape(c).contiguous() if has_in_bias else g_flat
    grid = (triton.cdiv(hw, block_m), b * (t + pad_t))
    _ndhwc_rms_norm_silu_pad_2d_kernel[grid](
        x_cl,
        ib_flat,
        g_flat,
        b_flat,
        y_cl,
        t,
        hw,
        C=c,
        PAD_T=int(pad_t),
        BLOCK_M=block_m,
        BLOCK_C=block_c,
        scale=float(scale),
        HAS_IN_BIAS=has_in_bias,
        HAS_BIAS=has_bias,
        num_warps=4 if block_c <= 256 else 8,
    )
    return y_cl


@triton.jit
def _ndhwc_add_bias_residual_2d_inplace_kernel(
    x_ptr,
    bias_ptr,
    res_ptr,
    n_rows,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    """2D-tiled in-place NDHWC ``x += bias (+ residual)`` with zero modulo arithmetic."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    rmask = rows < n_rows
    cmask = cols < C
    mask = rmask[:, None] & cmask[None, :]
    ptrs = rows.to(tl.int64)[:, None] * C + cols[None, :]
    val = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(bias_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        val = (val + b[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
    if HAS_RES:
        r = tl.load(res_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        val = val + r
    tl.store(x_ptr + ptrs, val.to(x_ptr.dtype.element_ty), mask=mask)


def triton_ndhwc_add_bias_residual_(
    x: Tensor,
    bias: Optional[Tensor],
    residual: Optional[Tensor] = None,
) -> Tensor:
    """In-place 2D-tiled vectorized NDHWC ``x += bias (+ residual)``."""
    b, c, t, h, w = x.shape
    x_cl = (
        x
        if x.is_contiguous(memory_format=torch.channels_last_3d)
        else x.contiguous(memory_format=torch.channels_last_3d)
    )
    has_bias = bias is not None and bias.numel() == c
    has_res = residual is not None
    if not has_bias and not has_res:
        return x_cl
    if has_res:
        r_cl = (
            residual
            if residual.is_contiguous(memory_format=torch.channels_last_3d)
            else residual.contiguous(memory_format=torch.channels_last_3d)
        )
    else:
        r_cl = x_cl
    b_flat = bias.reshape(c).contiguous() if has_bias else x_cl
    n_rows = b * t * h * w
    block_c = triton.next_power_of_2(c)
    block_m = 16 if block_c <= 256 else (8 if block_c <= 512 else 4)
    _ndhwc_add_bias_residual_2d_inplace_kernel[(triton.cdiv(n_rows, block_m),)](
        x_cl,
        b_flat,
        r_cl,
        n_rows,
        C=c,
        BLOCK_M=block_m,
        BLOCK_C=block_c,
        HAS_BIAS=has_bias,
        HAS_RES=has_res,
        num_warps=4 if block_c <= 256 else 8,
    )
    return x_cl


@triton.jit
def _nhwc_pad_br_kernel(
    x_ptr,
    y_ptr,
    N,
    H,
    W,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fast NHWC bottom-right 1-pixel zero-pad: ``(N, H, W, C) -> (N, H+1, W+1, C)``."""
    pid = tl.program_id(0)
    H_out = H + 1
    W_out = W + 1
    n_out_rows = N * H_out * W_out
    out_rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_C)
    rmask = out_rows < n_out_rows
    cmask = cols < C
    out_mask = rmask[:, None] & cmask[None, :]
    out_ptrs = out_rows.to(tl.int64)[:, None] * C + cols[None, :]

    nh = out_rows // W_out
    w_idx = out_rows - nh * W_out
    n_idx = nh // H_out
    h_idx = nh - n_idx * H_out
    valid = rmask & (h_idx < H) & (w_idx < W)
    in_rows = (n_idx * H + h_idx) * W + w_idx
    in_mask = valid[:, None] & cmask[None, :]
    in_ptrs = in_rows.to(tl.int64)[:, None] * C + cols[None, :]
    val = tl.load(x_ptr + in_ptrs, mask=in_mask, other=0.0)
    tl.store(y_ptr + out_ptrs, val, mask=out_mask)


def triton_nhwc_pad_br(x: Tensor) -> Tensor:
    """Fast NHWC ``ZeroPad2d((0, 1, 0, 1))`` preserving ``channels_last`` with 1 pass."""
    n, c, h, w = x.shape
    x_cl = x if x.is_contiguous(memory_format=torch.channels_last) else x.contiguous(memory_format=torch.channels_last)
    y_cl = torch.empty((n, c, h + 1, w + 1), dtype=x_cl.dtype, device=x_cl.device, memory_format=torch.channels_last)
    block_c = triton.next_power_of_2(c)
    block_m = 16 if block_c <= 256 else (8 if block_c <= 512 else 4)
    n_out_rows = n * (h + 1) * (w + 1)
    _nhwc_pad_br_kernel[(triton.cdiv(n_out_rows, block_m),)](
        x_cl,
        y_cl,
        n,
        h,
        w,
        C=c,
        BLOCK_M=block_m,
        BLOCK_C=block_c,
        num_warps=4 if block_c <= 256 else 8,
    )
    return y_cl


@triton.jit
def _ndhwc_avg_down_add_kernel(
    main_ptr,
    skip_ptr,
    B,
    T_in,
    H_in,
    W_in,
    T_out,
    H_out,
    W_out,
    PAD_T: tl.constexpr,
    FACTOR_T: tl.constexpr,
    FACTOR_S: tl.constexpr,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row_id = tl.program_id(0)
    total_rows = B * T_out * H_out * W_out
    if row_id >= total_rows:
        return
    tmp = row_id
    w_o = tmp % W_out
    tmp = tmp // W_out
    h_o = tmp % H_out
    tmp = tmp // H_out
    t_o = tmp % T_out
    b_o = tmp // T_out

    cols = tl.arange(0, BLOCK_C)
    cmask = cols < C_OUT
    main_off = row_id.to(tl.int64) * C_OUT + cols
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    factor_total: tl.constexpr = FACTOR_T * FACTOR_S * FACTOR_S
    fs2: tl.constexpr = FACTOR_S * FACTOR_S
    for g in tl.static_range(0, GROUP_SIZE):
        f_idx = cols * GROUP_SIZE + g
        c_in = f_idx // factor_total
        rem = f_idx - c_in * factor_total
        ft = rem // fs2
        rem2 = rem - ft * fs2
        fh = rem2 // FACTOR_S
        fw = rem2 - fh * FACTOR_S

        t_in = t_o * FACTOR_T + ft - PAD_T
        h_in = h_o * FACTOR_S + fh
        w_in = w_o * FACTOR_S + fw
        in_valid = cmask & (t_in >= 0) & (t_in < T_in)
        skip_row = ((b_o * T_in + tl.maximum(t_in, 0)) * H_in + h_in) * W_in + w_in
        val = tl.load(skip_ptr + skip_row.to(tl.int64) * C_IN + c_in, mask=in_valid, other=0.0).to(tl.float32)
        acc = acc + val

    main_val = tl.load(main_ptr + main_off, mask=cmask, other=0.0).to(tl.float32)
    out = main_val + acc * (1.0 / GROUP_SIZE)
    tl.store(main_ptr + main_off, out.to(main_ptr.dtype.element_ty), mask=cmask)


def triton_ndhwc_avg_down_add_(
    main: Tensor,
    skip: Tensor,
    factor_t: int,
    factor_s: int,
    out_channels: int,
    group_size: int,
) -> Tensor:
    """In-place fused NDHWC ``main += AvgDown3D(skip)``."""
    b, c_in, t_in, h_in, w_in = skip.shape
    _, c_out, t_out, h_out, w_out = main.shape
    assert c_out == out_channels
    main_cl = (
        main
        if main.is_contiguous(memory_format=torch.channels_last_3d)
        else main.contiguous(memory_format=torch.channels_last_3d)
    )
    skip_cl = (
        skip
        if skip.is_contiguous(memory_format=torch.channels_last_3d)
        else skip.contiguous(memory_format=torch.channels_last_3d)
    )
    pad_t = (factor_t - t_in % factor_t) % factor_t
    total_rows = b * t_out * h_out * w_out
    block_c = triton.next_power_of_2(c_out)
    _ndhwc_avg_down_add_kernel[(total_rows,)](
        main_cl,
        skip_cl,
        b,
        t_in,
        h_in,
        w_in,
        t_out,
        h_out,
        w_out,
        PAD_T=pad_t,
        FACTOR_T=int(factor_t),
        FACTOR_S=int(factor_s),
        C_IN=c_in,
        C_OUT=c_out,
        GROUP_SIZE=int(group_size),
        BLOCK_C=block_c,
        num_warps=4 if block_c <= 256 else 8,
    )
    return main_cl
