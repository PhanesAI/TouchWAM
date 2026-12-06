"""Custom Triton memory-bandwidth fused kernels for frozen ``UnifiedTactileEncoder`` inference."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _gelu_exact_inplace_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = 0.5 * x * (1.0 + tl.extra.cuda.libdevice.erf(x * 0.7071067811865476))
    tl.store(x_ptr + offs, y.to(x_ptr.dtype.element_ty), mask=mask)


def triton_gelu_exact_(x: Tensor) -> Tensor:
    """In-place exact ``F.gelu(x, approximate=none)`` on any dense CUDA layout (NCHW, NHWC, etc.)."""
    dense = (
        x.is_contiguous()
        or (x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last))
        or (x.ndim == 5 and x.is_contiguous(memory_format=torch.channels_last_3d))
    )
    if not dense:
        return F.gelu(x)
    n = x.numel()
    BLOCK = 2048
    _gelu_exact_inplace_kernel[(triton.cdiv(n, BLOCK),)](x, n, BLOCK=BLOCK, num_warps=8)
    return x


@triton.jit
def _add_layernorm_inplace_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    n_rows,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps,
    HAS_RES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    ptrs = row * D + cols
    x = tl.load(x_ptr + ptrs, mask=cmask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(res_ptr + ptrs, mask=cmask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(x_ptr + ptrs, x.to(x_ptr.dtype.element_ty), mask=cmask)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(cmask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    inv_std = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    y = diff * inv_std * w + b
    tl.store(y_ptr + ptrs, y.to(y_ptr.dtype.element_ty), mask=cmask)


def triton_add_layernorm_(
    x: Tensor,
    residual: Optional[Tensor],
    weight: Tensor,
    bias: Tensor,
    eps: float = 1e-5,
    out_dtype: Optional[torch.dtype] = None,
) -> tuple[Tensor, Tensor]:
    xc = x if x.is_contiguous() else x.contiguous()
    has_res = residual is not None
    rc = (residual if residual.is_contiguous() else residual.contiguous()) if has_res else xc
    y = torch.empty(xc.shape, dtype=(out_dtype or xc.dtype), device=xc.device)
    d = xc.shape[-1]
    n_rows = xc.numel() // d
    block_d = triton.next_power_of_2(d)
    _add_layernorm_inplace_kernel[(n_rows,)](
        xc,
        rc,
        weight.contiguous(),
        bias.contiguous(),
        y,
        n_rows,
        D=d,
        BLOCK_D=block_d,
        eps=float(eps),
        HAS_RES=has_res,
        num_warps=4 if block_d <= 512 else 8,
    )
    return xc, y


@triton.jit
def _qkv_split_rope_bhsd_kernel(
    qkv_ptr,
    cos_ptr,
    sin_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    B,
    L,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    ROT_BATCH_STRIDE,
    HAS_ROT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid % H
    bl = pid // H
    l = bl % L
    b = bl // L
    if b >= B:
        return

    d_offs = tl.arange(0, BLOCK_D)
    dmask = d_offs < D

    qkv_base = (b.to(tl.int64) * L + l) * (3 * H * D)
    out_base = ((b.to(tl.int64) * H + h) * L + l) * D

    q_in = qkv_base + h * D
    k_in = qkv_base + (H + h) * D
    v_in = qkv_base + (2 * H + h) * D

    v_val = tl.load(qkv_ptr + v_in + d_offs, mask=dmask, other=0.0)
    tl.store(v_ptr + out_base + d_offs, v_val, mask=dmask)

    if not HAS_ROT:
        q_val = tl.load(qkv_ptr + q_in + d_offs, mask=dmask, other=0.0)
        k_val = tl.load(qkv_ptr + k_in + d_offs, mask=dmask, other=0.0)
        tl.store(q_ptr + out_base + d_offs, q_val, mask=dmask)
        tl.store(k_ptr + out_base + d_offs, k_val, mask=dmask)
        return

    rot_base = b.to(tl.int64) * ROT_BATCH_STRIDE + l * R
    is_a = d_offs < R
    is_b = (d_offs >= R) & (d_offs < 2 * R)
    pair_idx = tl.where(is_a, d_offs, tl.where(is_b, d_offs - R, 0))
    cos = tl.load(cos_ptr + rot_base + pair_idx, mask=is_a | is_b, other=1.0).to(tl.float32)
    sin = tl.load(sin_ptr + rot_base + pair_idx, mask=is_a | is_b, other=0.0).to(tl.float32)

    partner_offs = tl.where(is_a, d_offs + R, tl.where(is_b, d_offs - R, d_offs))

    q_self = tl.load(qkv_ptr + q_in + d_offs, mask=dmask, other=0.0).to(tl.float32)
    q_part = tl.load(qkv_ptr + q_in + partner_offs, mask=dmask, other=0.0).to(tl.float32)
    q_rot = tl.where(is_a, q_self * cos - q_part * sin, tl.where(is_b, q_part * sin + q_self * cos, q_self))
    tl.store(q_ptr + out_base + d_offs, q_rot.to(q_ptr.dtype.element_ty), mask=dmask)

    k_self = tl.load(qkv_ptr + k_in + d_offs, mask=dmask, other=0.0).to(tl.float32)
    k_part = tl.load(qkv_ptr + k_in + partner_offs, mask=dmask, other=0.0).to(tl.float32)
    k_rot = tl.where(is_a, k_self * cos - k_part * sin, tl.where(is_b, k_part * sin + k_self * cos, k_self))
    tl.store(k_ptr + out_base + d_offs, k_rot.to(k_ptr.dtype.element_ty), mask=dmask)


def triton_qkv_split_rope_bhsd(
    qkv: Tensor,
    heads: int,
    rot: Optional[tuple[Tensor, Tensor]],
) -> tuple[Tensor, Tensor, Tensor]:
    b, l, w3 = qkv.shape
    w = w3 // 3
    d = w // heads
    qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
    q = torch.empty((b, heads, l, d), dtype=qkv_c.dtype, device=qkv_c.device)
    k = torch.empty((b, heads, l, d), dtype=qkv_c.dtype, device=qkv_c.device)
    v = torch.empty((b, heads, l, d), dtype=qkv_c.dtype, device=qkv_c.device)
    has_rot = rot is not None
    if has_rot:
        cos, sin = rot[0].contiguous(), rot[1].contiguous()
        r = cos.shape[-1]
        rot_b_stride = 0 if cos.shape[0] == 1 else l * r
    else:
        cos = sin = qkv_c
        r = 0
        rot_b_stride = 0
    block_d = triton.next_power_of_2(d)
    _qkv_split_rope_bhsd_kernel[(b * l * heads,)](
        qkv_c,
        cos,
        sin,
        q,
        k,
        v,
        b,
        l,
        H=heads,
        D=d,
        R=r,
        ROT_BATCH_STRIDE=rot_b_stride,
        HAS_ROT=has_rot,
        BLOCK_D=block_d,
        num_warps=2 if block_d <= 64 else 4,
    )
    return q, k, v


@triton.jit
def _stretch_norm_224_kernel(
    maps_ptr,       # [BNT, C, H_in, W_in]
    sp_ptr,         # [BN, H_in, W_in]
    xs_ptr,         # [BN, 224] float32
    ys_ptr,         # [BN, 224] float32
    mask_ptr,       # [BN, 224, 224] bool/uint8
    out_ptr,        # [BNT, 224, 224, C] (channels_last)
    T,
    H_in,
    W_in,
    BNT,
    C: tl.constexpr,
    SHEARED: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """1-pass bilinear stretch (H_in x W_in -> 224x224) + ROI mask + (x*2-1)*mask -> NHWC BF16."""
    ih = tl.program_id(0)
    img_id = tl.program_id(1)
    if img_id >= BNT:
        return
    bn = img_id // T
    iw = tl.arange(0, BLOCK_W)
    wmask = iw < 224

    y_norm = tl.load(ys_ptr + bn.to(tl.int64) * 224 + ih)
    fy = ((y_norm + 1.0) * H_in - 1.0) * 0.5
    y0_f = tl.floor(fy)
    wy1 = fy - y0_f
    wy0 = 1.0 - wy1
    y0 = tl.maximum(tl.minimum(y0_f.to(tl.int32), H_in - 1), 0)
    y1 = tl.maximum(tl.minimum(y0_f.to(tl.int32) + 1, H_in - 1), 0)

    x_norm = tl.load(xs_ptr + bn.to(tl.int64) * 224 + iw, mask=wmask, other=0.0)
    fx = ((x_norm + 1.0) * W_in - 1.0) * 0.5
    x0_f = tl.floor(fx)
    wx1 = fx - x0_f
    wx0 = 1.0 - wx1
    x0 = tl.maximum(tl.minimum(x0_f.to(tl.int32), W_in - 1), 0)
    x1 = tl.maximum(tl.minimum(x0_f.to(tl.int32) + 1, W_in - 1), 0)

    m_val = tl.load(mask_ptr + (bn.to(tl.int64) * 224 + ih) * 224 + iw, mask=wmask, other=0)
    valid = wmask & (m_val != 0)

    sp_base = bn.to(tl.int64) * (H_in * W_in)
    idx00 = y0 * W_in + x0
    idx01 = y0 * W_in + x1
    idx10 = y1 * W_in + x0
    idx11 = y1 * W_in + x1
    s00 = (tl.load(sp_ptr + sp_base + idx00, mask=wmask, other=0) != 0).to(tl.float32)
    s01 = (tl.load(sp_ptr + sp_base + idx01, mask=wmask, other=0) != 0).to(tl.float32)
    s10 = (tl.load(sp_ptr + sp_base + idx10, mask=wmask, other=0) != 0).to(tl.float32)
    s11 = (tl.load(sp_ptr + sp_base + idx11, mask=wmask, other=0) != 0).to(tl.float32)

    map_base = img_id.to(tl.int64) * (C * H_in * W_in)
    out_row_base = (img_id.to(tl.int64) * 224 + ih) * 224

    for ci in tl.static_range(0, C):
        c_off = map_base + ci * (H_in * W_in)
        v00 = tl.load(maps_ptr + c_off + idx00, mask=wmask, other=0.0).to(tl.float32)
        v01 = tl.load(maps_ptr + c_off + idx01, mask=wmask, other=0.0).to(tl.float32)
        v10 = tl.load(maps_ptr + c_off + idx10, mask=wmask, other=0.0).to(tl.float32)
        v11 = tl.load(maps_ptr + c_off + idx11, mask=wmask, other=0.0).to(tl.float32)
        if SHEARED and ci > 0:
            v00 = (v00 - 0.5) * s00
            v01 = (v01 - 0.5) * s01
            v10 = (v10 - 0.5) * s10
            v11 = (v11 - 0.5) * s11
            interp = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11)
            interp = tl.where(valid, interp, 0.0) + 0.5
        else:
            v00 = v00 * s00
            v01 = v01 * s01
            v10 = v10 * s10
            v11 = v11 * s11
            interp = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11)
            interp = tl.where(valid, interp, 0.0)
        pix = tl.where(valid, interp * 2.0 - 1.0, 0.0)
        tl.store(out_ptr + (out_row_base + iw) * C + ci, pix.to(out_ptr.dtype.element_ty), mask=wmask)


def triton_tactile_stretch_norm(
    maps_bnt: Tensor,
    sp_bn: Tensor,
    xs_bn: Tensor,
    ys_bn: Tensor,
    mask_bn: Tensor,
    t_frames: int,
    sheared: bool,
    out_dtype: torch.dtype,
) -> Tensor:
    """1-pass stretch + mask + ``(x * 2 - 1) * mask`` -> NHWC ``(BNT, C, 224, 224)``."""
    bnt, c, h_in, w_in = maps_bnt.shape
    maps_c = maps_bnt.contiguous()
    sp_c = sp_bn.reshape(bnt // t_frames, h_in, w_in).contiguous()
    xs_c = xs_bn.float().contiguous()
    ys_c = ys_bn.float().contiguous()
    mask_c = mask_bn.reshape(bnt // t_frames, 224, 224).contiguous()
    out = torch.empty((bnt, c, 224, 224), dtype=out_dtype, device=maps_c.device, memory_format=torch.channels_last)
    _stretch_norm_224_kernel[(224, bnt)](
        maps_c,
        sp_c,
        xs_c,
        ys_c,
        mask_c,
        out,
        t_frames,
        h_in,
        w_in,
        bnt,
        C=c,
        SHEARED=bool(sheared),
        BLOCK_W=256,
        num_warps=4,
    )
    return out


@triton.jit
def _scale_mask_224_kernel(
    x_ptr,          # [BNT, C, 224, 224] contiguous
    sp_ptr,         # [BN, 224, 224] bool/uint8
    out_ptr,        # [BNT, 224, 224, C] channels_last
    T,
    BNT,
    C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    ih = tl.program_id(0)
    img_id = tl.program_id(1)
    if img_id >= BNT:
        return
    bn = img_id // T
    iw = tl.arange(0, BLOCK_W)
    wmask = iw < 224
    m_val = tl.load(sp_ptr + (bn.to(tl.int64) * 224 + ih) * 224 + iw, mask=wmask, other=0)
    valid = wmask & (m_val != 0)
    x_img_base = img_id.to(tl.int64) * (C * 224 * 224) + ih * 224
    out_row_base = (img_id.to(tl.int64) * 224 + ih) * 224
    for ci in tl.static_range(0, C):
        v = tl.load(x_ptr + x_img_base + ci * (224 * 224) + iw, mask=wmask, other=0.0).to(tl.float32)
        pix = tl.where(valid, v * 2.0 - 1.0, 0.0)
        tl.store(out_ptr + (out_row_base + iw) * C + ci, pix.to(out_ptr.dtype.element_ty), mask=wmask)


def triton_tactile_scale_mask_224(
    x_bnt: Tensor,
    sp_bn: Tensor,
    t_frames: int,
    out_dtype: torch.dtype,
) -> Tensor:
    """1-pass ``(x * 2 - 1).masked_fill(~spatial, 0)`` -> NHWC ``(BNT, C, 224, 224)``."""
    bnt, c, h, w = x_bnt.shape
    assert h == 224 and w == 224
    x_c = x_bnt.contiguous()
    sp_c = sp_bn.reshape(bnt // t_frames, 224, 224).contiguous()
    out = torch.empty((bnt, c, 224, 224), dtype=out_dtype, device=x_c.device, memory_format=torch.channels_last)
    _scale_mask_224_kernel[(224, bnt)](
        x_c, sp_c, out, t_frames, bnt, C=c, BLOCK_W=256, num_warps=4,
    )
    return out
