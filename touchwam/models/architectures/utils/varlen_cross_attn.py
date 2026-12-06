"""FlashAttention-2 zero-copy split/varlen helpers for TouchWAM attention fast paths.

All kernels keep BF16/FP16 compute precision unchanged and honor
``torch.are_deterministic_algorithms_enabled()`` so deterministic numerical checks
use the exact same precision and repeatable kernel path.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import flash_attn

    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    flash_attn = None
    FLASH_ATTN_2_AVAILABLE = False

_CU_SEQLENS_Q_CACHE: dict[tuple[int, int, str], Tensor] = {}


def fa2_eligible(x: Tensor, num_heads: int) -> bool:
    if not FLASH_ATTN_2_AVAILABLE or not x.is_cuda:
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    d = x.shape[-1]
    return (d % num_heads == 0) and ((d // num_heads) <= 256)


def prepare_varlen_context(
    context: Optional[Tensor], context_mask: Optional[Tensor]
) -> Optional[tuple[Tensor, Tensor, int]]:
    """Pre-unpad ``context [B, L, D]`` using 2-D bool ``context_mask [B, L]`` once per forward.

    Returns ``(context_unpad [total_k, D], cu_seqlens_k [B+1], max_seqlen_k)`` or ``None``
    when FlashAttention-2 varlen is not applicable (CPU, FP32, non-2D mask, or all-empty mask).
    """
    if (
        not FLASH_ATTN_2_AVAILABLE
        or context is None
        or context_mask is None
        or not context.is_cuda
        or context.dtype not in (torch.bfloat16, torch.float16)
        or context.ndim != 3
        or context_mask.ndim != 2
    ):
        return None
    b, l, d = context.shape
    if context_mask.shape != (b, l):
        return None
    valid_idx = context_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return None
    lens = context_mask.sum(dim=1, dtype=torch.int32)
    cu_seqlens_k = F.pad(lens.cumsum(0, dtype=torch.int32), (1, 0))
    context_unpad = context.reshape(b * l, d).index_select(0, valid_idx)
    return context_unpad, cu_seqlens_k, int(l)


def _get_cu_seqlens_q(batch_size: int, seqlen_q: int, device: torch.device) -> Tensor:
    key = (batch_size, seqlen_q, str(device))
    t = _CU_SEQLENS_Q_CACHE.get(key)
    if t is None:
        t = torch.arange(0, (batch_size + 1) * seqlen_q, seqlen_q, device=device, dtype=torch.int32)
        if len(_CU_SEQLENS_Q_CACHE) < 128:
            _CU_SEQLENS_Q_CACHE[key] = t
    return t


def fast_rms_norm(x: Tensor, norm_mod) -> Tensor:
    """Single-kernel FP32-accumulated RMSNorm matching Wan/Action RMSNorm semantics."""
    dtype = x.dtype
    eps = getattr(norm_mod, "eps", 1e-6)
    normed = F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(dtype)
    return normed * norm_mod.weight


def varlen_cross_attention(
    q: Tensor,
    k_unpad: Tensor,
    v_unpad: Tensor,
    *,
    num_heads: int,
    cu_seqlens_k: Tensor,
    max_seqlen_k: int,
) -> Tensor:
    """Run FlashAttention-2 varlen cross-attention directly on ``(B, Sq, H*D)`` and unpadded K/V."""
    b, sq, dim = q.shape
    d = dim // num_heads
    cu_seqlens_q = _get_cu_seqlens_q(b, sq, q.device)
    det = torch.are_deterministic_algorithms_enabled()
    out = flash_attn.flash_attn_varlen_func(
        q.reshape(b * sq, num_heads, d),
        k_unpad.view(-1, num_heads, d),
        v_unpad.view(-1, num_heads, d),
        cu_seqlens_q,
        cu_seqlens_k,
        sq,
        max_seqlen_k,
        deterministic=det,
    )
    return out.reshape(b, sq, dim)


if FLASH_ATTN_2_AVAILABLE:
    from flash_attn.flash_attn_interface import (
        _wrapped_flash_attn_backward,
        _wrapped_flash_attn_forward,
    )
else:
    _wrapped_flash_attn_forward = None
    _wrapped_flash_attn_backward = None


class _SplitStreamFA2(torch.autograd.Function):
    """Split-plan FlashAttention-2 directly over per-modality Q streams and concatenated K/V.

    Writes disjoint ``dq`` slices and the full-K ``dk/dv`` slice directly into pre-allocated
    output buffers inside ``_wrapped_flash_attn_backward``, eliminating PyTorchs
    ``SliceBackward0`` zero-fills, copies, and redundant gradient additions (exact same FA2 math).
    """

    @staticmethod
    def forward(ctx, attn_mask, num_heads: int, deterministic: bool, is_grad_enabled: bool, k_cat: Tensor, v_cat: Tensor, *q_streams: Tensor):
        b, s_total, dim = k_cat.shape
        d = dim // num_heads
        softmax_scale = d ** (-0.5)
        kv = k_cat.view(b, s_total, num_heads, d)
        vv = v_cat.view(b, s_total, num_heads, d)

        offsets = []
        cur = 0
        q_views = []
        for qs in q_streams:
            ln = qs.shape[1]
            offsets.append((cur, cur + ln))
            q_views.append(qs.view(b, ln, num_heads, d))
            cur += ln

        # Classify every slice in attn_mask as single-stream or multi-stream
        slice_meta = []
        stream_slice_counts = [0] * len(q_streams)
        for q0, q1, k0, k1 in attn_mask:
            owner = -1
            for m, (s0, s1) in enumerate(offsets):
                if s0 <= q0 and q1 <= s1:
                    owner = m
                    break
            if owner >= 0:
                stream_slice_counts[owner] += 1
                slice_meta.append((q0, q1, k0, k1, owner, None))
            else:
                sub = []
                for m, (s0, s1) in enumerate(offsets):
                    lo = max(q0, s0)
                    hi = min(q1, s1)
                    if lo < hi:
                        stream_slice_counts[m] += 1
                        sub.append((m, lo - s0, hi - s0))
                slice_meta.append((q0, q1, k0, k1, -1, tuple(sub)))

        out_views: list[Optional[Tensor]] = [
            torch.empty_like(q_views[m]) if stream_slice_counts[m] > 1 else None
            for m in range(len(q_streams))
        ]
        lses: list[Tensor] = []
        rngs: list[Tensor] = []

        for q0, q1, k0, k1, owner, sub in slice_meta:
            k_sl = kv[:, k0:k1]
            v_sl = vv[:, k0:k1]
            if owner >= 0:
                s0 = offsets[owner][0]
                q_sl = q_views[owner][:, q0 - s0 : q1 - s0]
                o_sl, lse, _, rng = _wrapped_flash_attn_forward(
                    q_sl, k_sl, v_sl, 0.0, softmax_scale,
                    causal=False, window_size_left=-1, window_size_right=-1,
                    softcap=0.0, alibi_slopes=None, return_softmax=False,
                )
                if out_views[owner] is None:
                    out_views[owner] = o_sl
                else:
                    out_views[owner][:, q0 - s0 : q1 - s0].copy_(o_sl)
            else:
                q_sub = torch.cat([q_views[m][:, a:c] for m, a, c in sub], dim=1)
                o_sub, lse, _, rng = _wrapped_flash_attn_forward(
                    q_sub, k_sl, v_sl, 0.0, softmax_scale,
                    causal=False, window_size_left=-1, window_size_right=-1,
                    softcap=0.0, alibi_slopes=None, return_softmax=False,
                )
                pos = 0
                for m, a, c in sub:
                    ln = c - a
                    if out_views[m] is None:
                        out_views[m] = o_sub[:, pos : pos + ln].contiguous()
                    else:
                        out_views[m][:, a:c].copy_(o_sub[:, pos : pos + ln])
                    pos += ln
            lses.append(lse)
            rngs.append(rng)

        out_tensors = tuple(
            ov.reshape(b, qs.shape[1], dim) if ov.is_contiguous() else ov.contiguous().reshape(b, qs.shape[1], dim)
            for ov, qs in zip(out_views, q_streams)
        )
        if is_grad_enabled and (k_cat.requires_grad or v_cat.requires_grad or any(q.requires_grad for q in q_streams)):
            ctx.num_heads = num_heads
            ctx.softmax_scale = softmax_scale
            ctx.deterministic = deterministic
            ctx.offsets = tuple(offsets)
            ctx.slice_meta = tuple(slice_meta)
            ctx.n_q = len(q_streams)
            ctx.n_slices = len(slice_meta)
            ctx.save_for_backward(k_cat, v_cat, *q_streams, *(ot.detach() for ot in out_tensors), *lses, *rngs)
        return out_tensors

    @staticmethod
    def backward(ctx, *douts: Tensor):
        saved = ctx.saved_tensors
        n_q = ctx.n_q
        n_s = ctx.n_slices
        k_cat = saved[0]
        v_cat = saved[1]
        q_streams = saved[2 : 2 + n_q]
        out_tensors = saved[2 + n_q : 2 + 2 * n_q]
        lses = saved[2 + 2 * n_q : 2 + 2 * n_q + n_s]
        rngs = saved[2 + 2 * n_q + n_s :]

        b, s_total, dim = k_cat.shape
        h = ctx.num_heads
        d = dim // h
        kv = k_cat.view(b, s_total, h, d)
        vv = v_cat.view(b, s_total, h, d)
        q_views = [qs.view(b, qs.shape[1], h, d) for qs in q_streams]
        o_views = [ot.view(b, ot.shape[1], h, d) for ot in out_tensors]
        do_views = [do.contiguous().view(b, do.shape[1], h, d) for do in douts]

        dq_views = [torch.empty_like(qv) for qv in q_views]
        dk_cat = torch.empty_like(kv)
        dv_cat = torch.empty_like(vv)

        # Find a full-K slice (k0 == 0 and k1 == s_total) to write directly into dk_cat/dv_cat with zero zero-fill
        full_idx = -1
        max_sub_k = 0
        for i, (q0, q1, k0, k1, owner, sub) in enumerate(ctx.slice_meta):
            if full_idx < 0 and k0 == 0 and k1 == s_total:
                full_idx = i
            else:
                max_sub_k = max(max_sub_k, k1 - k0)

        if full_idx >= 0:
            order = [full_idx] + [i for i in range(n_s) if i != full_idx]
        else:
            dk_cat.zero_()
            dv_cat.zero_()
            order = list(range(n_s))

        dk_buf = torch.empty((b, max_sub_k, h, d), dtype=kv.dtype, device=kv.device) if max_sub_k > 0 else None
        dv_buf = torch.empty((b, max_sub_k, h, d), dtype=vv.dtype, device=vv.device) if max_sub_k > 0 else None

        for i in order:
            q0, q1, k0, k1, owner, sub = ctx.slice_meta[i]
            k_sl = kv[:, k0:k1]
            v_sl = vv[:, k0:k1]
            direct_kv = (i == full_idx)
            if direct_kv:
                dk_sl = dk_cat
                dv_sl = dv_cat
            else:
                k_len = k1 - k0
                dk_sl = dk_buf[:, :k_len]
                dv_sl = dv_buf[:, :k_len]

            if owner >= 0:
                s0 = ctx.offsets[owner][0]
                a, c = q0 - s0, q1 - s0
                _wrapped_flash_attn_backward(
                    do_views[owner][:, a:c],
                    q_views[owner][:, a:c],
                    k_sl,
                    v_sl,
                    o_views[owner][:, a:c],
                    lses[i],
                    dq_views[owner][:, a:c],
                    dk_sl,
                    dv_sl,
                    0.0,
                    ctx.softmax_scale,
                    False,
                    -1,
                    -1,
                    0.0,
                    None,
                    ctx.deterministic,
                    rng_state=rngs[i],
                )
            else:
                q_sub = torch.cat([q_views[m][:, a:c] for m, a, c in sub], dim=1)
                o_sub = torch.cat([o_views[m][:, a:c] for m, a, c in sub], dim=1)
                do_sub = torch.cat([do_views[m][:, a:c] for m, a, c in sub], dim=1)
                dq_sub = torch.empty_like(q_sub)
                _wrapped_flash_attn_backward(
                    do_sub,
                    q_sub,
                    k_sl,
                    v_sl,
                    o_sub,
                    lses[i],
                    dq_sub,
                    dk_sl,
                    dv_sl,
                    0.0,
                    ctx.softmax_scale,
                    False,
                    -1,
                    -1,
                    0.0,
                    None,
                    ctx.deterministic,
                    rng_state=rngs[i],
                )
                pos = 0
                for m, a, c in sub:
                    ln = c - a
                    dq_views[m][:, a:c].copy_(dq_sub[:, pos : pos + ln])
                    pos += ln

            if not direct_kv:
                dk_cat[:, k0:k1].add_(dk_sl)
                dv_cat[:, k0:k1].add_(dv_sl)

        return (
            None,
            None,
            None,
            None,
            dk_cat.reshape(b, s_total, dim),
            dv_cat.reshape(b, s_total, dim),
            *[dq.reshape(b, qs.shape[1], dim) for dq, qs in zip(dq_views, q_streams)],
        )


def split_stream_fa2(
    k_cat: Tensor,
    v_cat: Tensor,
    attn_mask: tuple,
    num_heads: int,
    *q_streams: Tensor,
) -> tuple[Tensor, ...]:
    """Split-plan FlashAttention-2 with zero ``SliceBackward0`` zero-fills or copies."""
    det = torch.are_deterministic_algorithms_enabled()
    return _SplitStreamFA2.apply(attn_mask, num_heads, det, torch.is_grad_enabled(), k_cat, v_cat, *q_streams)
