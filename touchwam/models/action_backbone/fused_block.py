"""Train-time fused action DiT block (``training.action_block_fusion``).

The action half of a MoT layer is a chain of small memory-bound ops (LayerNorm, AdaLN
modulate, RMSNorm on q/k, RoPE, gates, residual adds, dtype casts) around the q/k/v/o/FFN
GEMMs, the same shape as a Wan block (``wan.fused_block``). Here each stretch runs as one
``torch.compile`` region, so inductor fuses those ops (forward and backward):

    pre_attn        self_attn_norm + modulate -> q/k/v (+ RMSNorm, RoPE)
    (joint attention, eager)
    post_self_attn  o-proj + gate + residual -> context_attn_norm -> cross-attn q (+ RMSNorm)
    (cross-attention k/v over the text and SDPA, eager: text length varies per batch)
    post_cross_attn cross o-proj + residual -> ffn_norm + modulate -> FFN + gate

Every model with an action stream takes this path, with or without tactile: TouchWAM's
tactile tokens have their own blocks and only read the action stream between layers.
Same math as the eager halves; fusion keeps fp32 intermediates, so results change at the
bf16 rounding level. All blocks share one graph per input shape.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from touchwam.infra.kernels.ffn_kernels import recompute_gelu_linear
from touchwam.models.action_backbone.components import get_attention_fn, modulation_chunks
from touchwam.models.architectures.utils.varlen_cross_attn import fa2_eligible, fast_rms_norm, flash_attn, varlen_cross_attention
from touchwam.models.compile_options import compile_outside_dispatch_modes, raise_recompile_limit


def rope_cos_sin(freqs: Tensor) -> tuple[Tensor, Tensor]:
    """Real cos/sin of ``(S, D / 2)`` complex frequencies, honoring ``training.rope_impl`` (fp32/fp64)."""
    from touchwam.third_party.wan.models import dit as wan_dit_models

    dtype = torch.float32 if wan_dit_models._ROPE_IMPL == "fp32" else torch.float64
    freqs = freqs.unsqueeze(1)
    return freqs.real.to(dtype).contiguous(), freqs.imag.to(dtype).contiguous()


def rope_real(x: Tensor, cos: Tensor, sin: Tensor, num_heads: int) -> Tensor:
    """``rope_apply_1d`` on ``(B, S, H * D)`` as a real rotation in float64, the reference's precision."""
    b, s, _ = x.shape
    xr = x.to(cos.dtype).reshape(b, s, num_heads, -1, 2)
    x1, x2 = xr[..., 0], xr[..., 1]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(2).to(x.dtype)


def pre_attn(block, x: Tensor, t_mod: Tensor, cos: Tensor, sin: Tensor):
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation_chunks(block.modulation, t_mod, 6)
    attn_input = block.self_attn_norm(x) * (1 + scale_msa) + shift_msa
    sa = block.self_attn
    q = rope_real(sa.norm_q(sa.q(attn_input)), cos, sin, sa.num_heads)
    k = rope_real(sa.norm_k(sa.k(attn_input)), cos, sin, sa.num_heads)
    return q, k, sa.v(attn_input), gate_msa, shift_mlp, scale_mlp, gate_mlp


def post_self_attn(block, x: Tensor, gate_msa: Tensor, attn_out: Tensor):
    x = block.gate(x, gate_msa, block.self_attn.o(attn_out))
    ca = block.cross_attn
    return x, ca.norm_q(ca.q(block.context_attn_norm(x)))


def cross_attn_core(
    block,
    q: Tensor,
    context: Tensor,
    context_mask: Optional[Tensor],
    ctx_unpad: Optional[Tensor] = None,
    cu_seqlens_k: Optional[Tensor] = None,
    max_seqlen_k: int = 0,
    kv: Optional[tuple[Tensor, Tensor]] = None,
) -> Tensor:
    """``BridgeCrossAttention.forward`` after its query projection and before ``o``."""
    ca = block.cross_attn
    if kv is not None:
        # Serving StepContext: (k, v) were projected once per request from the padded text context.
        k, v = kv
    elif ctx_unpad is not None and cu_seqlens_k is not None:
        kv_w = torch.cat((ca.k.weight, ca.v.weight), dim=0)
        kv_b = torch.cat((ca.k.bias, ca.v.bias), dim=0) if ca.k.bias is not None and ca.v.bias is not None else None
        k_raw, v = F.linear(ctx_unpad, kv_w, kv_b).chunk(2, dim=-1)
        k = fast_rms_norm(k_raw, ca.norm_k)
        return varlen_cross_attention(
            q, k, v, num_heads=ca.num_heads, cu_seqlens_k=cu_seqlens_k, max_seqlen_k=max_seqlen_k
        )
    else:
        k, v = fast_rms_norm(ca.k(context), ca.norm_k), ca.v(context)
    if context_mask is None and fa2_eligible(q, ca.num_heads):
        b, sq, dim = q.shape
        sk = k.shape[1]
        d = dim // ca.num_heads
        det = torch.are_deterministic_algorithms_enabled()
        return flash_attn.flash_attn_func(
            q.view(b, sq, ca.num_heads, d),
            k.view(b, sk, ca.num_heads, d),
            v.view(b, sk, ca.num_heads, d),
            deterministic=det,
        ).reshape(b, sq, dim)
    q = rearrange(q, "b s (n d) -> b n s d", n=ca.num_heads)
    k = rearrange(k, "b s (n d) -> b n s d", n=ca.num_heads)
    v = rearrange(v, "b s (n d) -> b n s d", n=ca.num_heads)
    if context_mask is None:
        out = get_attention_fn()(q, k, v)
    else:
        if context_mask.dim() == 3:
            context_mask = context_mask.unsqueeze(1)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=context_mask)
    return rearrange(out, "b n s d -> b s (n d)", n=ca.num_heads)


def post_cross_attn(block, x: Tensor, cross_out: Tensor, shift_mlp: Tensor, scale_mlp: Tensor, gate_mlp: Tensor):
    x = x + block.cross_attn.o(cross_out)
    mlp_in = block.ffn_norm(x) * (1 + scale_mlp) + shift_mlp
    ffn = block.ffn
    if (
        isinstance(ffn, torch.nn.Sequential)
        and len(ffn) == 3
        # Exactly nn.Linear: the kernel reads .weight directly, which would bypass a quantized
        # serving replacement (Fp8Linear) or hit its CPU-offloaded BF16 weight.
        and type(ffn[2]) is torch.nn.Linear
        and isinstance(ffn[1], torch.nn.GELU)
        and getattr(ffn[1], "approximate", "none") == "tanh"
    ):
        ffn_out = recompute_gelu_linear(ffn[0](mlp_in), ffn[2])
    else:
        ffn_out = ffn(mlp_in)
    return block.gate(x, gate_mlp, ffn_out)


_FNS = {"pre_attn": pre_attn, "post_self_attn": post_self_attn, "post_cross_attn": post_cross_attn}
_compiled: dict = {}


def compiled(name: str):
    fn = _compiled.get(name)
    if fn is None:
        # One specialization per action token layout.
        raise_recompile_limit(64)
        fn = compile_outside_dispatch_modes(_FNS[name], dynamic=False)
        _compiled[name] = fn
    return fn


__all__ = ["compiled", "cross_attn_core", "rope_cos_sin", "rope_real"]
