"""Per-request conditioning computed once, outside the denoising graph.

Every denoising step of a request re-projects the same text + proprio context: the Wan
``text_embedding``, the action expert's ``text_embedding`` and, in every block, the
cross-attention keys/values. None of it depends on the noisy state. ``StepContextBuilder``
computes all of it once per request and writes it into persistent buffers that the
builder owns; the denoising forward reads them through ``step_context=`` (the backbones'
``kv=`` paths) instead of recomputing them.

Why persistent buffers: a captured CUDA graph (``touchwam.cuda_graph.GraphedStep``) reads
these exact addresses on every replay, so each request's own prompt and proprio K/V are in
place before the replay (in-place ``copy_``, same stream) and a request can never see the
previous request's conditioning. The text is padded to a fixed length (``max_text_len``)
so prompts of different lengths keep one graph; a buffer is reallocated only when the
shape/dtype/device changes, which also changes the graph signature (recapture).

The proprio token is appended with the architecture's own ``_append_proprio_context_token``
so the token, its mask and the dtype handling are those of training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

DEFAULT_MAX_TEXT_LEN = 512


@dataclass(eq=False)
class StepContext:
    """Request-constant inputs of every denoising step (views of the builder's buffers)."""

    video_context: Tensor  # [B, L, video_dim]: Wan text_embedding of the padded text (+ proprio) context
    context_mask: Tensor  # [B, L] bool, True = attendable
    video_kv: tuple  # per Wan block: (k, v) of its text cross-attention
    action_context: Optional[Tensor] = None  # [B, L, action_dim]: the action expert's text_embedding
    action_kv: Optional[tuple] = None  # per ActionDiT block: (k, v) of its context cross-attention

    def tensors(self) -> list[Tensor]:
        out = [self.video_context, self.context_mask]
        out += [t for pair in self.video_kv for t in pair]
        if self.action_context is not None:
            out.append(self.action_context)
        if self.action_kv is not None:
            out += [t for pair in self.action_kv for t in pair]
        return out

    def graph_signature(self) -> tuple:
        """Structure + buffer addresses. A captured graph reads these addresses directly, so a
        reallocated buffer must change the signature (``GraphedStep`` then recaptures)."""
        return tuple((tuple(t.shape), str(t.dtype), str(t.device), t.data_ptr()) for t in self.tensors())


def _padded(context: Tensor, mask: Tensor, length: Optional[int]) -> tuple[Tensor, Tensor]:
    if length is None:
        return context, mask
    current = context.shape[1]
    if current > length:
        raise ValueError(f"Text context has {current} tokens, more than max_text_len={length}")
    if current == length:
        return context, mask
    pad = length - current
    context = torch.cat((context, context.new_zeros(context.shape[0], pad, context.shape[2])), dim=1)
    mask = torch.cat((mask, mask.new_zeros(mask.shape[0], pad)), dim=1)
    return context, mask


class StepContextBuilder:
    """Builds :class:`StepContext` for a Wan + ActionDiT joint architecture into owned buffers."""

    def __init__(self, model: nn.Module, *, max_text_len: Optional[int] = DEFAULT_MAX_TEXT_LEN):
        from touchwam.models.action_backbone.separate_action_dit import _MOT_VARIANTS, BridgeCrossAttention
        from touchwam.third_party.wan.models.dit import CrossAttention

        if max_text_len is not None and (isinstance(max_text_len, bool) or int(max_text_len) < 1):
            raise ValueError("max_text_len must be a positive integer or None")
        vb, ab = getattr(model, "video_backbone", None), getattr(model, "action_backbone", None)
        dit = getattr(vb, "dit", None)
        if dit is None or not hasattr(dit, "blocks") or not hasattr(dit, "text_embedding"):
            raise ValueError("StepContext requires a Wan video backbone (video_backbone.dit)")
        if getattr(dit, "has_image_input", False):
            raise ValueError("StepContext does not cover Wan CLIP image cross-attention")
        if not all(type(b.cross_attn) is CrossAttention for b in dit.blocks):
            raise ValueError("Unexpected Wan cross-attention implementation")
        if getattr(vb, "vace", None) is not None:
            raise ValueError("StepContext does not cover VACE hints")
        if ab is not None:
            if getattr(ab, "variant", None) not in _MOT_VARIANTS:
                raise ValueError("StepContext requires a joint self-attention ActionDiT")
            if not all(type(b.cross_attn) is BridgeCrossAttention for b in ab.blocks):
                raise ValueError("Unexpected ActionDiT cross-attention implementation")
        spec = getattr(model, "tactile_spec", None) or {}
        if spec.get("interaction") == "expert":
            raise ValueError("StepContext does not cover tactile.interaction=expert")
        self.model = model
        self.max_text_len = None if max_text_len is None else int(max_text_len)
        self._buffers: dict[str, Tensor] = {}
        self.reallocations = 0
        self.builds = 0

    def _store(self, name: str, value: Tensor) -> Tensor:
        buffer = self._buffers.get(name)
        if buffer is None or buffer.shape != value.shape or buffer.dtype != value.dtype or buffer.device != value.device:
            buffer = value.detach().clone(memory_format=torch.contiguous_format)
            self._buffers[name] = buffer
            self.reallocations += 1
        else:
            buffer.copy_(value)
        return buffer

    def release(self) -> None:
        self._buffers.clear()

    @property
    def buffer_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._buffers.values())

    @torch.no_grad()
    def build(
        self,
        context: Tensor,
        context_mask: Optional[Tensor] = None,
        *,
        proprio: Optional[Tensor] = None,
        seq_lens: Optional[Tensor] = None,
        with_proprio: bool = True,
    ) -> StepContext:
        model = self.model
        vb, ab = model.video_backbone, model.action_backbone
        dit = vb.dit
        if context.ndim != 3:
            raise ValueError(f"context must be [B, L, text_dim], got {tuple(context.shape)}")
        device = context.device
        if context_mask is None:
            if seq_lens is not None:
                positions = torch.arange(context.shape[1], device=device)[None]
                context_mask = positions < seq_lens.to(device)[:, None]
            else:
                context_mask = torch.ones(context.shape[:2], dtype=torch.bool, device=device)
        context_mask = context_mask.to(device=device, dtype=torch.bool)
        if context_mask.shape != context.shape[:2]:
            raise ValueError("context_mask must be [B, L] like context")
        context, context_mask = _padded(context, context_mask, self.max_text_len)
        if with_proprio:
            inputs = model._append_proprio_context_token({"context": context, "context_mask": context_mask}, proprio)
            context, context_mask = inputs["context"], inputs["context_mask"]
        elif proprio is not None:
            raise ValueError("with_proprio=False cannot consume proprio")

        video_context = dit.text_embedding(context)
        video_kv = []
        for block in dit.blocks:
            ca = block.cross_attn
            if getattr(vb, "_block_fusion", False):
                from touchwam.models.architectures.utils.varlen_cross_attn import fast_rms_norm

                video_kv.append((fast_rms_norm(ca.k(video_context), ca.norm_k), ca.v(video_context)))
            else:
                video_kv.append(ca.text_kv(video_context))

        action_context = action_kv = None
        if ab is not None:
            if context.shape[-1] != ab.text_dim:
                raise ValueError(f"context last dim must match the action text_dim={ab.text_dim}")
            action_context = ab.text_embedding(context.to(dtype=model.dtype))
            action_kv = []
            for block in ab.blocks:
                ca = block.cross_attn
                if getattr(ab, "_block_fusion", False):
                    from touchwam.models.architectures.utils.varlen_cross_attn import fast_rms_norm

                    action_kv.append((fast_rms_norm(ca.k(action_context), ca.norm_k), ca.v(action_context)))
                else:
                    action_kv.append(ca.context_kv(action_context))

        self.builds += 1
        store = self._store
        return StepContext(
            video_context=store("video_context", video_context),
            context_mask=store("context_mask", context_mask),
            video_kv=tuple((store(f"video_k{i}", k), store(f"video_v{i}", v)) for i, (k, v) in enumerate(video_kv)),
            action_context=None if action_context is None else store("action_context", action_context),
            action_kv=None if action_kv is None else tuple(
                (store(f"action_k{i}", k), store(f"action_v{i}", v)) for i, (k, v) in enumerate(action_kv)),
        )


__all__ = ["DEFAULT_MAX_TEXT_LEN", "StepContext", "StepContextBuilder"]
