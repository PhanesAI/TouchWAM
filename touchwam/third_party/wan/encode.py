"""Wan VAE / text-encoder IO with native-VAE ↔ external-encoder routing.

Free functions — ``vae`` / ``encoder`` / ``tokenizer`` / ``text_encoder`` passed
explicitly so the backbone class holds no IO logic. ``encoder is not None``
selects the external-encoder path; otherwise the native Wan VAE is used.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

from touchwam.models.h2d import h2d_pinned, staged_pinned_tensor
from touchwam.third_party.wan.preprocess import preprocess_video as _preprocess_video_native
from touchwam.third_party.wan.preprocess import preprocess_video_batch as _preprocess_video_batch_native
from touchwam.third_party.wan.preprocess import vae_output_to_video


TEXT_PADDING_MODES = ("max_length", "longest")


def encode_text(
    prompts: list, *, tokenizer, text_encoder, device, padding: str = "max_length", dedup: bool = False
) -> Tuple[Tensor, Tensor]:
    """UMT5-encode ``prompts`` -> ``(context [B, L, D], seq_lens [B])``, zero past each length.

    ``padding="max_length"`` pads every prompt to 512 tokens (the reference path);
    ``"longest"`` pads to the longest prompt in the batch, so ``L`` shrinks. Padded
    keys are masked in UMT5 and in every downstream cross-attention (``seq_lens`` ->
    context mask), so both give the same result up to bf16 kernel rounding.
    ``dedup`` encodes each distinct prompt once and gathers the rows back.
    """
    if padding not in TEXT_PADDING_MODES:
        raise ValueError(f"text padding must be one of {TEXT_PADDING_MODES}, got {padding!r}")
    if dedup:
        rows = {p: i for i, p in enumerate(dict.fromkeys(prompts))}
        if len(rows) < len(prompts):
            context, seq_lens = encode_text(
                list(rows), tokenizer=tokenizer, text_encoder=text_encoder, device=device, padding=padding
            )
            index = h2d_pinned(torch.tensor([rows[p] for p in prompts], dtype=torch.long), device)
            return context.index_select(0, index), seq_lens.index_select(0, index)
    ids, mask = tokenizer(
        prompts,
        return_mask=True,
        add_special_tokens=True,
        max_length=512,
        padding=padding,
        truncation=True,
    )
    # Lengths and the zero-fill mask come from the CPU-side tokenizer mask: slicing
    # ``context[i, v:]`` with a device scalar ``v`` would block the host until the
    # encoder finishes, serializing the CPU video preprocessing behind it.
    seq_lens = mask.gt(0).sum(dim=1).long()
    pad = torch.arange(mask.shape[1]).unsqueeze(0) >= seq_lens.unsqueeze(1)
    # Deployment can keep the frozen encoder on CPU while denoising on CUDA.
    # Encode where its weights live, then cache the small result on the consumer.
    encoder_device = device
    if isinstance(text_encoder, torch.nn.Module):
        parameter = next(text_encoder.parameters(), None)
        if parameter is not None:
            encoder_device = parameter.device
    ids = h2d_pinned(ids, encoder_device)
    mask = h2d_pinned(mask, encoder_device)
    pad = h2d_pinned(pad, encoder_device)
    context = text_encoder(ids, mask)
    context.masked_fill_(pad.unsqueeze(-1), 0)
    out_context = context if context.device == torch.device(device) else h2d_pinned(context, device)
    return out_context, h2d_pinned(seq_lens, device)


def load_cached_text(
    embeds: list, seq_lens: list, *, device, padding: str = "max_length", max_length: int = 512
) -> Tuple[Tensor, Tensor]:
    """Rebuild the training text encoder output from offline cached rows.

    Cache rows contain only valid UMT5 positions; the online path zero-fills
    positions after each sequence length.  Reconstructing the padding here
    keeps the downstream attention shape and masks identical to online text
    encoding while avoiding a frozen text-encoder invocation.
    """
    if padding not in TEXT_PADDING_MODES:
        raise ValueError(f"text padding must be one of {TEXT_PADDING_MODES}, got {padding!r}")
    if not embeds or len(embeds) != len(seq_lens):
        raise ValueError("cached text rows and sequence lengths must be non-empty and aligned")
    lengths = [int(n) for n in seq_lens]
    if any(n < 0 or n > int(embeds[i].shape[0]) for i, n in enumerate(lengths)):
        raise ValueError("cached text sequence length exceeds its row")
    if padding == "longest":
        max_length = max(lengths, default=0)
    if max_length <= 0:
        raise ValueError("cached text max_length must be positive")
    dim = int(embeds[0].shape[-1])
    if any(getattr(row, "ndim", 0) != 2 or int(row.shape[-1]) != dim for row in embeds):
        raise ValueError("cached text rows must have a common [tokens, dim] shape")
    dev = torch.device(device)
    batch_size = len(embeds)
    dtype = embeds[0].dtype
    if dev.type == "cuda":
        if all(row.device == dev for row in embeds):
            # Accelerate's DataLoaderShard already placed text_embed rows on CUDA:
            # assemble directly on GPU (zero D2H!) and upload only lengths via pinned pool.
            context = torch.zeros(batch_size, max_length, dim, dtype=dtype, device=dev)
            for i, (row, n) in enumerate(zip(embeds, lengths)):
                if n:
                    context[i, :n].copy_(row[:n], non_blocking=True)
        else:
            # Rows are on CPU: assemble in a reusable pinned host buffer and upload in one
            # non-blocking DMA transfer so the host never stalls behind queued VAE work.
            with staged_pinned_tensor((batch_size, max_length, dim), dtype, dev) as host_ctx:
                for i, (row, n) in enumerate(zip(embeds, lengths)):
                    if n:
                        host_ctx[i, :n].copy_(row[:n])
                    if n < max_length:
                        host_ctx[i, n:].zero_()
                context = host_ctx.to(device=dev, non_blocking=True)
        with staged_pinned_tensor((batch_size,), torch.long, dev) as host_lens:
            host_lens.copy_(torch.tensor(lengths, dtype=torch.long))
            seq_lens_t = host_lens.to(device=dev, non_blocking=True)
        return context, seq_lens_t
    context = torch.zeros(batch_size, max_length, dim, dtype=dtype, device=dev)
    for i, (row, n) in enumerate(zip(embeds, lengths)):
        if n:
            context[i, :n].copy_(row[:n].to(device=dev))
    return context, torch.tensor(lengths, dtype=torch.long, device=dev)


def encode_text_for_inference(
    prompt, *, vace_cache, prompt_embed_cache, tokenizer, text_encoder, device
) -> Tuple[Tensor, Tensor]:
    """Deploy ``(context, seq_lens)``, reusing a prompt-keyed cached embed."""
    if vace_cache and vace_cache.get("populated") and vace_cache.get("prompt_key") == prompt:
        return vace_cache["context"], vace_cache["seq_lens"]
    if prompt_embed_cache is not None and prompt in prompt_embed_cache:
        return prompt_embed_cache[prompt]
    if text_encoder is None:
        raise ValueError(
            f"Prompt {prompt!r} is not in the prompt embedding file and the text encoder was not "
            "loaded; add it with scripts/precompute/build_prompt_embeds.py"
        )
    context, seq_lens = encode_text([prompt], tokenizer=tokenizer, text_encoder=text_encoder, device=device)
    if prompt_embed_cache is not None:
        prompt_embed_cache[prompt] = (context, seq_lens)
    return context, seq_lens


def preprocess_video(frames, *, encoder=None, dtype, device) -> Tensor:
    if encoder is not None:
        return encoder.preprocess_video(frames)
    return _preprocess_video_native(frames, dtype=dtype, device=device)


def preprocess_video_batch(clips, *, encoder=None, dtype, device, uint8_clips=None) -> Tensor:
    """Batch of clips -> stacked ``[B, C, T, H, W]`` pixels (one uint8 upload on the native path;
    ``uint8_clips`` = the clips pre-stacked in the DataLoader workers)."""
    if encoder is not None:
        return torch.cat([encoder.preprocess_video(c) for c in clips], dim=0)
    return _preprocess_video_batch_native(clips, dtype=dtype, device=device, uint8_clips=uint8_clips)


def encode_video(video_tensor: Tensor, *, vae, encoder=None) -> Tensor:
    if encoder is not None:
        return encoder.batch_encode(video_tensor)
    return vae.batch_encode(video_tensor, device=video_tensor.device)


def encode_video_for_vace(
    pixels: Tensor,
    *,
    vae,
    encoder=None,
    device,
    tiled: bool,
    tile_size: tuple,
    tile_stride: tuple,
) -> Tensor:
    """Tiled-aware VAE encode for the VACE pixel→latent helper, returning
    ``(B, z_dim, T_lat, H_lat, W_lat)``. ``tiled=False`` (training) batches in
    one call; ``tiled=True`` (deploy) loops per-sample with bounded peak memory,
    mirroring the vendored unit so large-frame deploy does not OOM.
    """
    if not tiled:
        return encode_video(pixels, vae=vae, encoder=encoder).to(dtype=pixels.dtype, device=pixels.device)
    if encoder is not None:
        # No generic tiled-encode contract; fall back to batch_encode.
        # Unreachable today (VACE + external_encoder is fail-fast).
        return encoder.batch_encode(pixels).to(dtype=pixels.dtype, device=pixels.device)
    # Native Wan VAE: per-sample tiled encode (deploy is B=1).
    outs = []
    for i in range(pixels.shape[0]):
        lat = vae.encode(
            [pixels[i]],
            device=device,
            tiled=True,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        outs.append(lat)
    return torch.cat(outs, dim=0).to(dtype=pixels.dtype, device=pixels.device)


def decode_latents(latents: Tensor, *, vae, encoder=None, device, tiled: bool = True) -> Tensor:
    if encoder is not None:
        return encoder.decode(latents.to(device), tiled=tiled)
    return vae.decode(latents.to(device), device=device, tiled=tiled)


def latents_to_frames(video_tensor: Tensor, *, encoder=None) -> list:
    if encoder is not None:
        return encoder.to_frames(video_tensor)
    return vae_output_to_video(video_tensor)
