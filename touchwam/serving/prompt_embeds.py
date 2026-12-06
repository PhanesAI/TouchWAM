"""Precomputed prompt embeddings: evaluate without loading the text encoder.

An evaluation repeats a few prompts, so UMT5 only has to run once, ahead of
time. ``scripts/precompute/build_prompt_embeds.py`` writes its outputs next to
the checkpoint. With ``optimization.prompt_embed_file`` set, the server releases
UMT5 before anything reaches the GPU and serves those prompts from its prompt
cache; any other prompt is an error, because nothing could encode it.

The file records which encoder and tokenizer produced it, so a file from another
encoder is refused instead of silently changing the conditioning.

Encode on GPU. That matches online GPU encoding and the training text cache bit
for bit. UMT5 runs in bf16 and its CPU kernels round differently: on the UniVTac
prompt the context moved by about 2 % and the action error by about 3 %.
"""

from __future__ import annotations

import gc
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

FORMAT = "touchwam_prompt_embeds_v1"
DEFAULT_NAME = "prompt_embeds.safetensors"
BUILD_HINT = "build it with scripts/precompute/build_prompt_embeds.py"


def _tokenizer_digest(ckpt_dir) -> Optional[str]:
    from touchwam.data.utils.encode_cache import tree_digest

    tokenizer = Path(ckpt_dir) / "tokenizer"
    return tree_digest(tokenizer) if tokenizer.is_dir() else None


def resolve_prompt_embed_path(path, ckpt_dir) -> Path:
    """Relative paths are relative to the checkpoint directory."""
    return Path(ckpt_dir) / path


@dataclass(frozen=True)
class PromptEmbeds:
    rows: dict  # prompt -> valid UMT5 positions, [tokens, dim]
    encoder_fingerprint: str
    tokenizer_sha256: Optional[str]
    encoder_device: str

    def context(self, prompt: str, *, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """The ``(context, seq_lens)`` the online path would return for ``prompt``."""
        from touchwam.third_party.wan.encode import load_cached_text

        row = self.rows[prompt].to(dtype=dtype)
        return load_cached_text([row], [row.shape[0]], device=device)

    def prompt_cache(self, *, device, dtype) -> dict:
        return {prompt: self.context(prompt, device=device, dtype=dtype) for prompt in self.rows}


def encode_prompts(backbone, prompts: Iterable[str], *, device) -> dict:
    """Run the text encoder once per distinct prompt, keeping the valid positions."""
    from touchwam.third_party.wan.encode import encode_text

    rows = {}
    with torch.inference_mode():
        for prompt in dict.fromkeys(prompts):
            context, seq_lens = encode_text(
                [prompt], tokenizer=backbone._tokenizer, text_encoder=backbone.text_encoder, device=device
            )
            rows[prompt] = context[0, : int(seq_lens[0])].cpu().clone()
    return rows


def save_prompt_embeds(path, rows: dict, *, backbone, ckpt_dir, device) -> None:
    """Write ``rows`` atomically with the identity of the encoder that made them."""
    from safetensors.torch import save_file

    from touchwam.data.utils.encode_cache import text_encoder_fingerprint

    prompts = list(rows)
    metadata = {
        "format": FORMAT,
        "prompts": json.dumps(prompts, ensure_ascii=False),
        "encoder_fingerprint": text_encoder_fingerprint(backbone),
        "tokenizer_sha256": json.dumps(_tokenizer_digest(ckpt_dir)),
        "encoder_device": torch.device(device).type,
    }
    tensors = {f"row_{i}": rows[prompt].contiguous() for i, prompt in enumerate(prompts)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    save_file(tensors, partial, metadata=metadata)
    os.replace(partial, path)


def load_prompt_embeds(path) -> PromptEmbeds:
    from safetensors import safe_open

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt embedding file not found: {path}; {BUILD_HINT}")
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file; {BUILD_HINT}")
        prompts = json.loads(metadata["prompts"])
        rows = {prompt: handle.get_tensor(f"row_{i}") for i, prompt in enumerate(prompts)}
    embeds = PromptEmbeds(
        rows, metadata["encoder_fingerprint"], json.loads(metadata["tokenizer_sha256"]), metadata["encoder_device"]
    )
    if embeds.encoder_device != "cuda":
        logger.warning("%s was encoded on %s, which differs slightly from GPU encoding", path, embeds.encoder_device)
    return embeds


def release_text_encoder(backbone, embeds: PromptEmbeds, *, dtype, ckpt_dir) -> None:
    """Drop the text encoder once ``embeds`` is proven to come from it.

    ``dtype`` is the dtype the encoder ran in, which the fingerprint covers.
    """
    from touchwam.data.utils.encode_cache import text_encoder_fingerprint

    backbone.text_encoder.to(dtype=dtype)
    if text_encoder_fingerprint(backbone) != embeds.encoder_fingerprint:
        raise ValueError(f"Prompt embeddings were built with a different text encoder; {BUILD_HINT}")
    if _tokenizer_digest(ckpt_dir) != embeds.tokenizer_sha256:
        raise ValueError(f"Prompt embeddings were built with a different tokenizer; {BUILD_HINT}")
    backbone.text_encoder = None
    gc.collect()
    logger.info("Text encoder released; serving %d precomputed prompts", len(embeds.rows))
