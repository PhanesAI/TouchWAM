"""Wan backbone variant strategy (TI2V-5B + plain)."""

from __future__ import annotations

from touchwam.third_party.wan.variants.base import WanVariant
from touchwam.third_party.wan.variants.ti2v import TI2VVariant


def detect(dit, vace=None) -> WanVariant:
    """Resolve the Wan variant from loaded components."""
    if vace is not None:
        raise NotImplementedError("VACE Wan variants are not supported")
    if bool(getattr(dit, "fuse_vae_embedding_in_latents", False)):
        return TI2VVariant()
    if bool(getattr(dit, "has_image_input", False)):
        raise NotImplementedError("CLIP I2V Wan variants are not supported")
    return WanVariant()


__all__ = ["WanVariant", "TI2VVariant", "detect"]
