"""Unified Mixture-of-Transformers (MoT) joint self-attention driver for TouchWAM."""

from __future__ import annotations

from touchwam.models.architectures.dual_system.mot_driver import (
    DualSystemMoTDriver as JointAttentionDriver,
    plan_split_attention,
    resolve_checkpoint_layers,
    run_video_blocks,
)

__all__ = [
    "JointAttentionDriver",
    "plan_split_attention",
    "resolve_checkpoint_layers",
    "run_video_blocks",
]
