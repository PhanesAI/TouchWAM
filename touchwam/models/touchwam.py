"""Flagship TouchWAM three-stream (video + action + regional tactile) model entrypoint.

Exposes :class:`TouchWAMModel` with the canonical checkpoint attribute tree
(``video_backbone``, ``action_backbone``, ``proprio_encoder``, ``touch_v2``).
"""

from __future__ import annotations

from touchwam.models.architectures.registry import register_architecture
from touchwam.models.architectures.touchwam.regional import RegionalTouchWAMArchitecture


@register_architecture(
    "touchwam",
    framework="touchwam",
    variant="regional",
    note="Flagship TouchWAM three-stream (video + action + regional tactile) world-action model.",
)
class TouchWAMModel(RegionalTouchWAMArchitecture):
    """Canonical TouchWAM flagship model (exact state_dict parity with touchwam_regions)."""


__all__ = ["TouchWAMModel"]
