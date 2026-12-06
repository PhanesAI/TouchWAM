# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio, Apache-2.0), which
# implements Wan2.2 (https://github.com/Wan-Video/Wan2.2, Copyright 2024-2025 The Alibaba Wan Team
# Authors, Apache-2.0). Modified by the TouchWAM contributors; see license/NOTICE.
"""Model helpers retained for the extracted Wan backbone."""

from touchwam.third_party.wan.shared.models.model_loader import ModelPool

__all__ = [
    "ModelPool",
]
