"""Transform pipeline for dataset preprocessing.

Provides composable, invertible transforms for actions, rotations, and video
that cleanly separate data loading from preprocessing logic.
"""

from touchwam.data.transforms.base import (
    ComposedTransform,
    InvertibleModalityTransform,
    ModalityTransform,
)
from touchwam.data.transforms.builder import build_transforms
from touchwam.data.transforms.normalize import Normalizer
from touchwam.data.transforms.pipeline import FirstFrameConditioningTransform
from touchwam.data.transforms.rotation import RotationTransform, RotationType
from touchwam.data.transforms.video import (
    VideoColorJitter,
    VideoHorizontalFlip,
    VideoRandomCrop,
    VideoResize,
)

__all__ = [
    "ModalityTransform",
    "InvertibleModalityTransform",
    "ComposedTransform",
    "Normalizer",
    "RotationTransform",
    "RotationType",
    "VideoResize",
    "VideoRandomCrop",
    "VideoColorJitter",
    "VideoHorizontalFlip",
    "FirstFrameConditioningTransform",
    "build_transforms",
]
