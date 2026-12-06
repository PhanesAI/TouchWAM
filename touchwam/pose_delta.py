"""Compatibility re-export of :mod:`touchwam.geometry.se3_chunk` (chunk-relative SE(3) pose blocks).

Kept during the serving refactor so existing readers and eval clients keep importing
``touchwam.pose_delta``; new code imports :mod:`touchwam.geometry` directly.  ``relative`` /
``compose`` take the pose block offsets as their third argument, as before, and are now NaN-aware.
"""
from touchwam.geometry.se3_chunk import ID6, compose, relative, rot6d, rot_matrices

__all__ = ["ID6", "compose", "relative", "rot6d", "rot_matrices"]
