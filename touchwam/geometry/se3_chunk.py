"""Chunk-relative SE(3) pose blocks (numpy only; shared by training readers, the server and eval clients).

A pose block is 9 consecutive raw dims ``[x, y, z, R00, R10, R20, R01, R11, R21]``: a position and the
first two COLUMNS of the rotation matrix (column 0 then column 1), as the phase-2 ``eef_base_flu`` exports
and the Bench2Dex releases store them.  A raw vector may hold any number of blocks at arbitrary offsets
(``pose_blocks``): ``(0,)`` single arm, ``(0, 34)`` the unified two-hand slots, ``(0, 29)`` the Bench2Dex
58-D layout.  Every other dim (grippers, finger joints) passes through unchanged.

``rotation="base_left_mul"`` (the only convention in use) expresses a target relative to the anchor (the
proprio at the start of the chunk) in the base frame::

    relative:  dp = p - p0,   dR = R R0^T      (rot6d of dR)
    compose :  p  = p0 + dp,  R  = GS(dR) R0   (GS = Gram-Schmidt of the two columns)

NaN-aware: a block is relative/composed only on rows where the target block and the anchor block are
both finite; every other row of that block becomes NaN.  Blocks never contaminate each other, and dims
outside the blocks are copied as they are (including their NaNs).
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

ROTATIONS = ("base_left_mul",)
POSE_WIDTH = 9
ID6 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])  # rot6d of the identity


def rot_matrices(c6) -> np.ndarray:
    """``[..., 6]`` first two columns -> ``[..., 3, 3]`` (Gram-Schmidt)."""
    c6 = np.asarray(c6, np.float64)
    a, b = c6[..., 0:3], c6[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], axis=-1)


def rot6d(r) -> np.ndarray:
    """``[..., 3, 3]`` -> ``[..., 6]`` (column 0 then column 1)."""
    r = np.asarray(r)
    return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)


def _blocks(pose_blocks: Iterable[int], width: int, what: str) -> tuple:
    blocks = tuple(int(b) for b in pose_blocks)
    for b in blocks:
        if b < 0 or b + POSE_WIDTH > width:
            raise ValueError(f"{what} pose block at {b} does not fit a {width}-D vector")
    ordered = sorted(blocks)
    if any(n < p + POSE_WIDTH for p, n in zip(ordered, ordered[1:])):
        raise ValueError(f"{what} pose blocks {blocks} overlap")
    return blocks


def _check_rotation(rotation: str) -> None:
    if rotation not in ROTATIONS:
        raise ValueError(f"rotation must be one of {ROTATIONS}, got {rotation!r}")


def _prepare(rows, anchor, pose_blocks, anchor_blocks, rotation):
    _check_rotation(rotation)
    arr = np.asarray(rows, np.float64)
    single = arr.ndim == 1
    out = (arr[None] if single else arr).copy()
    if out.ndim != 2:
        raise ValueError(f"expected rows [n, D] or one row [D], got shape {arr.shape}")
    a = np.asarray(anchor, np.float64).reshape(-1)
    blocks = _blocks(pose_blocks, out.shape[1], "target")
    ablocks = blocks if anchor_blocks is None else _blocks(anchor_blocks, a.shape[0], "anchor")
    if len(ablocks) != len(blocks):
        raise ValueError(f"{len(blocks)} pose blocks but {len(ablocks)} anchor blocks")
    if anchor_blocks is None:
        _blocks(blocks, a.shape[0], "anchor")
    return out, a, blocks, ablocks, single


def relative(target, anchor, pose_blocks: Sequence[int] = (0,), *, anchor_blocks: Optional[Sequence[int]] = None,
             rotation: str = "base_left_mul") -> np.ndarray:
    """Absolute rows ``[n, D]`` (or one row ``[D]``) and the absolute anchor -> rows with relative pose blocks.

    ``anchor_blocks`` are the offsets of the same blocks inside the anchor vector when it has another layout
    (e.g. a state vector wider than the action); by default they equal ``pose_blocks``.
    """
    out, a, blocks, ablocks, single = _prepare(target, anchor, pose_blocks, anchor_blocks, rotation)
    with np.errstate(invalid="ignore", divide="ignore"):
        for b, ab in zip(blocks, ablocks):
            a9 = a[ab:ab + POSE_WIDTH]
            t = out[:, b:b + POSE_WIDTH]
            ok = np.isfinite(t).all(1) & bool(np.isfinite(a9).all())
            if not ok.any():
                out[:, b:b + POSE_WIDTH] = np.nan
                continue
            r0 = rot_matrices(a9[3:9])
            rt = rot_matrices(np.where(ok[:, None], t[:, 3:9], ID6))
            rel = np.concatenate([t[:, :3] - a9[:3], rot6d(rt @ r0.T)], axis=1)
            out[:, b:b + POSE_WIDTH] = np.where(ok[:, None], rel, np.nan)
    return out[0] if single else out


def compose(rel, anchor, pose_blocks: Sequence[int] = (0,), *, anchor_blocks: Optional[Sequence[int]] = None,
            rotation: str = "base_left_mul") -> np.ndarray:
    """Inverse of :func:`relative`: ``p = p0 + dp``, ``R = GS(dR) R0`` on each pose block."""
    out, a, blocks, ablocks, single = _prepare(rel, anchor, pose_blocks, anchor_blocks, rotation)
    with np.errstate(invalid="ignore", divide="ignore"):
        for b, ab in zip(blocks, ablocks):
            a9 = a[ab:ab + POSE_WIDTH]
            t = out[:, b:b + POSE_WIDTH]
            ok = np.isfinite(t).all(1) & bool(np.isfinite(a9).all())
            if not ok.any():
                out[:, b:b + POSE_WIDTH] = np.nan
                continue
            r = rot_matrices(np.where(ok[:, None], t[:, 3:9], ID6)) @ rot_matrices(a9[3:9])
            out[:, b:b + POSE_WIDTH] = np.where(ok[:, None], np.concatenate([t[:, :3] + a9[:3], rot6d(r)], axis=1),
                                                np.nan)
    return out[0] if single else out
