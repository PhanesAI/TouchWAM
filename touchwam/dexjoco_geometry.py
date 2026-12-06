"""Pure-NumPy/SciPy geometry and Allegro 24-slot hand mapping for DexJoCo (no torch dependency).

Shared single source of truth imported by both the training reader
(``touchwam.data.dexjoco_phase2``) and the simulation evaluation client
(``benchmarks.dexjoco.eval_dexjoco`` running inside the ``dexjoco`` MuJoCo env).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

from touchwam import pose_delta

RAW = 50  # [L_pose(9), L_hand(16), R_pose(9), R_hand(16)]
HANDS = (0, 25)
LEFT_SLICE = slice(0, 25)
RIGHT_SLICE = slice(25, 50)
XYZ = [b + i for b in HANDS for i in range(3)]
ROT = [b + 3 + i for b in HANDS for i in range(6)]
POSE = sorted(XYZ + ROT)
JOINTS = [i for i in range(RAW) if i not in POSE]

# 50 active dims mapped into TouchWAM 80-D unified vector (dexhand_slot_spec_v1).
DEXJOCO_UNIFY_MAP = ["0-8", "10-12", "14-26", "34-42", "44-46", "48-60"]
ALLEGRO_SLOT_OFFSETS = (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)

# Allegro right raw order: [ff0..3, mf0..3, rf0..3, th0..3]
RIGHT_HAND_PERM = np.array([12, 13, 14, 15, 1, 0, 2, 3, 5, 4, 6, 7, 9, 8, 10, 11], dtype=np.int64)
RIGHT_HAND_SIGN = np.ones(16, dtype=np.float64)
RIGHT_HAND_INV_PERM = np.argsort(RIGHT_HAND_PERM)

# Allegro left raw order: [rf0..3, mf0..3, ff0..3, th0..3]; negate j0 (indices 5, 9, 13 in canonical hand)
LEFT_HAND_PERM = np.array([12, 13, 14, 15, 9, 8, 10, 11, 5, 4, 6, 7, 1, 0, 2, 3], dtype=np.int64)
LEFT_HAND_SIGN = np.array(
    [1, 1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1],
    dtype=np.float64,
)
LEFT_HAND_INV_PERM = np.argsort(LEFT_HAND_PERM)

ID6 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)


def _quat_wxyz_to_rot6d(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert scalar-first quaternions ``[..., 4]`` (w, x, y, z) to rot6d ``[..., 6]`` (cols 0, 1)."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    lead = q.shape[:-1]
    mat = R.from_quat(q.reshape(-1, 4), scalar_first=True).as_matrix()
    return pose_delta.rot6d(mat).reshape(*lead, 6)


def _rotvec_to_rot6d(rotvec: np.ndarray) -> np.ndarray:
    """Convert rotation vectors ``[..., 3]`` to rot6d ``[..., 6]`` (cols 0, 1)."""
    rv = np.asarray(rotvec, dtype=np.float64)
    lead = rv.shape[:-1]
    mat = R.from_rotvec(rv.reshape(-1, 3)).as_matrix()
    return pose_delta.rot6d(mat).reshape(*lead, 6)


def _rot6d_to_rotvec(r6: np.ndarray) -> np.ndarray:
    """Convert rot6d ``[..., 6]`` (cols 0, 1) to rotation vectors ``[..., 3]``."""
    arr = np.asarray(r6, dtype=np.float64)
    lead = arr.shape[:-1]
    mat = pose_delta.rot_matrices(arr.reshape(-1, 6))
    return R.from_matrix(mat).as_rotvec().reshape(*lead, 3)


def dexjoco_state_to_canonical50(state: np.ndarray, dual_arm: bool) -> np.ndarray:
    """Convert DexJoCo proprioception to canonical 50-D ``[L_pose9, L_hand16, R_pose9, R_hand16]``."""
    s = np.asarray(state, dtype=np.float64)
    squeeze = s.ndim == 1
    if squeeze:
        s = s[None, :]
    n = s.shape[0]
    out = np.zeros((n, RAW), dtype=np.float64)
    if dual_arm:
        if s.shape[-1] < 46:
            raise ValueError(f"Expected dual-arm state dim >= 46, got {s.shape[-1]}")
        out[:, 0:3] = s[:, 7:10]
        out[:, 3:9] = _quat_wxyz_to_rot6d(s[:, 10:14])
        out[:, 9:25] = s[:, 30:46][:, LEFT_HAND_PERM] * LEFT_HAND_SIGN
        out[:, 25:28] = s[:, 0:3]
        out[:, 28:34] = _quat_wxyz_to_rot6d(s[:, 3:7])
        out[:, 34:50] = s[:, 14:30][:, RIGHT_HAND_PERM] * RIGHT_HAND_SIGN
    else:
        if s.shape[-1] < 23:
            raise ValueError(f"Expected single-arm state dim >= 23, got {s.shape[-1]}")
        out[:, 25:28] = s[:, 0:3]
        out[:, 28:34] = _quat_wxyz_to_rot6d(s[:, 3:7])
        out[:, 34:50] = s[:, 7:23][:, RIGHT_HAND_PERM] * RIGHT_HAND_SIGN
    return out[0] if squeeze else out


def dexjoco_action_to_canonical50(action: np.ndarray, dual_arm: bool) -> np.ndarray:
    """Convert DexJoCo OpenPI-format actions to canonical 50-D ``[L_pose9, L_hand16, R_pose9, R_hand16]``."""
    a = np.asarray(action, dtype=np.float64)
    squeeze = a.ndim == 1
    if squeeze:
        a = a[None, :]
    n = a.shape[0]
    out = np.zeros((n, RAW), dtype=np.float64)
    if dual_arm:
        if a.shape[-1] != 44:
            raise ValueError(f"Expected dual-arm action dim 44, got {a.shape[-1]}")
        out[:, 0:3] = a[:, 22:25]
        out[:, 3:9] = _rotvec_to_rot6d(a[:, 25:28])
        out[:, 9:25] = a[:, 28:44][:, LEFT_HAND_PERM] * LEFT_HAND_SIGN
        out[:, 25:28] = a[:, 0:3]
        out[:, 28:34] = _rotvec_to_rot6d(a[:, 3:6])
        out[:, 34:50] = a[:, 6:22][:, RIGHT_HAND_PERM] * RIGHT_HAND_SIGN
    else:
        if a.shape[-1] != 22:
            raise ValueError(f"Expected single-arm action dim 22, got {a.shape[-1]}")
        out[:, 25:28] = a[:, 0:3]
        out[:, 28:34] = _rotvec_to_rot6d(a[:, 3:6])
        out[:, 34:50] = a[:, 6:22][:, RIGHT_HAND_PERM] * RIGHT_HAND_SIGN
    return out[0] if squeeze else out


def canonical50_to_dexjoco_action(canonical50: np.ndarray, dual_arm: bool) -> np.ndarray:
    """Invert :func:`dexjoco_action_to_canonical50` for closed-loop DexJoCo policy evaluation."""
    c = np.asarray(canonical50, dtype=np.float64)
    squeeze = c.ndim == 1
    if squeeze:
        c = c[None, :]
    if c.shape[-1] != RAW:
        raise ValueError(f"Expected canonical action dim {RAW}, got {c.shape[-1]}")
    r_xyz = c[:, 25:28]
    r_rv = _rot6d_to_rotvec(c[:, 28:34])
    r_hand = (c[:, 34:50] * RIGHT_HAND_SIGN)[:, RIGHT_HAND_INV_PERM]
    if dual_arm:
        l_xyz = c[:, 0:3]
        l_rv = _rot6d_to_rotvec(c[:, 3:9])
        l_hand = (c[:, 9:25] * LEFT_HAND_SIGN)[:, LEFT_HAND_INV_PERM]
        out = np.concatenate([r_xyz, r_rv, r_hand, l_xyz, l_rv, l_hand], axis=-1)
    else:
        out = np.concatenate([r_xyz, r_rv, r_hand], axis=-1)
    return out[0] if squeeze else out


def active_pose_offsets(dual_arm: bool) -> Tuple[int, ...]:
    """Pose block offsets in canonical 50-D that carry real robot poses."""
    return HANDS if dual_arm else (25,)


def relative50(target: np.ndarray, anchor: np.ndarray, dual_arm: bool) -> np.ndarray:
    """Absolute rows ``[n, 50]`` and absolute proprio ``[50]`` -> relative pose rows (joints unchanged)."""
    out = pose_delta.relative(target, anchor, active_pose_offsets(dual_arm))
    if not dual_arm:
        out[:, LEFT_SLICE] = 0.0
    return out


def compose50(rel: np.ndarray, anchor: np.ndarray, dual_arm: bool) -> np.ndarray:
    """Inverse of :func:`relative50`: ``p = p_t0 + dp``, ``R = GS(dR) R_t0`` (deployment)."""
    out = pose_delta.compose(rel, anchor, active_pose_offsets(dual_arm))
    if not dual_arm:
        out[:, LEFT_SLICE] = 0.0
    return out


def canonical50_state_mask(dual_arm: bool) -> list[bool]:
    """Per-dim raw 50-D validity mask for deploy proprio (left masked on single-arm tasks)."""
    if dual_arm:
        return [True] * RAW
    return [False] * 25 + [True] * 25
