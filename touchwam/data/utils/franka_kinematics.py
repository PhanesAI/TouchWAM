"""UniVTAC joint targets to the robot-base pose of the rigid Panda hand.

The default endpoint matches UniVTAC's ``get_ee_pose`` and cuRobo config.
It does not include the separate, sensor-dependent gripper-center offset.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ARM_JOINT_NAMES = tuple(f"panda_joint{index}" for index in range(1, 8))
BASE_LINK = "panda_link0"


def _vector(text: str, description: str) -> np.ndarray:
    try:
        vector = np.asarray([float(value) for value in text.split()], dtype=np.float64)
    except ValueError as error:
        raise ValueError(f"Invalid {description}: {text!r}") from error
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{description} must contain three finite numbers, got {text!r}")
    return vector


class FrankaKinematics:
    """Convert ``[..., joint1..7 radians, finger_position metres]`` to EEF10.

    Output is ``[xyz3, rotation_column0_3, rotation_column1_3, gripper1]``.
    Positions are absolute in ``panda_link0``. Gripper values are clipped to
    the configured physical range and mapped to -1 closed / +1 open.
    """

    def __init__(
        self,
        urdf_path: str | Path,
        ee_link: str = "panda_hand",
        gripper_open: float = 0.039,
        gripper_closed: float = 0.0,
    ):
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        self.ee_link = str(ee_link)
        self.gripper_open = float(gripper_open)
        self.gripper_closed = float(gripper_closed)
        if not np.isfinite([self.gripper_closed, self.gripper_open]).all():
            raise ValueError("Gripper limits must be finite")
        if self.gripper_open <= self.gripper_closed:
            raise ValueError("gripper_open must be greater than gripper_closed")

        source = self.urdf_path.read_bytes()
        self.urdf_sha256 = hashlib.sha256(source).hexdigest()
        robot = ElementTree.fromstring(source)
        child_joints = {}
        for joint in robot.findall("joint"):
            child = joint.find("child")
            parent = joint.find("parent")
            if child is None or parent is None or not child.get("link") or not parent.get("link"):
                raise ValueError(f"URDF joint {joint.get('name')!r} is missing its parent or child link")
            child_link = child.get("link")
            if child_link in child_joints:
                raise ValueError(f"URDF has multiple parent joints for {child_link!r}")
            child_joints[child_link] = joint

        chain = []
        visited = set()
        current_link = self.ee_link
        while current_link != BASE_LINK:
            if current_link in visited:
                raise ValueError(f"Cycle in URDF chain at {current_link!r}")
            visited.add(current_link)
            if current_link not in child_joints:
                raise ValueError(f"Cannot trace {self.ee_link!r} to {BASE_LINK!r}: missing {current_link!r}")
            joint = child_joints[current_link]
            chain.append(joint)
            current_link = joint.find("parent").get("link")
        chain.reverse()

        movable_names = tuple(joint.get("name") for joint in chain if joint.get("type") != "fixed")
        if movable_names != ARM_JOINT_NAMES:
            raise ValueError(f"Expected arm joint chain {ARM_JOINT_NAMES}, got {movable_names}")

        self._chain = []
        for joint in chain:
            name = joint.get("name")
            joint_type = joint.get("type")
            if joint_type not in ("fixed", "revolute", "continuous"):
                raise ValueError(f"Unsupported joint type {joint_type!r} for {name!r}")
            origin = joint.find("origin")
            attributes = origin.attrib if origin is not None else {}
            translation = _vector(attributes.get("xyz", "0 0 0"), f"{name} origin xyz")
            angles = _vector(attributes.get("rpy", "0 0 0"), f"{name} origin rpy")
            origin_transform = np.eye(4, dtype=np.float64)
            origin_transform[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
            origin_transform[:3, 3] = translation
            axis = None
            joint_index = None
            if joint_type != "fixed":
                axis_element = joint.find("axis")
                axis_text = axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0"
                axis = _vector(axis_text, f"{name} axis")
                norm = np.linalg.norm(axis)
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError(f"Joint {name!r} must have a nonzero finite axis")
                axis = axis / norm
                joint_index = ARM_JOINT_NAMES.index(name)
            self._chain.append((origin_transform, axis, joint_index))

    def to_eef10(self, values: np.ndarray) -> np.ndarray:
        """Convert state or next-step absolute joint targets without time shifts."""
        raw = np.asarray(values, dtype=np.float64)
        if raw.ndim < 1 or raw.shape[-1] != 8:
            raise ValueError(f"Expected joint values with shape (..., 8), got {raw.shape}")
        if not np.isfinite(raw).all():
            raise ValueError("Joint values must be finite")
        flattened = raw.reshape(-1, 8)
        if len(flattened) == 0:
            return np.empty((*raw.shape[:-1], 10), dtype=np.float32)

        transforms = np.broadcast_to(np.eye(4), (len(flattened), 4, 4)).copy()
        for origin_transform, axis, joint_index in self._chain:
            transforms = transforms @ origin_transform
            if joint_index is not None:
                rotations = Rotation.from_rotvec(flattened[:, joint_index, None] * axis).as_matrix()
                transforms[:, :3, :3] = transforms[:, :3, :3] @ rotations
        rotation_columns = transforms[:, :3, :2].transpose(0, 2, 1).reshape(-1, 6)
        opening = (flattened[:, 7] - self.gripper_closed) / (self.gripper_open - self.gripper_closed)
        gripper = 2.0 * np.clip(opening, 0.0, 1.0) - 1.0
        result = np.concatenate((transforms[:, :3, 3], rotation_columns, gripper[:, None]), axis=-1)
        if not np.isfinite(result).all():
            raise ValueError("Forward kinematics produced nonfinite values")
        return result.astype(np.float32).reshape(*raw.shape[:-1], 10)

    def metadata(self) -> dict:
        """Return JSON-compatible provenance for normalization and checkpoints."""
        return {
            "urdf_path": str(self.urdf_path),
            "urdf_sha256": self.urdf_sha256,
            "base_link": BASE_LINK,
            "ee_link": self.ee_link,
            "arm_joint_names": list(ARM_JOINT_NAMES),
            "input_layout": "panda_joint1..7_radians,finger_position_metres",
            "output_layout": "absolute_xyz_metres,rotation_column0,rotation_column1,gripper_open_scale",
            "gripper_closed": self.gripper_closed,
            "gripper_open": self.gripper_open,
            "gripper_convention": "minus1_closed_plus1_open",
            "gripper_center_offset_applied": False,
        }
