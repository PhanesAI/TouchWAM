"""Small CPU URDF forward-kinematics reader (metres, radians, column vectors)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class URDFKinematics:
    """Evaluate selected chains without importing meshes or simulator packages."""

    def __init__(self, path: str | Path, root_link: str):
        self.root_link = root_link
        self.joints = {}
        self._chains = {}
        tree = ET.parse(path).getroot()
        if root_link not in {link.attrib["name"] for link in tree.findall("link")}:
            raise ValueError(f"Unknown root link: {root_link}")
        for joint in tree.findall("joint"):
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            axis_node = joint.find("axis")
            axis = np.fromstring(axis_node.get("xyz", "1 0 0") if axis_node is not None else "1 0 0", sep=" ")
            if joint.attrib["type"] != "fixed":
                if np.linalg.norm(axis) == 0:
                    raise ValueError(f"Zero axis for {joint.attrib['name']}")
                axis = axis / np.linalg.norm(axis)
            child = joint.find("child").attrib["link"]
            if child in self.joints:
                raise ValueError(f"Multiple parents for {child}")
            self.joints[child] = (
                joint.attrib["name"],
                joint.attrib["type"],
                joint.find("parent").attrib["link"],
                transform,
                axis,
                joint.find("mimic") is not None,
            )

    def _chain(self, joint_names, end_link):
        """Validated root-to-end joint chain with column indices; cached per (names, end link)."""
        key = (tuple(joint_names), end_link)
        cached = self._chains.get(key)
        if cached is not None:
            return cached
        if len(set(joint_names)) != len(joint_names):
            raise ValueError("Expected unique joint_names and q shaped (frames, joints)")
        lookup = {name: i for i, name in enumerate(joint_names)}
        chain, seen = [], set()
        link = end_link
        while link != self.root_link:
            if link in seen or link not in self.joints:
                raise ValueError(f"No acyclic chain from {self.root_link} to {end_link}")
            seen.add(link)
            entry = self.joints[link]
            chain.append(entry)
            link = entry[2]
        steps = []
        for name, kind, _, origin, axis, mimic in reversed(chain):
            if kind == "fixed":
                steps.append((origin, None, None, None))
                continue
            if mimic or kind not in ("revolute", "continuous", "prismatic"):
                raise ValueError(f"Unsupported chain joint {name}: {kind}, mimic={mimic}")
            if name not in lookup:
                raise ValueError(f"Missing chain joint {name}")
            steps.append((origin, name, kind, (lookup[name], axis)))
        self._chains[key] = steps
        return steps

    def forward(self, q: np.ndarray, joint_names: list[str], end_link: str) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != len(joint_names):
            raise ValueError("Expected unique joint_names and q shaped (frames, joints)")
        steps = self._chain(joint_names, end_link)
        eye = np.broadcast_to(np.eye(4), (len(q), 4, 4))
        result = eye.copy()
        for origin, name, kind, column in steps:
            result = result @ origin
            if kind is None:
                continue
            index, axis = column
            values = q[:, index]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite values for joint {name}")
            motion = eye.copy()
            if kind == "prismatic":
                motion[:, :3, 3] = values[:, None] * axis
            else:
                motion[:, :3, :3] = Rotation.from_rotvec(values[:, None] * axis).as_matrix()
            result = result @ motion
        return result


def pose9(transform: np.ndarray) -> np.ndarray:
    """xyz + rot6d: first rotation column followed by second column."""
    return np.concatenate((transform[..., :3, 3], transform[..., :3, 0], transform[..., :3, 1]), axis=-1)
