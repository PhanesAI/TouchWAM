"""Bench2Dex dual-arm dexterous embodiments -> TouchWAM EEF + hand layout.

Every Bench2Dex robot is two arms, each ending in a dexterous hand. The training
label of one row is ``[left pose9, left hand joints, right pose9, right hand joints]``
in the URDF root frame: pose9 = xyz + the first two rotation-matrix columns of the
hand base link, hand joints = absolute active joint angles.

The layout is derived from files, never from hand-written tables:

* sides: the link that carries ``cam_wrist_left`` / ``cam_wrist_right`` in the
  recorded camera definitions, so "left" means what the simulator calls left;
* arm joints: the non-fixed joints on the URDF path from the root to that link;
* hand joints: active joints (``active_dof_maps.yml``) below that link, in the
  active-map order; their deepest common ancestor link is the hand base (EEF);
* 80-D slots: Sharpa keeps the pretrained named 22-joint layout; every other hand
  is front-aligned into the 24 hand slots, the convention of the pretraining
  dexterous sources (``robocoin._build_dex_unify_map``).

Mimic and locked joints stay outside the label. The simulator's ``--active-dof``
path recomputes mimic joints and holds locked joints, exactly as in the recording.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np

SHARPA = "multi_iiwa7_with_sharpa"
# Pretrained Sharpa slots: thumb_MCP_AA and pinky_CMC are inactive in Bench2Dex.
SHARPA_UNIFY_MAP = ["0-8", "10-12", "14-26", "28-31", "34-42", "44-46", "48-60", "62-65"]
MAX_HAND_DOF = 24
LEFT_HAND_SLOT, RIGHT_POSE_SLOT, RIGHT_HAND_SLOT = 10, 34, 44
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Region order of the Sharpa layout: right hand first.
REGION_ORDER = [f"{side}.{finger}.tip" for side in ("right", "left") for finger in FINGERS]
_FINGER_PATTERNS = (
    ("thumb", r"thumb|th(?=j)"),
    ("index", r"index|ff(?=j)"),
    ("middle", r"middle|mf(?=j)"),
    ("ring", r"ring|rf(?=j)"),
    ("pinky", r"pinky|little|lf(?=j)"),
)


def sanitized_urdf_text(urdf_path, name_sanitize=None, removed=None) -> str:
    """URDF text with joint names (and mimic references) renamed as the simulator reports them.

    Some vendor URDFs attach one leaf frame name (e.g. Schunk ``thtip``) to both
    hands through fixed joints. Such frames carry no joint and no child, but make
    the link tree ambiguous, so those fixed joints are dropped (and listed in
    ``removed`` when a list is given).
    """
    mapping = dict(name_sanitize or {})
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    parents, has_children = {}, set()
    for joint in root.findall("joint"):
        parents.setdefault(joint.find("child").attrib["link"], []).append(joint)
        has_children.add(joint.find("parent").attrib["link"])
    for child, owners in parents.items():
        if len(owners) > 1:
            if child in has_children or any(j.attrib["type"] != "fixed" for j in owners):
                raise ValueError(f"Link {child} has several parents and is not a fixed leaf frame")
            for joint in owners:
                root.remove(joint)
                if removed is not None:
                    removed.append(dict(joint=joint.attrib["name"], child=child,
                                        parent=joint.find("parent").attrib["link"]))
            for link in root.findall("link"):
                if link.attrib["name"] == child:
                    root.remove(link)
    for joint in root.findall("joint"):
        name = joint.attrib["name"]
        joint.attrib["name"] = mapping.get(name, name)
        mimic = joint.find("mimic")
        if mimic is not None:
            mimic.attrib["joint"] = mapping.get(mimic.attrib["joint"], mimic.attrib["joint"])
    return ET.tostring(root, encoding="unicode")


def _urdf_graph(urdf_path):
    root = ET.parse(urdf_path).getroot()
    links = {link.attrib["name"] for link in root.findall("link")}
    parent_of, joints = {}, {}
    for joint in root.findall("joint"):
        child, parent = joint.find("child").attrib["link"], joint.find("parent").attrib["link"]
        if child in parent_of:
            raise ValueError(f"Link {child} has two parents")
        name = joint.attrib["name"]
        parent_of[child] = (name, joint.attrib["type"], parent)
        limit = joint.find("limit")
        joints[name] = dict(
            type=joint.attrib["type"], parent=parent, child=child, mimic=joint.find("mimic") is not None,
            limits=(float(limit.attrib["lower"]), float(limit.attrib["upper"]))
            if limit is not None and "lower" in limit.attrib and "upper" in limit.attrib else None,
        )
    roots = sorted(links - set(parent_of))
    if len(roots) != 1:
        raise ValueError(f"Expected one URDF root link, got {roots}")
    return roots[0], parent_of, joints


def _path_links(link, parent_of):
    """Links from the root down to ``link`` (inclusive)."""
    path = [link]
    while link in parent_of:
        link = parent_of[link][2]
        path.append(link)
    return path[::-1]


def finger_region(site: str) -> str:
    """Map a recorded fingertip tacmap site name to its canonical TouchWAM region."""
    lowered = site.lower()
    side = next((s for s in SIDES if lowered.startswith(s + "_")), None)
    if side is None:
        raise ValueError(f"Tacmap site has no left_/right_ prefix: {site}")
    rest = lowered[len(side) + 1:]
    matches = [finger for finger, pattern in _FINGER_PATTERNS if re.match(pattern, rest)]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify one finger in tacmap site {site}: {matches}")
    return f"{side}.{matches[0]}.tip"


def tactile_layout(sites) -> tuple[list[str], list[str]]:
    """Sites and regions in the canonical region order; every site must be a distinct fingertip."""
    by_region = {}
    for site in sites:
        region = finger_region(site)
        if region in by_region:
            raise ValueError(f"Two tacmap sites map to {region}: {by_region[region]}, {site}")
        by_region[region] = site
    regions = [r for r in REGION_ORDER if r in by_region]
    return [by_region[r] for r in regions], regions


def _ranges(indices) -> list[str]:
    out, start = [], None
    for i, value in enumerate(indices):
        if start is None:
            start = value
        if i + 1 == len(indices) or indices[i + 1] != value + 1:
            out.append(f"{start}-{value}")
            start = None
    return out


def derive_embodiment(robot_key, urdf_path, active_map: dict, wrist_links: dict, tacmap_sites) -> dict:
    """Training/evaluation layout of one robot from its sanitized URDF, active map and camera mounts."""
    info = active_map["robots"][robot_key]
    root, parent_of, joints = _urdf_graph(urdf_path)
    active = list(info["active_joint_names"])
    if set(active) - set(joints):
        raise ValueError(f"Active joints missing from URDF: {sorted(set(active) - set(joints))}")
    sides, used = {}, set()
    for side in SIDES:
        wrist = wrist_links[side]
        path = _path_links(wrist, parent_of)
        if path[0] != root:
            raise ValueError(f"{side} wrist camera link {wrist} is not below {root}")
        arm = [parent_of[link][0] for link in path[1:] if parent_of[link][1] != "fixed"]
        hand = [name for name in active if name not in arm and wrist in _path_links(joints[name]["child"], parent_of)]
        if not arm or not hand:
            raise ValueError(f"Empty {side} arm or hand for {robot_key}")
        if any(joints[name]["mimic"] or name not in active for name in arm):
            raise ValueError(f"{side} arm chain contains inactive or mimic joints")
        # Deepest link shared by every hand joint's parent path = hand base (EEF).
        paths = [_path_links(joints[name]["parent"], parent_of) for name in hand]
        common = [link for link in paths[0] if all(link in p for p in paths[1:])]
        end = common[-1]
        if wrist not in common or len(hand) > MAX_HAND_DOF:
            raise ValueError(f"Unexpected {side} hand structure for {robot_key}")
        if used & set(arm + hand):
            raise ValueError("Left and right chains share joints")
        used |= set(arm + hand)
        sides[side] = dict(wrist_camera_link=wrist, end_link=end, arm_joints=arm, hand_joints=hand)
    if used != set(active):
        raise ValueError(f"Active joints outside both arm/hand chains: {sorted(set(active) - used)}")
    k_left, k_right = (len(sides[s]["hand_joints"]) for s in SIDES)
    raw_dim = 18 + k_left + k_right
    if robot_key == SHARPA:
        if (k_left, k_right) != (20, 20):
            raise ValueError("Expected 20 active Sharpa joints per hand")
        unify, semantics = list(SHARPA_UNIFY_MAP), "sharpa_named_22_joint_pretrained_slots"
    else:
        dst = (list(range(0, 9)) + list(range(LEFT_HAND_SLOT, LEFT_HAND_SLOT + k_left))
               + list(range(RIGHT_POSE_SLOT, RIGHT_POSE_SLOT + 9))
               + list(range(RIGHT_HAND_SLOT, RIGHT_HAND_SLOT + k_right)))
        unify, semantics = _ranges(dst), "front_aligned_active_joints"
    sites, regions = tactile_layout(tacmap_sites)
    limits = {name: joints[name]["limits"] for name in used}
    if any(value is None for value in limits.values()):
        raise ValueError("Every arm and hand joint needs finite URDF limits")
    return dict(
        schema="bench2dex_embodiment_v1", robot_key=robot_key, root_link=root, sides=sides,
        raw_layout=["left_pose9", "left_hand", "right_pose9", "right_hand"], raw_dim=raw_dim,
        hand_dofs=[k_left, k_right], rot6d_raw_dims=list(range(3, 9)) + list(range(12 + k_left, 18 + k_left)),
        unify_action_map=unify, hand_slot_semantics=semantics,
        pose_representation="absolute xyz metres + rotation columns 0 then 1 of the hand base, URDF root frame",
        hand_representation="absolute active joint angles, radians, active-map order",
        joint_limits={name: list(value) for name, value in sorted(limits.items())},
        tacmap_sites=sites, tactile_regions=regions,
    )


def side_offsets(embodiment: dict) -> dict:
    """Raw-vector offsets of each side's pose9 and hand block."""
    k_left = embodiment["hand_dofs"][0]
    return {"left": (0, 9), "right": (9 + k_left, 18 + k_left)}


def convert_rows(q: np.ndarray, names: list[str], fk, embodiment: dict) -> np.ndarray:
    """Joint rows -> raw training rows ``[L pose9, L hand, R pose9, R hand]`` (float32)."""
    from touchwam.kinematics import pose9

    lookup = {name: i for i, name in enumerate(names)}
    if len(lookup) != len(names):
        raise ValueError("Duplicate joint names")
    parts = []
    for side in SIDES:
        spec = embodiment["sides"][side]
        parts.append(pose9(fk.forward(q, names, spec["end_link"])))
        parts.append(q[:, [lookup[n] for n in spec["hand_joints"]]])
    return np.concatenate(parts, axis=-1).astype(np.float32)


__all__ = [
    "SHARPA", "SHARPA_UNIFY_MAP", "REGION_ORDER", "derive_embodiment", "convert_rows", "finger_region",
    "sanitized_urdf_text", "side_offsets", "tactile_layout",
]
