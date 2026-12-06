"""Frozen, sensor-independent tactile region vocabulary, ordered like the action.

IDs identify coarse physical regions, not taxels, sensor models or token offsets.
Each sample uses at most one map per region. Native sensors sharing a region
must be composed by the dataset adapter. Single-arm grippers use the right side.

The ordering follows the 80-D action vector: the left side before the right,
the fingers from thumb to little finger, and the segments of a finger from the
palm to the tip, as the hand slots run from CMC / MCP to DIP. Each region also
names the action dimensions that move it (``actions``): the hand slots of the
joints proximal to that surface, or the gripper.
"""

import hashlib
import json
from dataclasses import asdict, dataclass

REGISTRY_VERSION = "touchwam_regions_67_v3"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SIDES = ("left", "right")                      # order of the action vector: left arm block first
FINGERTIP_NAMES = tuple(f"{side}.{finger}.tip" for side in ("right", "left") for finger in FINGERS)

# The 24 hand slots of the 80-D action (dexhand_slot_spec_v1): left hand at 10 + slot, right at 44 + slot;
# the gripper of an arm at 9 (left) and 43 (right).
HAND_SLOT_NAMES = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
    "wrist_FE", "wrist_AA",
)
HAND_BASE = dict(left=10, right=44)
GRIPPER_DIM = dict(left=9, right=43)


@dataclass(frozen=True)
class RegionSpec:
    id: int
    name: str
    family: str
    side: str
    groups: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()


def _finger_actions(finger, segment):
    """Hand slots of the joints that move a surface: the joint at its proximal end and, for a
    phalanx, the side swing of the finger. The base pad of a long finger sits on the palm."""
    if finger == "thumb":
        return dict(base_thenar=("thumb_CMC_FE", "thumb_CMC_AA"), proximal=("thumb_MCP_FE", "thumb_MCP_AA"),
                    tip=("thumb_IP",))[segment]
    return dict(base=("pinky_CMC",) if finger == "pinky" else (), proximal=(f"{finger}_MCP_FE", f"{finger}_MCP_AA"),
                middle=(f"{finger}_PIP",), tip=(f"{finger}_DIP",))[segment]


def _build_registry():
    rows = []

    def add(name, family, side, groups, actions=()):
        rows.append(RegionSpec(len(rows), name, family, side, tuple(groups), tuple(actions)))

    for side in SIDES:
        for finger in FINGERS:
            segments = ("base_thenar", "proximal", "tip") if finger == "thumb" else ("base", "proximal", "middle", "tip")
            for segment in segments:
                name = f"{side}.{finger}.{segment}"
                if segment == "tip":
                    groups = ("finger", "fingertip")
                elif segment == "base_thenar":     # a composite coverage class; not pure palm
                    groups = ("finger", "palm", "composite")
                else:
                    groups = ("finger",)
                add(name, "hand", side, groups, (f"{side}.{slot}" for slot in _finger_actions(finger, segment)))
        add(f"{side}.palm", "hand", side, ("palm",))
        for part in ("thenar", "hypothenar", "central", "distal", "proximal"):
            add(f"{side}.palm.{part}", "hand", side, ("palm",),
                (f"{side}.pinky_CMC",) if part == "hypothenar" else ())
        add(f"{side}.hand.dorsal", "hand", side, ("dorsal",))
        add(f"{side}.hand.other", "hand", side, ("generic",))
        add(f"{side}.wrist", "arm", side, (), (f"{side}.wrist_FE", f"{side}.wrist_AA"))
        add(f"{side}.forearm", "arm", side, ())
    for side in SIDES:
        for part in ("jaw_a.surface", "jaw_b.surface", "base"):
            add(f"{side}.gripper.{part}", "gripper", side, ("gripper",), (f"{side}.gripper",))
    for name in ("generic.surface", "generic.tool", "generic.body"):
        add(name, "generic", "unspecified", ("generic",))
    return tuple(rows)


def _hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


REGIONS = _build_registry()
REGION_NAMES = tuple(region.name for region in REGIONS)
REGISTRY_SHA256 = _hash([asdict(r) for r in REGIONS])


def region_spec(name):
    try:
        return REGIONS[REGION_NAMES.index(name)]
    except ValueError:
        raise ValueError(f"Unregistered tactile region {name!r}; declare an explicit canonical mapping") from None


def region_id(name):
    """Registry id of a region name."""
    return region_spec(name).id


def action_dims(name):
    """Indices in the 80-D action vector of the dimensions that move a region (empty if none)."""
    dims = []
    for action in region_spec(name).actions:
        side, part = action.split(".", 1)
        dims.append(GRIPPER_DIM[side] if part == "gripper" else HAND_BASE[side] + HAND_SLOT_NAMES.index(part))
    return tuple(dims)


def validate_registry(names):
    """Ensure region_names matches the frozen 67-region vocabulary."""
    if tuple(names) != REGION_NAMES:
        raise ValueError("region_names must match the frozen 67-region TouchWAM registry")


def registry_document():
    return dict(version=REGISTRY_VERSION, sha256=REGISTRY_SHA256, regions=[asdict(r) for r in REGIONS])


if __name__ == "__main__":
    print(json.dumps(registry_document(), ensure_ascii=False, indent=2))
