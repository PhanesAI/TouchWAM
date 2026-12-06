"""Where a tactile region sits on the body, derived from the frozen 67-region registry.

Two things are read off a region name:

- its *address*: side, member (thumb, palm, gripper, ...) and segment (tip, proximal, ...),
  embedded separately so that "left index tip" shares parameters with "right index tip"
  and with "right index middle";
- its *distance* to every other region along the hand, used as an attention bias: a
  fingertip is one joint from its middle phalanx and several from the opposite palm edge.
"""

from __future__ import annotations

from collections import deque

import torch

from touchwam.tactile.registry import FINGERS, REGION_NAMES

SIDES = ("right", "left", "unspecified")
MEMBERS = (*FINGERS, "palm", "hand", "wrist", "forearm", "gripper", "generic")
SEGMENTS = ("whole", "tip", "middle", "proximal", "base", "base_thenar", "thenar", "hypothenar", "central",
            "distal", "dorsal", "other", "jaw_a", "jaw_b", "surface", "tool", "body")
PALM_PARTS = ("thenar", "hypothenar", "distal", "proximal")
MAX_HOPS = 9                       # thumb tip to another fingertip; longer paths share this bucket
UNCONNECTED = MAX_HOPS + 1         # same side, no path (a gripper and a hand never coexist)
OTHER_SIDE = MAX_HOPS + 2
BUCKETS = MAX_HOPS + 3


def address(name):
    """``(side, member, segment)`` indices of a registry region name."""
    parts = name.split(".")
    if parts[0] == "generic":
        side, member, segment = "unspecified", "generic", parts[1]
    else:
        side, member = parts[0], parts[1]
        segment = parts[2] if len(parts) > 2 else "whole"
    return SIDES.index(side), MEMBERS.index(member), SEGMENTS.index(segment)


def _edges(side):
    """Neighbouring regions of one hand or gripper: along each finger, then across the palm."""
    edges = []
    for finger in FINGERS[1:]:
        chain = [f"{side}.{finger}.{segment}" for segment in ("tip", "middle", "proximal", "base")]
        edges += list(zip(chain, chain[1:])) + [(chain[-1], f"{side}.palm.distal")]
    edges += [(f"{side}.thumb.tip", f"{side}.thumb.proximal"),
              (f"{side}.thumb.proximal", f"{side}.thumb.base_thenar"),
              (f"{side}.thumb.base_thenar", f"{side}.palm.thenar")]
    edges += [(f"{side}.palm.central", f"{side}.palm.{part}") for part in PALM_PARTS]
    # The undivided palm of the twelve-region layout stands for all of its parts.
    edges += [(f"{side}.palm", f"{side}.palm.{part}") for part in (*PALM_PARTS, "central")]
    edges += [(f"{side}.palm.central", f"{side}.hand.dorsal"), (f"{side}.palm.central", f"{side}.hand.other"),
              (f"{side}.palm.proximal", f"{side}.wrist"), (f"{side}.wrist", f"{side}.forearm")]
    jaws = [f"{side}.gripper.jaw_a.surface", f"{side}.gripper.jaw_b.surface"]
    edges += [(jaws[0], jaws[1]), (jaws[0], f"{side}.gripper.base"), (jaws[1], f"{side}.gripper.base")]
    return edges


def distance_buckets():
    """``[67, 67]`` bucket of every region pair: hops along the hand, unconnected, or other side."""
    index = {name: i for i, name in enumerate(REGION_NAMES)}
    neighbours = {i: set() for i in index.values()}
    for side in ("right", "left"):
        for a, b in _edges(side):
            neighbours[index[a]].add(index[b])
            neighbours[index[b]].add(index[a])
    sides = [address(name)[0] for name in REGION_NAMES]
    table = torch.full((len(index), len(index)), UNCONNECTED, dtype=torch.long)
    for start in index.values():
        hops, queue = {start: 0}, deque([start])
        while queue:
            node = queue.popleft()
            for other in neighbours[node]:
                if other not in hops:
                    hops[other] = hops[node] + 1
                    queue.append(other)
        for other, count in hops.items():
            table[start, other] = min(count, MAX_HOPS)
    side = torch.tensor(sides)
    table[side[:, None] != side[None, :]] = OTHER_SIDE
    table.fill_diagonal_(0)
    return table


def address_table():
    """``[67, 3]`` side, member and segment index of every registry region."""
    return torch.tensor([address(name) for name in REGION_NAMES], dtype=torch.long)
