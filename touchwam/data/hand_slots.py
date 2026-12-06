"""Dexterous-hand slot layouts read from published ``dexhand_slot_spec_v1`` files.

A hand slot spec (``<raw>/<dataset>/hand_slots/<version>/hand_slot_spec.yaml``) says, for one
hand model in one dataset, which semantic hand slot every stored hand value belongs to, with
which sign, and which values must not be used.  This module turns such a spec into what a
reader needs:

* the destination slots of a dexterous-hand raw vector laid out as
  ``[L_pose(9), L_fingers(kL), R_pose(9), R_fingers(kR)]`` (:func:`hand_unify_map`);
* a per-dimension sign over that raw vector (:meth:`HandSlotLayout.raw_sign`).  The reader
  multiplies the raw hand values by it *before* normalization and applies the same sign to
  the statistics (:func:`orient_stats`), so the value in a slot follows the slot's positive
  direction and the stored (raw) statistics stay valid;
* raw-width validity masks for the action and the state (:meth:`HandSlotLayout.raw_masks`).

The 80-D unified vector keeps 24 slots per hand: left ``10 + offset``, right ``44 + offset``.
Readers without a configured spec keep the old order-aligned layout (:func:`hand_unify_map`
with ``layout=None``).  A dexterous-hand bucket that no configured spec covers is read with
all hand dimensions masked: unverified dimensions do not enter training.

Besides the AgiBot / RoboCOIN layouts (two hands of one vector feature, per-bucket masks) a spec may
describe (used by :class:`HandColumns`, the phase-2 reader):

* one hand only (``dataset.sides: [left]``; a single-arm robot whose hand sits in the left slots);
* a feature per hand (``hand_block`` of a feature names one side only) and an explicit joint order
  per feature (``features[].joint_index``) where a feature does not store the joints in the order
  of ``vector_index``;
* per-episode masks (``valid_mask_overrides[].where.episodes``) and per-joint value bounds
  (``joints[].to_slot_value``: ``min(<stream>, c)``, ``max(<stream>, c)`` or ``as stored``);
* no bucket coverage at all: such a spec applies to every bucket of the source that configures it
  (one hand model per source).
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import yaml

from touchwam.data.utils.lerobotv3 import DataContractError

logger = logging.getLogger(__name__)

SPEC_SCHEMA = "dexhand_slot_spec_v1"
SPEC_FILE = "hand_slot_spec.yaml"
HAND_SLOTS = 24
LEFT_HAND_BASE = 10
RIGHT_HAND_BASE = LEFT_HAND_BASE + HAND_SLOTS + 10  # 44: the right pose block sits between the two hands
POSE_DIM = 9  # per arm: position (3) + rot6d (6)
_SIDES = ("left", "right")
_STAT_FIELDS = ("mean", "std", "min", "max", "q01", "q99")


@dataclass(frozen=True)
class HandSlotLayout:
    """Slots, signs and validity of the hand dimensions of one bucket (index = position in the hand)."""

    spec_id: Optional[str]  # "<dataset>/hand_slots/<version>"; None for an unverified hand
    spec_sha256: Optional[str]
    offsets: Tuple[np.ndarray, np.ndarray]  # slot offset (0..23) per hand dim, left / right
    signs: Tuple[np.ndarray, np.ndarray]  # +1 / -1 per hand dim
    action_valid: Tuple[np.ndarray, np.ndarray]
    state_valid: Tuple[np.ndarray, np.ndarray]
    # (episodes, side, hand dims, "action" | "state"): values never used in these episodes
    episode_invalid: Tuple[tuple, ...] = ()
    # stream -> side -> (lower, upper) per hand dim, applied to the stored value before the sign
    bounds: dict = field(default_factory=dict)

    @property
    def dof(self) -> Tuple[int, int]:
        return int(len(self.offsets[0])), int(len(self.offsets[1]))

    def raw_sign(self, tail: int = 0) -> Optional[np.ndarray]:
        """Sign over ``[L_pose, L_fingers, R_pose, R_fingers] + tail`` (None when every sign is +1)."""
        if all((s == 1).all() for s in self.signs):
            return None
        one = np.ones(POSE_DIM, dtype=np.float32)
        return np.concatenate([one, self.signs[0], one, self.signs[1], np.ones(int(tail))]).astype(np.float32)

    def raw_masks(self, tail: int = 0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """(action, state) validity over the raw vector; None for a stream with nothing masked."""
        out = []
        for valid in (self.action_valid, self.state_valid):
            if all(v.all() for v in valid):
                out.append(None)
                continue
            ok = np.ones(POSE_DIM, dtype=bool)
            out.append(np.concatenate([ok, valid[0], ok, valid[1], np.ones(int(tail), dtype=bool)]))
        return out[0], out[1]

    def describe(self) -> dict:
        return {
            "spec": self.spec_id,
            "spec_sha256": self.spec_sha256,
            "slot_offsets": {s: self.offsets[i].tolist() for i, s in enumerate(_SIDES)},
            "sign": {s: self.signs[i].astype(int).tolist() for i, s in enumerate(_SIDES)},
            "action_valid": {s: self.action_valid[i].tolist() for i, s in enumerate(_SIDES)},
            "state_valid": {s: self.state_valid[i].tolist() for i, s in enumerate(_SIDES)},
            **({"episode_invalid": [dict(episodes=len(e), side=s, dims=list(d), stream=st)
                                    for e, s, d, st in self.episode_invalid]} if self.episode_invalid else {}),
            **({"bounds": {st: {s: [np.asarray(b).tolist() for b in lohi] for s, lohi in v.items()}
                           for st, v in self.bounds.items()}} if self.bounds else {}),
        }


def unverified_layout(k_left: int, k_right: int) -> HandSlotLayout:
    """Order-aligned slots with every hand dimension masked (a hand no spec covers)."""
    ks = (int(k_left), int(k_right))
    return HandSlotLayout(
        spec_id=None,
        spec_sha256=None,
        offsets=tuple(np.arange(k, dtype=np.int64) for k in ks),
        signs=tuple(np.ones(k, dtype=np.float32) for k in ks),
        action_valid=tuple(np.zeros(k, dtype=bool) for k in ks),
        state_valid=tuple(np.zeros(k, dtype=bool) for k in ks),
    )


def hand_unify_map(k_left: int, k_right: int, layout: Optional[HandSlotLayout] = None) -> list:
    """Destination slots of ``[L_pos(3), L_rot6d(6), L_fingers(kL), R_pos(3), R_rot6d(6), R_fingers(kR)]``.

    Pose goes to the shared pose slots ``0-8`` / ``34-42``.  Without a layout the fingers are
    front-aligned in the hand regions (``10..10+kL`` / ``44..44+kR``); with a layout each finger
    dimension goes to its semantic slot.  Scalar-gripper slots and unused hand slots stay unmapped.
    """
    k_left, k_right = int(k_left), int(k_right)
    r_pos = LEFT_HAND_BASE + HAND_SLOTS
    if layout is None:
        left, right = np.arange(k_left), np.arange(k_right)
    else:
        if layout.dof != (k_left, k_right):
            raise DataContractError(f"hand slot layout {layout.spec_id} has DOF {layout.dof}, bucket has {(k_left, k_right)}")
        left, right = layout.offsets
    return (
        list(range(0, POSE_DIM))
        + [LEFT_HAND_BASE + int(o) for o in left]
        + list(range(r_pos, r_pos + POSE_DIM))
        + [RIGHT_HAND_BASE + int(o) for o in right]
    )


def orient_stats(stats: Optional[dict], sign: Optional[np.ndarray]) -> Optional[dict]:
    """Statistics of ``sign * x`` from the statistics of ``x`` (same width as ``sign``).

    Where the sign is -1: mean -> -mean, min <-> -max, q01 <-> -q99; std is unchanged.
    Normalizing ``sign * x`` with the result equals ``sign * normalize(x)`` in every mode.
    """
    if stats is None or sign is None:
        return stats
    sign = np.asarray(sign, dtype=np.float32)
    flip = sign < 0
    out = dict(stats)
    for key in _STAT_FIELDS:
        if np.asarray(stats[key]).shape[-1] != sign.shape[0]:
            raise DataContractError(f"stats '{key}' width {np.asarray(stats[key]).shape[-1]} != sign width {sign.shape[0]}")
    for low, high in (("min", "max"), ("q01", "q99")):
        lo, hi = np.asarray(stats[low], dtype=np.float32), np.asarray(stats[high], dtype=np.float32)
        out[low] = np.where(flip, -hi, lo).astype(np.float32)
        out[high] = np.where(flip, -lo, hi).astype(np.float32)
    out["mean"] = (np.asarray(stats["mean"], dtype=np.float32) * sign).astype(np.float32)
    out["std"] = np.asarray(stats["std"], dtype=np.float32).copy()
    return out


class HandSlotSpec:
    """One parsed ``hand_slot_spec.yaml``."""

    def __init__(self, path: Path, raw: dict, sha256: str):
        self.path = path
        self.sha256 = sha256
        if raw.get("schema") != SPEC_SCHEMA:
            raise DataContractError(f"{path}: schema {raw.get('schema')!r}, expected {SPEC_SCHEMA!r}")
        if raw.get("status") != "published":
            raise DataContractError(f"{path}: status {raw.get('status')!r}; only published hand slot specs are read")
        vocab = raw.get("slot_vocabulary") or {}
        names = list(vocab.get("names") or [])
        vec = vocab.get("unified_vector") or {}
        want = {"left_hand_base": LEFT_HAND_BASE, "right_hand_base": RIGHT_HAND_BASE, "slots_per_hand": HAND_SLOTS}
        if len(names) != HAND_SLOTS or any(vec.get(k) != v for k, v in want.items()):
            raise DataContractError(f"{path}: slot vocabulary / unified vector does not match the reader ({want})")
        dataset = raw.get("dataset") or {}
        self.dataset = str(dataset.get("name"))
        self.spec_id = f"{path.parent.parent.parent.name}/{path.parent.parent.name}/{path.parent.name}"
        self._prefixes = tuple(str(p) for p in dataset.get("bucket_name_prefixes") or ())
        self._buckets = frozenset(str(b) for b in list(dataset.get("tasks") or []) + list(dataset.get("bucket_names") or []))
        # Without any coverage the spec belongs to the source that configures it (resolve_hand_slot_layout).
        self.coverage_declared = bool(self._prefixes or self._buckets)
        self.sides = tuple(dataset.get("sides") or _SIDES)
        if not self.sides or set(self.sides) - set(_SIDES) or len(set(self.sides)) != len(self.sides):
            raise DataContractError(f"{path}: dataset.sides must name left and / or right, got {self.sides}")
        joints = sorted(raw.get("joints") or [], key=lambda j: int(j["index_in_hand"]))
        if [int(j["index_in_hand"]) for j in joints] != list(range(len(joints))) or not joints:
            raise DataContractError(f"{path}: joints must list index_in_hand 0..k-1")
        self.k = len(joints)
        offsets, signs, index, bounds = {}, {}, {}, {"action": {}, "state": {}}
        empty = np.zeros(0, dtype=np.int64)
        for side in _SIDES:
            if side not in self.sides:
                offsets[side], signs[side], index[side] = empty, np.zeros(0, dtype=np.float32), empty
                for stream in bounds:
                    bounds[stream][side] = (np.zeros(0, np.float32), np.zeros(0, np.float32))
                continue
            off = np.asarray([int(j["slot_offset"]) for j in joints], dtype=np.int64)
            for j, o in zip(joints, off):
                if names[o] != j["slot"] or int(j["unified_index"][side]) != (LEFT_HAND_BASE if side == "left" else RIGHT_HAND_BASE) + o:
                    raise DataContractError(f"{path}: joint {j['index_in_hand']} slot / unified index are inconsistent")
            if len(set(off.tolist())) != len(off):
                raise DataContractError(f"{path}: two hand dimensions share one slot")
            sg = np.asarray([int(j["sign"][side]) for j in joints], dtype=np.float32)
            if not np.isin(sg, (-1.0, 1.0)).all():
                raise DataContractError(f"{path}: signs must be +1 or -1")
            offsets[side], signs[side] = off, sg
            index[side] = np.asarray([int(j["vector_index"][side]) for j in joints], dtype=np.int64)
            for stream in bounds:
                lohi = np.asarray([_slot_value_bounds(j.get("to_slot_value"), stream, path) for j in joints], np.float32)
                bounds[stream][side] = (lohi[:, 0], lohi[:, 1])
        self._offsets, self._signs, self._index = offsets, signs, index
        self._bounds = {s: v for s, v in bounds.items() if any(np.isfinite(np.concatenate(lh)).any() for lh in v.values())}
        um = raw.get("unified_map") or {}
        for side in self.sides:  # the summary block must agree with the per-joint records
            block = um.get(side) or {}
            base = LEFT_HAND_BASE if side == "left" else RIGHT_HAND_BASE
            if list(block.get("target_indices") or []) != (base + offsets[side]).tolist() or [
                int(s) for s in block.get("sign") or []
            ] != signs[side].astype(int).tolist():
                raise DataContractError(f"{path}: unified_map.{side} disagrees with joints[]")
        self._features = {str(f["key"]): f for f in raw.get("features") or [] if isinstance(f, dict) and "key" in f}
        self._overrides = list(um.get("valid_mask_overrides") or []) + list(raw.get("valid_mask_overrides") or [])
        for o in self._overrides:
            self._check_override(o)

    @property
    def dof(self) -> Tuple[int, int]:
        return tuple(int(len(self._offsets[s])) for s in _SIDES)

    # ----- coverage ---------------------------------------------------------

    def covers(self, bucket: str) -> bool:
        return bucket in self._buckets or any(bucket.startswith(p) for p in self._prefixes)

    # ----- columns ----------------------------------------------------------

    def indices(self, feature: str, side: str) -> np.ndarray:
        """Positions of the hand joints (in ``index_in_hand`` order) inside ``feature`` for ``side``.

        ``features[].joint_index[side]`` when given; the joints' ``vector_index`` for the first feature that
        stores this side; ``range(hand_block[side])`` for the others.
        """
        if side not in self.sides:
            raise DataContractError(f"{self.spec_id}: no {side} hand")
        f = self._features.get(feature)
        block = ((f or {}).get("hand_block") or {}).get(side)
        if f is None or block is None:
            raise DataContractError(f"{self.spec_id}: feature {feature!r} holds no {side} hand")
        if (f.get("joint_index") or {}).get(side) is not None:
            got = np.asarray(f["joint_index"][side], dtype=np.int64)
        elif feature == self._vector_feature(side):
            got = self._index[side]
        else:
            got = np.arange(*block, dtype=np.int64)
        lo, hi = int(block[0]), int(block[1])
        if len(got) != self.k or len(set(got.tolist())) != self.k or got.min() < lo or got.max() >= hi:
            raise DataContractError(f"{self.spec_id}: {side}-hand indices {got.tolist()} of {feature} are not "
                                    f"{self.k} distinct positions inside its hand_block {block}")
        return got

    def _vector_feature(self, side: str) -> Optional[str]:
        for key, f in self._features.items():
            if ((f.get("hand_block") or {}).get(side)) is not None:
                return key
        return None

    def feature_width(self, feature: str) -> Optional[int]:
        w = (self._features.get(feature) or {}).get("width")
        return int(w) if isinstance(w, int) else None

    # ----- masks ------------------------------------------------------------

    def _check_override(self, o: dict) -> None:
        if o.get("valid") is not False:
            raise DataContractError(f"{self.path}: valid_mask_overrides entries must set valid: false, got {o}")
        if "hand_dims" not in o:
            if "vector_indices" in o:  # values outside the hand block; readers take the hand by name
                return
            raise DataContractError(f"{self.path}: cannot interpret mask override {o}")
        if o.get("side") not in ("left", "right", "both"):
            raise DataContractError(f"{self.path}: mask override side must be left / right / both, got {o}")
        where = o.get("where")
        if not (isinstance(where, str) or (isinstance(where, dict) and set(where) <= {"robot_type", "buckets", "episodes"} and where)):
            raise DataContractError(f"{self.path}: cannot interpret mask override condition {where!r}")
        if isinstance(where, dict) and "episodes" in where and not all(isinstance(e, int) for e in where["episodes"]):
            raise DataContractError(f"{self.path}: per-episode mask overrides must list episode indices: {where!r}")
        if not (o.get("features") or o.get("feature")):
            raise DataContractError(f"{self.path}: mask override names no feature: {o}")

    @staticmethod
    def _applies(where, bucket: str, robot_type: Optional[str]) -> bool:
        if isinstance(where, str):  # free-text "everywhere" condition
            return True
        ok = True
        if "robot_type" in where:
            ok &= robot_type is not None and str(where["robot_type"]) == str(robot_type)
        if "buckets" in where:
            ok &= bucket in {str(b) for b in where["buckets"]}
        return bool(ok)

    def layout(self, bucket: str, robot_type: Optional[str]) -> HandSlotLayout:
        k = {s: len(self._offsets[s]) for s in _SIDES}
        act = {s: np.ones(k[s], dtype=bool) for s in _SIDES}
        state = {s: np.ones(k[s], dtype=bool) for s in _SIDES}
        per_episode = []
        for o in self._overrides:
            if "hand_dims" not in o or not self._applies(o["where"], bucket, robot_type):
                continue
            dims = list(range(self.k)) if o["hand_dims"] == "all" else [int(d) for d in o["hand_dims"]]
            feats = o.get("features") or [o.get("feature")]
            for side in self.sides if o["side"] == "both" else (o["side"],):
                if side not in self.sides:
                    continue
                for feat in feats:
                    stream = "action" if str(feat).startswith("action") else "state"
                    if isinstance(o["where"], dict) and "episodes" in o["where"]:
                        per_episode.append((frozenset(int(e) for e in o["where"]["episodes"]), side, tuple(dims), stream))
                    else:
                        (act if stream == "action" else state)[side][dims] = False
        return HandSlotLayout(
            spec_id=self.spec_id,
            spec_sha256=self.sha256,
            offsets=(self._offsets["left"], self._offsets["right"]),
            signs=(self._signs["left"], self._signs["right"]),
            action_valid=(act["left"], act["right"]),
            state_valid=(state["left"], state["right"]),
            episode_invalid=tuple(per_episode),
            bounds=self._bounds,
        )

    # ----- consistency with the bucket ---------------------------------------

    def check_indices(self, bucket: str, action_index, state_index, features: Sequence[str]) -> None:
        """The reader's hand indices must be the ones the spec was written for."""
        a_feat, s_feat = features
        for side, got in zip(_SIDES, action_index):
            if np.asarray(got).tolist() != self._index[side].tolist():
                raise DataContractError(
                    f"{bucket}: {side}-hand indices in {a_feat} are {np.asarray(got).tolist()}, "
                    f"hand slot spec {self.spec_id} was written for {self._index[side].tolist()}"
                )
        block = (self._features.get(s_feat) or {}).get("hand_block")
        for side, got in zip(_SIDES, state_index):
            got = np.asarray(got).tolist()
            want = list(range(*block[side])) if block else self._index[side].tolist()
            if got != want:
                raise DataContractError(f"{bucket}: {side}-hand indices in {s_feat} are {got}, hand slot spec {self.spec_id} says {want}")


_BOUND = re.compile(r"^(min|max)\(\s*(action|state)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\)$")


def _slot_value_bounds(rule, stream: str, path) -> Tuple[float, float]:
    """(lower, upper) applied to the stored ``stream`` value of a joint by ``joints[].to_slot_value``.

    Only the forms ``as stored``, ``min(<stream>, c)`` (upper bound c) and ``max(<stream>, c)`` are read; any
    other transform is refused rather than ignored.
    """
    if rule is None:
        return -np.inf, np.inf
    text = str((rule or {}).get(stream, "as stored")).strip()
    if text == "as stored":
        return -np.inf, np.inf
    m = _BOUND.match(text)
    if m is None or m.group(2) != stream:
        raise DataContractError(f"{path}: to_slot_value {text!r} for {stream} is not 'as stored', min(...) or max(...)")
    c = float(m.group(3))
    return (-np.inf, c) if m.group(1) == "min" else (c, np.inf)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def _load(path_str: str) -> HandSlotSpec:
    path = Path(path_str)
    if path.is_dir():
        path = path / SPEC_FILE
    if not path.is_file():
        raise FileNotFoundError(f"hand slot spec not found: {path}")
    digest = _sha256(path)
    sums = path.parent / "SHA256SUMS"
    if sums.is_file():  # published folders carry their checksums; a changed spec is refused
        recorded = {line.split()[1].lstrip("./"): line.split()[0] for line in sums.read_text().splitlines() if line.strip()}
        if recorded.get(path.name) != digest:
            raise DataContractError(f"{path}: sha256 {digest} does not match {sums}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise DataContractError(f"{path}: not a mapping")
    return HandSlotSpec(path, raw, digest)


def load_hand_slot_spec(path) -> HandSlotSpec:
    """Parse one spec (a version directory or the yaml file); cached per path."""
    return _load(str(path))


def resolve_hand_slot_layout(
    specs,
    *,
    root=None,
    bucket: str,
    robot_type: Optional[str],
    k_left: int,
    k_right: int,
    action_index,
    state_index,
    features: Sequence[str],
) -> Optional[HandSlotLayout]:
    """Layout of one dexterous-hand bucket under the configured specs.

    ``specs`` None / empty -> None (the reader keeps its order-aligned layout).  Otherwise the
    single spec that covers ``bucket``; if none does, :func:`unverified_layout` (hands masked).
    Entries are spec version directories (or yaml files); relative ones are taken under ``root``
    (the ``hand_slots`` directory of the dataset).
    """
    if not specs:
        return None
    if isinstance(specs, (str, Path)):
        specs = [specs]
    paths = []
    for entry in specs:
        path = Path(str(entry))
        if not path.is_absolute():
            if root is None:
                raise ValueError(f"hand slot spec {str(entry)!r} is relative; set hand_slot_spec_root")
            path = Path(str(root)) / path
        paths.append(path)
    spec = select_hand_slot_spec([load_hand_slot_spec(p) for p in paths], bucket)
    if spec is None:
        logger.warning("%s: no configured hand slot spec covers this dexterous-hand bucket; its hand dimensions are masked", bucket)
        return unverified_layout(k_left, k_right)
    if spec.dof != (int(k_left), int(k_right)):
        raise DataContractError(f"{bucket}: hand DOF {(k_left, k_right)} != {spec.dof} in hand slot spec {spec.spec_id}")
    spec.check_indices(bucket, action_index, state_index, features)
    layout = spec.layout(bucket, robot_type)
    if layout.episode_invalid or layout.bounds:
        # The per-bucket readers (AgiBot, RoboCOIN) apply bucket masks only; HandColumns reads the rest.
        raise DataContractError(f"{bucket}: hand slot spec {spec.spec_id} has per-episode masks or value bounds, "
                                "which this reader does not apply (use HandColumns)")
    return layout


def select_hand_slot_spec(specs: Sequence[HandSlotSpec], bucket: str) -> Optional[HandSlotSpec]:
    """The one configured spec that covers ``bucket``; a single spec without coverage covers every bucket."""
    if len(specs) == 1 and not specs[0].coverage_declared:
        return specs[0]
    if any(not s.coverage_declared for s in specs):
        raise DataContractError(f"{bucket}: a hand slot spec without bucket coverage must be the only one configured: "
                                f"{[s.spec_id for s in specs]}")
    hits = [s for s in specs if s.covers(bucket)]
    if len(hits) > 1:
        raise DataContractError(f"{bucket}: covered by more than one hand slot spec: {[s.spec_id for s in hits]}")
    return hits[0] if hits else None


NEXT_STATE = "next_state"


class HandColumns:
    """Hand values of one bucket in slot convention, read from its columns (the phase-2 reader).

    ``streams`` names where each stream comes from::

        {"state": <feature> | {left: <feature>, right: <feature>},
         "action": <feature> | {left: ..., right: ...} | "next_state"}

    ``next_state``: the hand action of a row is the hand state of the next row of the same episode
    (sources that record no hand command); the caller passes the next rows, or the last row of a frame
    has no action.  :meth:`read` returns ``[n, k_left + k_right]`` float32: stored value, bounded by
    ``to_slot_value``, times the sign, NaN where invalid (spec masks, per-episode masks, a
    ``<feature>.valid`` column that is false, non-finite values).
    """

    def __init__(self, spec: HandSlotSpec, layout: HandSlotLayout, streams: dict, info_features: dict):
        self.spec, self.layout = spec, layout
        self.k = dict(zip(_SIDES, spec.dof))
        self.source = {}
        for stream in ("state", "action"):
            src = streams.get(stream)
            if src is None:
                raise DataContractError(f"{spec.spec_id}: hand {stream} source not configured")
            if stream == "action" and src == NEXT_STATE:
                self.source[stream] = NEXT_STATE
                continue
            per_side = {}
            for side in spec.sides:
                feature = src[side] if isinstance(src, dict) else src
                if feature not in info_features:
                    raise DataContractError(f"{spec.spec_id}: feature {feature!r} is not in the bucket")
                shape = list(info_features[feature].get("shape") or [1])
                # shape [-1]: the width varies per episode (HumanoidEveryday); it is taken from the rows that are read
                width = None if any(int(d) < 0 for d in shape) else int(np.prod(shape))
                if width is not None and spec.feature_width(feature) not in (None, width):
                    raise DataContractError(f"{spec.spec_id}: {feature} has width {width}, the spec says {spec.feature_width(feature)}")
                idx = spec.indices(feature, side)
                if width is not None and idx.max() >= width:
                    raise DataContractError(f"{spec.spec_id}: {side}-hand indices {idx.tolist()} exceed {feature} width {width}")
                valid = f"{feature}.valid" if f"{feature}.valid" in info_features else None
                per_side[side] = (feature, width, idx, valid)
            self.source[stream] = per_side

    @property
    def columns(self) -> tuple:
        out = []
        for per_side in self.source.values():
            if per_side == NEXT_STATE:
                continue
            for feature, _, _, valid in per_side.values():
                out += [feature] + ([valid] if valid else [])
        return tuple(dict.fromkeys(out))

    def _stream(self, frame, stream: str, n: int, episodes) -> np.ndarray:
        parts = []
        valid_of = {"action": self.layout.action_valid, "state": self.layout.state_valid}[stream]
        bounds = self.layout.bounds.get(stream)
        for i, side in enumerate(_SIDES):
            if self.k[side] == 0:
                continue
            feature, width, idx, valid = self.source[stream][side]
            rows = _rows(frame[feature], n, width)
            if width is None and self.spec.feature_width(feature) not in (None, rows.shape[1]):
                raise DataContractError(f"{self.spec.spec_id}: {feature} rows have width {rows.shape[1]}, the spec says "
                                        f"{self.spec.feature_width(feature)}")
            x = rows[:, idx].astype(np.float32)
            ok = np.isfinite(x) & valid_of[i][None]
            if valid is not None:
                ok &= _rows(frame[valid], n, 1).astype(bool).reshape(n, -1).all(1, keepdims=True)
            if bounds is not None:
                lo, hi = bounds[side]
                x = np.clip(x, lo, hi)
            if episodes is not None and self.layout.episode_invalid:
                for eps, s, dims, st in self.layout.episode_invalid:
                    if s == side and st == stream:
                        rows = np.isin(np.asarray(episodes)[:n], list(eps))
                        ok[np.ix_(rows, list(dims))] = False
            parts.append(np.where(ok, x * self.layout.signs[i], np.nan))
        return np.concatenate(parts, axis=1) if parts else np.zeros((n, 0), np.float32)

    def read(self, frame, stream: str, n: int, *, episodes=None, next_frame=None, next_episodes=None) -> np.ndarray:
        if stream == "action" and self.source["action"] == NEXT_STATE:
            if next_frame is not None:
                out = self._stream(next_frame, "state", n, next_episodes)
                if episodes is not None and next_episodes is not None:
                    out[np.asarray(episodes)[:n] != np.asarray(next_episodes)[:n]] = np.nan
                return out
            state = self._stream(frame, "state", n, episodes)
            out = np.full_like(state, np.nan)
            out[:-1] = state[1:]
            if episodes is not None:
                e = np.asarray(episodes)[:n]
                out[:-1][e[:-1] != e[1:]] = np.nan
            return out
        return self._stream(frame, stream, n, episodes)

    def describe(self) -> dict:
        src = {st: (v if v == NEXT_STATE else {s: dict(feature=f, indices=i.tolist()) for s, (f, _, i, _) in v.items()})
               for st, v in self.source.items()}
        return {**self.layout.describe(), "sides": list(self.spec.sides), "k": self.k, "source": src}


def _rows(values, n: int, width: Optional[int]) -> np.ndarray:
    """First ``n`` rows of a list / scalar column (pyarrow or pandas) -> ``(n, width)``.

    ``width`` None: every row must have the same length (a variable-width feature read one episode at a time).
    """
    if hasattr(values, "combine_chunks"):
        arr = values.combine_chunks().slice(0, n)
        if str(arr.type).startswith(("list", "fixed_size_list", "large_list")):
            if width is None:
                lengths = np.unique(np.asarray(arr.value_lengths()) if hasattr(arr, "value_lengths") else [arr.type.list_size])
                if len(lengths) != 1:
                    raise DataContractError(f"rows of different widths {lengths.tolist()} in one read")
                width = int(lengths[0])
            return arr.flatten().to_numpy(zero_copy_only=False).reshape(-1, width)
        return arr.to_numpy(zero_copy_only=False).reshape(-1, width or 1)
    vals = [np.atleast_1d(np.asarray(v)) for v in list(values[:n])]
    if not vals:
        return np.zeros((0, width or 0))
    if width is None and len({len(v) for v in vals}) != 1:
        raise DataContractError(f"rows of different widths {sorted({len(v) for v in vals})} in one read")
    return np.stack(vals).reshape(len(vals), width or len(vals[0]))
