"""First-class action contract: how the model's normalized action/proprio space maps to raw robot vectors.

One :class:`ActionContract` describes everything the server needs to turn a model chunk into robot
commands and a robot state into model proprio, independently of the reader that trained it:

* widths and slot maps — ``model_dim`` (e.g. the unified 80-D head), the raw action and raw state
  layouts (``action_raw_dim`` may differ from ``state_raw_dim``) and which model slots each fills;
* normalization — one :class:`NormTable` per direction, 1-D ``[D]`` or step-wise ``[T, D]``, in raw
  space (``normalization_layout="raw"``: gather, then unnormalize) or in model space
  (``unified_80`` / ``unified_80_stepwise``: unnormalize row by row, then gather), with the per-dim
  ``clip`` of training (e.g. ``REL_CLIP = 2`` on the relative pose of ``eef_base_delta``);
* representation — ``absolute`` targets, or ``chunk_relative`` pose blocks expressed against the
  proprio at the start of the chunk (:mod:`touchwam.geometry.se3_chunk`), composed back to absolute on
  the server exactly once, when the chunk is created;
* ``contract_sha`` — a digest of the schema fields AND the numeric tables, exchanged in the wire-v2
  handshake so a client can refuse a server whose statistics changed.

Pure numpy; no reader, torch or model imports.
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence

import numpy as np

from touchwam.geometry import se3_chunk

logger = logging.getLogger(__name__)

SCHEMA = "touchwam.action_contract/1"
MULTI_SCHEMA = "touchwam.action_contracts/1"
CONTRACT_FILENAME = "action_contract.json"
NORM_EPS = 1e-6
NORMALIZE_MODES = ("quantile", "zscore", "minmax", "none")
_MODE_ALIASES = {
    "quantile": "quantile", "q99": "quantile",
    "zscore": "zscore", "z-score": "zscore", "mean_std": "zscore",
    "minmax": "minmax", "min-max": "minmax", "min_max": "minmax",
    "none": "none", "null": "none", "": "none", None: "none",
}
_MODE_FIELDS = {"quantile": ("q01", "q99"), "minmax": ("min", "max"), "zscore": ("mean", "std")}
MODEL_SPACE_LAYOUTS = ("unified_80", "unified_80_stepwise")
LAYOUTS = ("raw", *MODEL_SPACE_LAYOUTS)
OUTPUT_SPACES = ("absolute", "model")
GROUP_KINDS = ("absolute", "relative_pose", "passthrough", "affine")

# Known chunk-relative layouts (raw width and pose block offsets inside the raw vector).
EEF_BASE_DELTA = dict(action_mode="eef_base_delta", raw_dim=68, pose_blocks=(0, 34), pose_frame="base")
BENCH2DEX_PHASE2 = dict(dataset_type="bench2dex_touchwam_phase2", raw_dim=58, pose_blocks=(0, 29), pose_frame="base")


def canonical_normalize_mode(mode) -> str:
    key = mode.strip().lower() if isinstance(mode, str) else mode
    if key not in _MODE_ALIASES:
        raise ValueError(f"unknown normalize_mode {mode!r}; expected one of {sorted(k for k in _MODE_ALIASES if k)}")
    return _MODE_ALIASES[key]


def _f64(value) -> Optional[np.ndarray]:
    return None if value is None else np.array(value, dtype=np.float64, copy=True)


def _frozen(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is not None:
        arr.setflags(write=False)
    return arr


# --------------------------------------------------------------------------- dimension groups


@dataclass(frozen=True)
class DimensionGroup:
    """Semantics of a set of raw action dims.

    ``absolute``: absolute targets.  ``passthrough``: copied as the model emits them (no semantic claim).
    ``relative_pose``: one 9-D pose block at ``pose_block_offset`` (raw), relative to the chunk anchor.
    ``affine``: ``raw = affine_scale * x + affine_offset`` after unnormalization (inverse on the way in).
    """

    name: str
    raw_indices: tuple
    kind: Literal["absolute", "relative_pose", "passthrough", "affine"] = "absolute"
    affine_scale: Optional[tuple] = None
    affine_offset: Optional[tuple] = None
    pose_block_offset: Optional[int] = None

    def __post_init__(self):
        idx = self.raw_indices
        if isinstance(idx, slice):
            if idx.stop is None:
                raise ValueError(f"group {self.name}: slice needs an explicit stop")
            idx = range(*idx.indices(idx.stop))
        object.__setattr__(self, "raw_indices", tuple(int(i) for i in idx))
        if self.kind not in GROUP_KINDS:
            raise ValueError(f"group {self.name}: kind must be one of {GROUP_KINDS}, got {self.kind!r}")
        if not self.raw_indices:
            raise ValueError(f"group {self.name}: no raw indices")
        if self.kind == "relative_pose":
            b = self.pose_block_offset if self.pose_block_offset is not None else self.raw_indices[0]
            object.__setattr__(self, "pose_block_offset", int(b))
            if self.raw_indices != tuple(range(b, b + se3_chunk.POSE_WIDTH)):
                raise ValueError(f"group {self.name}: a relative pose block is the 9 dims at {b}")
        elif self.pose_block_offset is not None:
            raise ValueError(f"group {self.name}: pose_block_offset only applies to relative_pose")
        if self.kind == "affine":
            n = len(self.raw_indices)
            scale = tuple(float(v) for v in np.broadcast_to(np.asarray(
                1.0 if self.affine_scale is None else self.affine_scale, np.float64), (n,)))
            offset = tuple(float(v) for v in np.broadcast_to(np.asarray(
                0.0 if self.affine_offset is None else self.affine_offset, np.float64), (n,)))
            if any(s == 0 or not np.isfinite(s) for s in scale) or not np.isfinite(offset).all():
                raise ValueError(f"group {self.name}: affine scale must be finite and non-zero")
            object.__setattr__(self, "affine_scale", scale)
            object.__setattr__(self, "affine_offset", offset)
        elif self.affine_scale is not None or self.affine_offset is not None:
            raise ValueError(f"group {self.name}: affine_scale/offset only apply to kind='affine'")

    def to_dict(self) -> dict:
        out = {"name": self.name, "raw_indices": list(self.raw_indices), "kind": self.kind}
        if self.kind == "affine":
            out.update(affine_scale=list(self.affine_scale), affine_offset=list(self.affine_offset))
        if self.kind == "relative_pose":
            out["pose_block_offset"] = self.pose_block_offset
        return out

    @classmethod
    def from_dict(cls, d: Mapping) -> "DimensionGroup":
        return cls(name=str(d["name"]), raw_indices=tuple(d["raw_indices"]), kind=d.get("kind", "absolute"),
                   affine_scale=None if d.get("affine_scale") is None else tuple(d["affine_scale"]),
                   affine_offset=None if d.get("affine_offset") is None else tuple(d["affine_offset"]),
                   pose_block_offset=d.get("pose_block_offset"))


def default_groups(raw_dim: int, pose_blocks: Sequence[int] = (), *, relative: bool = False,
                   names: Optional[Sequence[str]] = None) -> tuple:
    """Pose blocks (relative when ``relative``) plus one absolute group per run of the remaining dims."""
    groups, used = [], set()
    for i, b in enumerate(pose_blocks):
        name = names[i] if names else f"pose{i}"
        kind = "relative_pose" if relative else "absolute"
        groups.append(DimensionGroup(name, tuple(range(b, b + 9)), kind,
                                     pose_block_offset=b if relative else None))
        used.update(range(b, b + 9))
    rest = [i for i in range(raw_dim) if i not in used]
    runs, start = [], None
    for k, i in enumerate(rest):
        if start is None:
            start = i
        if k + 1 == len(rest) or rest[k + 1] != i + 1:
            runs.append((start, i + 1))
            start = None
    for j, (a, b) in enumerate(runs):
        groups.append(DimensionGroup(f"dims{j}" if len(runs) > 1 else "dims", tuple(range(a, b)), "absolute"))
    return tuple(sorted(groups, key=lambda g: g.raw_indices[0]))


def eef_base_delta_groups() -> tuple:
    groups = []
    for side, b in (("left", 0), ("right", 34)):
        groups += [DimensionGroup(f"{side}_pose", tuple(range(b, b + 9)), "relative_pose", pose_block_offset=b),
                   DimensionGroup(f"{side}_gripper", (b + 9,), "absolute"),
                   DimensionGroup(f"{side}_hand", tuple(range(b + 10, b + 34)), "absolute")]
    return tuple(groups)


# --------------------------------------------------------------------------- normalization tables


@dataclass(frozen=True, eq=False)
class NormTable:
    """One normalization transform: ``[D]`` or step-wise ``[T, D]`` statistics.

    ``quantile`` / ``minmax``: ``y = clip((x - lo) / max(hi - lo, 1e-6) * 2 - 1, -clip, clip)``
    (``lo, hi`` = ``q01, q99`` / ``min, max``; ``clip`` per dim, default 1).  ``zscore``:
    ``y = (x - mean) / max(std, 1e-6)`` (``clip`` default none).  ``none``: identity.  A step-wise table
    normalizes row ``k`` of a chunk with row ``k`` and refuses chunks longer than ``T``.
    """

    mode: str
    lo: Optional[np.ndarray] = None
    hi: Optional[np.ndarray] = None
    clip: Optional[np.ndarray] = None
    width_hint: Optional[int] = None

    def __post_init__(self):
        mode = canonical_normalize_mode(self.mode)
        object.__setattr__(self, "mode", mode)
        lo, hi, clip = _f64(self.lo), _f64(self.hi), _f64(self.clip)
        if mode == "none":
            if lo is not None or hi is not None:
                raise ValueError("normalize_mode 'none' takes no statistics")
            clip = None
        else:
            if lo is None or hi is None:
                raise ValueError(f"normalize_mode {mode!r} needs both statistics {_MODE_FIELDS[mode]}")
            if lo.shape != hi.shape or lo.ndim not in (1, 2):
                raise ValueError(f"statistics must share a [D] or [T, D] shape, got {lo.shape} and {hi.shape}")
            if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
                raise ValueError("normalization statistics must be finite")
            if clip is None and mode in ("quantile", "minmax"):
                clip = np.ones(lo.shape[-1])
            if clip is not None:
                clip = clip.reshape(-1)
                if clip.shape != (lo.shape[-1],) or not (clip > 0).all():
                    raise ValueError(f"clip must be positive [D={lo.shape[-1]}], got shape {clip.shape}")
        object.__setattr__(self, "lo", _frozen(lo))
        object.__setattr__(self, "hi", _frozen(hi))
        object.__setattr__(self, "clip", _frozen(clip))
        if self.width_hint is not None:
            object.__setattr__(self, "width_hint", int(self.width_hint))

    # ----- shape -----
    @property
    def width(self) -> Optional[int]:
        return self.width_hint if self.lo is None else int(self.lo.shape[-1])

    @property
    def steps(self) -> Optional[int]:
        return int(self.lo.shape[0]) if self.lo is not None and self.lo.ndim == 2 else None

    def _rows(self, x: np.ndarray):
        if x.ndim not in (1, 2):
            raise ValueError(f"expected [D] or [n, D], got shape {x.shape}")
        if self.lo is None:
            return None, None
        if x.shape[-1] != self.lo.shape[-1]:
            raise ValueError(f"vector width {x.shape[-1]} differs from the table width {self.lo.shape[-1]}")
        if self.lo.ndim == 1:
            return self.lo, self.hi
        n = 1 if x.ndim == 1 else x.shape[0]
        if n > self.lo.shape[0]:
            raise ValueError(f"chunk of {n} steps is longer than the {self.lo.shape[0]}-step normalization table")
        if x.ndim == 1:
            return self.lo[0], self.hi[0]
        return self.lo[:n], self.hi[:n]

    def _scale(self, lo, hi):
        if self.mode == "zscore":
            return np.maximum(hi, NORM_EPS)
        return np.maximum(hi - lo, NORM_EPS)

    def normalize(self, x) -> np.ndarray:
        x = np.asarray(x, np.float64)
        lo, hi = self._rows(x)
        if self.mode == "none":
            return x.copy()
        if self.mode == "zscore":
            y = (x - lo) / self._scale(lo, hi)
        else:
            y = (x - lo) / self._scale(lo, hi) * 2.0 - 1.0
        return y if self.clip is None else np.clip(y, -self.clip, self.clip)

    def unnormalize(self, y) -> np.ndarray:
        y = np.asarray(y, np.float64)
        lo, hi = self._rows(y)
        if self.mode == "none":
            return y.copy()
        if self.mode == "zscore":
            return y * self._scale(lo, hi) + lo
        return (y + 1.0) / 2.0 * self._scale(lo, hi) + lo

    # ----- serialization -----
    def to_dict(self) -> dict:
        out: dict = {"mode": self.mode}
        if self.mode != "none":
            a, b = _MODE_FIELDS[self.mode]
            out[a], out[b] = self.lo.tolist(), self.hi.tolist()
        else:
            out["width"] = self.width_hint
        out["clip"] = None if self.clip is None else self.clip.tolist()
        return out

    @classmethod
    def from_dict(cls, d: Mapping) -> "NormTable":
        mode = canonical_normalize_mode(d.get("mode"))
        if mode == "none":
            return cls("none", width_hint=d.get("width"))
        a, b = _MODE_FIELDS[mode]
        return cls(mode, d[a], d[b], d.get("clip"))

    @classmethod
    def from_stats(cls, mode, stats: Optional[Mapping], *, clip=None, width: Optional[int] = None) -> "NormTable":
        mode = canonical_normalize_mode(mode)
        if mode == "none" or stats is None:
            return cls("none", width_hint=width)
        a, b = _MODE_FIELDS[mode]
        missing = [k for k in (a, b) if k not in stats]
        if missing:
            raise KeyError(f"{mode} normalization needs statistics {missing}; the stats block has {sorted(stats)}")
        if clip is None:
            clip = stats.get("clip")
        return cls(mode, stats[a], stats[b], clip)

    def digest_into(self, h) -> None:
        h.update(f"mode={self.mode};".encode())
        for name, arr in (("lo", self.lo), ("hi", self.hi), ("clip", self.clip)):
            if arr is None:
                h.update(f"{name}=None;".encode())
            else:
                h.update(f"{name}{list(arr.shape)};".encode())
                h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
        h.update(f"width={self.width};".encode())


QuantileTable = NormTable  # the quantile tables of eef_base_delta are NormTables in quantile mode


# --------------------------------------------------------------------------- contract


def _as_index_tuple(value) -> tuple:
    return tuple(int(i) for i in np.asarray(value, dtype=np.int64).reshape(-1))


def _as_bool_tuple(value, n: int) -> tuple:
    arr = np.asarray(value, dtype=bool).reshape(-1)
    if arr.shape != (n,):
        raise ValueError(f"expected a {n}-entry mask, got {arr.shape}")
    return tuple(bool(v) for v in arr)


def _mask_from_slots(slots: Sequence[int], n: int) -> tuple:
    m = np.zeros(n, bool)
    m[list(slots)] = True
    return tuple(bool(v) for v in m)


@dataclass(frozen=True, eq=False)
class ActionContract:
    model_dim: int
    action_raw_dim: int
    state_raw_dim: int
    action_slots: tuple
    state_slots: tuple
    action_table: NormTable
    state_table: NormTable
    representation: Literal["absolute", "chunk_relative"] = "absolute"
    anchor: Optional[Literal["chunk_start"]] = None
    pose_blocks: tuple = ()
    anchor_blocks: Optional[tuple] = None
    rotation: Literal["base_left_mul"] = "base_left_mul"
    pose_frame: Literal["base", "flange"] = "base"
    groups: tuple = ()
    horizon: Optional[int] = None
    normalize_mode: str = "none"
    normalization_layout: str = "raw"
    binary_dims: tuple = ()
    statistics_group: Optional[str] = None
    action_active: Optional[tuple] = None
    state_active: Optional[tuple] = None
    state_valid_required: bool = False
    action_mode: Optional[str] = None
    source: Optional[str] = None
    schema: str = SCHEMA

    def __post_init__(self):
        if self.schema != SCHEMA:
            raise ValueError(f"unsupported action contract schema {self.schema!r} (this server reads {SCHEMA})")
        md, ad, sd = int(self.model_dim), int(self.action_raw_dim), int(self.state_raw_dim)
        object.__setattr__(self, "model_dim", md)
        object.__setattr__(self, "action_raw_dim", ad)
        object.__setattr__(self, "state_raw_dim", sd)
        a_slots, s_slots = _as_index_tuple(self.action_slots), _as_index_tuple(self.state_slots)
        object.__setattr__(self, "action_slots", a_slots)
        object.__setattr__(self, "state_slots", s_slots)
        for name, slots, n in (("action", a_slots, ad), ("state", s_slots, sd)):
            if len(slots) != n:
                raise ValueError(f"{name}_slots has {len(slots)} entries for a {n}-D raw {name}")
            if len(set(slots)) != len(slots) or any(not 0 <= s < md for s in slots):
                raise ValueError(f"{name}_slots must be distinct model slots in [0, {md})")
        object.__setattr__(self, "action_active", _as_bool_tuple(
            _mask_from_slots(a_slots, md) if self.action_active is None else self.action_active, md))
        object.__setattr__(self, "state_active", _as_bool_tuple(
            _mask_from_slots(s_slots, md) if self.state_active is None else self.state_active, md))
        if self.normalization_layout not in LAYOUTS:
            raise ValueError(f"normalization_layout must be one of {LAYOUTS}, got {self.normalization_layout!r}")
        mode = canonical_normalize_mode(self.normalize_mode)
        object.__setattr__(self, "normalize_mode", mode)
        for name, table in (("action", self.action_table), ("state", self.state_table)):
            if not isinstance(table, NormTable):
                raise TypeError(f"{name}_table must be a NormTable")
            want = md if self.model_space_tables else (ad if name == "action" else sd)
            if table.width is not None and table.width != want:
                raise ValueError(f"{name} table is {table.width}-D; the {self.normalization_layout} layout needs {want}-D")
        if self.state_table.steps is not None:
            raise ValueError("the state table must be 1-D (one proprio row)")
        if self.representation not in ("absolute", "chunk_relative"):
            raise ValueError(f"representation must be absolute or chunk_relative, got {self.representation!r}")
        if self.pose_frame not in ("base", "flange"):
            raise ValueError(f"pose_frame must be base or flange, got {self.pose_frame!r}")
        se3_chunk._check_rotation(self.rotation)
        blocks = tuple(int(b) for b in self.pose_blocks)
        object.__setattr__(self, "pose_blocks", blocks)
        se3_chunk._blocks(blocks, ad, "action")
        anchor_blocks = blocks if self.anchor_blocks is None else tuple(int(b) for b in self.anchor_blocks)
        object.__setattr__(self, "anchor_blocks", anchor_blocks)
        if len(anchor_blocks) != len(blocks):
            raise ValueError("anchor_blocks must name one state block per pose block")
        se3_chunk._blocks(anchor_blocks, sd, "state")
        if self.representation == "chunk_relative":
            if not blocks:
                raise ValueError("a chunk_relative contract needs pose_blocks")
            if self.anchor != "chunk_start":
                raise ValueError("a chunk_relative contract is anchored at chunk_start")
        elif self.anchor is not None:
            raise ValueError("an absolute contract has no anchor")
        groups = tuple(g if isinstance(g, DimensionGroup) else DimensionGroup.from_dict(g) for g in self.groups)
        if not groups:
            groups = default_groups(ad, blocks, relative=self.representation == "chunk_relative")
        covered = sorted(i for g in groups for i in g.raw_indices)
        if covered != list(range(ad)):
            raise ValueError("dimension groups must cover every raw action dim exactly once")
        rel = tuple(sorted(g.pose_block_offset for g in groups if g.kind == "relative_pose"))
        if self.representation == "chunk_relative" and rel != tuple(sorted(blocks)):
            raise ValueError(f"relative_pose groups {rel} differ from pose_blocks {blocks}")
        if self.representation == "absolute" and rel:
            raise ValueError("an absolute contract cannot hold relative_pose groups")
        object.__setattr__(self, "groups", groups)
        binary = tuple(int(d) for d in self.binary_dims)
        if any(not 0 <= d < ad for d in binary):
            raise ValueError(f"binary_dims {binary} outside the {ad}-D raw action")
        object.__setattr__(self, "binary_dims", binary)
        steps = self.action_table.steps
        horizon = steps if self.horizon is None else int(self.horizon)
        if steps is not None and horizon is not None and horizon > steps:
            raise ValueError(f"horizon {horizon} exceeds the {steps}-step action table")
        object.__setattr__(self, "horizon", horizon)

    # ----- derived -----
    @property
    def model_space_tables(self) -> bool:
        return self.normalization_layout in MODEL_SPACE_LAYOUTS

    @property
    def action_active_mask(self) -> np.ndarray:
        return np.asarray(self.action_active, bool)

    @property
    def state_active_mask(self) -> np.ndarray:
        return np.asarray(self.state_active, bool)

    @property
    def is_relative(self) -> bool:
        return self.representation == "chunk_relative"

    @functools.cached_property
    def contract_sha(self) -> str:
        h = hashlib.sha256()
        # ``source`` only names where the contract was found (a mixture source key); it is not hashed, so the
        # same statistics exported from a snapshot and served from a checkpoint share one digest.
        fields = {k: v for k, v in self._fields().items() if k != "source"}
        h.update(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode())
        for name, table in (("action_table", self.action_table), ("state_table", self.state_table)):
            h.update(f"|{name}|".encode())
            table.digest_into(h)
        return h.hexdigest()

    # ----- state in -----
    def state_validity(self, state_raw, state_valid=None) -> tuple:
        s = np.asarray(state_raw, np.float64).reshape(-1)
        if s.shape != (self.state_raw_dim,):
            raise ValueError(f"state has {s.shape[0]} values; this checkpoint's raw state is {self.state_raw_dim}-D")
        valid = np.isfinite(s)
        if state_valid is not None:
            sv = np.asarray(state_valid, dtype=bool).reshape(-1)
            if sv.shape != s.shape:
                raise ValueError(f"state_valid has {sv.shape[0]} entries for a {s.shape[0]}-D state")
            valid &= sv
        return s, valid

    def anchor_from_state(self, state_raw, state_valid=None) -> np.ndarray:
        """The raw state with invalid entries as NaN (the chunk anchor)."""
        s, valid = self.state_validity(state_raw, state_valid)
        return np.where(valid, s, np.nan)

    def to_model_proprio(self, state_raw, state_valid=None) -> tuple:
        """Raw state ``[S]`` (or ``[1, S]``) -> ``(proprio [model_dim], mask [model_dim])``.

        As training (``_finalize_proprio``): invalid / non-finite values normalize to NaN, are fed as 0 and
        masked; slots the checkpoint never fed proprio through are 0 and masked.
        """
        shape_2d = np.ndim(state_raw) == 2
        s, valid = self.state_validity(state_raw, state_valid)
        s = np.where(valid, s, np.nan)
        if self.model_space_tables:
            scattered = np.full(self.model_dim, np.nan)
            scattered[list(self.state_slots)] = s
            n = self.state_table.normalize(scattered)
        else:
            n_raw = self.state_table.normalize(s)
            n = np.full(self.model_dim, np.nan)
            n[list(self.state_slots)] = n_raw
        mask = np.isfinite(n) & self.state_active_mask
        out = np.where(mask, n, 0.0).astype(np.float32)
        if shape_2d:
            return out[None], mask[None]
        return out, mask

    # ----- actions out -----
    def from_model(self, y_model, anchor_raw=None, *, output_space: str = "absolute") -> tuple:
        """Normalized model chunk ``[H, model_dim]`` -> ``(actions_model, actions_out)`` in raw width.

        ``actions_model`` is unnormalized in the contract's representation (relative pose blocks for a
        ``chunk_relative`` contract); ``actions_out`` is composed against ``anchor_raw`` (the raw state of
        the request that produced the chunk) when ``output_space="absolute"``, else ``actions_model``.
        """
        if output_space not in OUTPUT_SPACES:
            raise ValueError(f"output_space must be one of {OUTPUT_SPACES}, got {output_space!r}")
        y = np.asarray(y_model, np.float64)
        if y.ndim != 2 or y.shape[1] != self.model_dim:
            raise ValueError(f"expected a [H, {self.model_dim}] model chunk, got {y.shape}")
        slots = list(self.action_slots)
        if self.model_space_tables:
            x = self.action_table.unnormalize(y)[:, slots]
        else:
            x = self.action_table.unnormalize(y[:, slots])
        if self.binary_dims:
            pre = y[:, slots]
            for d in self.binary_dims:
                x[:, d] = np.where(pre[:, d] > 0.5, 1.0, -1.0)
        for g in self.groups:
            if g.kind == "affine":
                idx = list(g.raw_indices)
                x[:, idx] = x[:, idx] * np.asarray(g.affine_scale) + np.asarray(g.affine_offset)
        if output_space == "model" or not self.is_relative:
            return x, x
        if anchor_raw is None:
            raise ValueError("a chunk_relative contract composes against the request state; no anchor given")
        anchor = np.asarray(anchor_raw, np.float64).reshape(-1)
        if anchor.shape != (self.state_raw_dim,):
            raise ValueError(f"anchor has {anchor.shape[0]} values; the raw state is {self.state_raw_dim}-D")
        out = se3_chunk.compose(x, anchor, self.pose_blocks, anchor_blocks=self.anchor_blocks, rotation=self.rotation)
        return x, out

    def to_model_actions(self, actions_raw, anchor_raw=None) -> np.ndarray:
        """Raw rows (absolute) ``[d, A]`` -> normalized model rows ``[d, model_dim]`` (rows ``0..d-1`` of a chunk).

        Relative pose blocks are taken against ``anchor_raw``; exact training ``clip``; non-finite values and
        inactive slots are 0.
        """
        x = np.asarray(actions_raw, np.float64)
        if x.ndim == 1:
            x = x[None]
        if x.ndim != 2 or x.shape[1] != self.action_raw_dim:
            raise ValueError(f"expected [d, {self.action_raw_dim}] raw actions, got {np.shape(actions_raw)}")
        if self.is_relative:
            if anchor_raw is None:
                raise ValueError("a chunk_relative contract needs the anchor state to re-express actions")
            anchor = np.asarray(anchor_raw, np.float64).reshape(-1)
            if anchor.shape != (self.state_raw_dim,):
                raise ValueError(f"anchor has {anchor.shape[0]} values; the raw state is {self.state_raw_dim}-D")
            x = se3_chunk.relative(x, anchor, self.pose_blocks, anchor_blocks=self.anchor_blocks,
                                   rotation=self.rotation)
        else:
            x = x.copy()
        for g in self.groups:
            if g.kind == "affine":
                idx = list(g.raw_indices)
                x[:, idx] = (x[:, idx] - np.asarray(g.affine_offset)) / np.asarray(g.affine_scale)
        slots = list(self.action_slots)
        if self.model_space_tables:
            m = np.full((x.shape[0], self.model_dim), np.nan)
            m[:, slots] = x
            n = self.action_table.normalize(m)
            raw_n = n[:, slots]
        else:
            raw_n = self.action_table.normalize(x)
            n = np.full((x.shape[0], self.model_dim), np.nan)
        for d in self.binary_dims:  # legacy binary commands bypass normalization (raw +-1 space)
            raw_n[:, d] = np.where(np.isfinite(x[:, d]), np.where(x[:, d] > 0, 1.0, -1.0), np.nan)
        n[:, slots] = raw_n
        keep = np.isfinite(n) & self.action_active_mask[None]
        return np.where(keep, n, 0.0).astype(np.float32)

    def to_model_prefix(self, abs_raw_prefix, anchor_raw) -> np.ndarray:
        """RTC prefix: the absolute actions still to execute, re-expressed against the new chunk's anchor."""
        return self.to_model_actions(abs_raw_prefix, anchor_raw)

    # ----- serialization -----
    def _fields(self) -> dict:
        return {
            "schema": self.schema, "model_dim": self.model_dim, "action_raw_dim": self.action_raw_dim,
            "state_raw_dim": self.state_raw_dim, "action_slots": list(self.action_slots),
            "state_slots": list(self.state_slots), "action_active": [int(v) for v in self.action_active],
            "state_active": [int(v) for v in self.state_active], "representation": self.representation,
            "anchor": self.anchor, "pose_blocks": list(self.pose_blocks), "anchor_blocks": list(self.anchor_blocks),
            "rotation": self.rotation, "pose_frame": self.pose_frame, "groups": [g.to_dict() for g in self.groups],
            "horizon": self.horizon, "normalize_mode": self.normalize_mode,
            "normalization_layout": self.normalization_layout, "binary_dims": list(self.binary_dims),
            "statistics_group": self.statistics_group, "state_valid_required": bool(self.state_valid_required),
            "action_mode": self.action_mode, "source": self.source,
        }

    def to_dict(self) -> dict:
        out = self._fields()
        out["action_table"] = self.action_table.to_dict()
        out["state_table"] = self.state_table.to_dict()
        out["contract_sha"] = self.contract_sha
        return out

    @classmethod
    def from_dict(cls, d: Mapping) -> "ActionContract":
        d = dict(d)
        sha = d.pop("contract_sha", None)
        contract = cls(
            schema=d.get("schema", SCHEMA), model_dim=d["model_dim"], action_raw_dim=d["action_raw_dim"],
            state_raw_dim=d["state_raw_dim"], action_slots=tuple(d["action_slots"]),
            state_slots=tuple(d["state_slots"]),
            action_table=NormTable.from_dict(d["action_table"]), state_table=NormTable.from_dict(d["state_table"]),
            representation=d.get("representation", "absolute"), anchor=d.get("anchor"),
            pose_blocks=tuple(d.get("pose_blocks") or ()),
            anchor_blocks=None if d.get("anchor_blocks") is None else tuple(d["anchor_blocks"]),
            rotation=d.get("rotation", "base_left_mul"), pose_frame=d.get("pose_frame", "base"),
            groups=tuple(DimensionGroup.from_dict(g) for g in d.get("groups") or ()),
            horizon=d.get("horizon"), normalize_mode=d.get("normalize_mode", "none"),
            normalization_layout=d.get("normalization_layout", "raw"), binary_dims=tuple(d.get("binary_dims") or ()),
            statistics_group=d.get("statistics_group"),
            action_active=None if d.get("action_active") is None else tuple(bool(v) for v in d["action_active"]),
            state_active=None if d.get("state_active") is None else tuple(bool(v) for v in d["state_active"]),
            state_valid_required=bool(d.get("state_valid_required", False)), action_mode=d.get("action_mode"),
            source=d.get("source"),
        )
        if sha is not None and sha != contract.contract_sha:
            raise ValueError(f"action contract digest mismatch: file says {sha}, contents give {contract.contract_sha}")
        return contract

    def save(self, path) -> Path:
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path, *, source: Optional[str] = None) -> "ActionContract":
        payload = json.loads(Path(path).read_text())
        if payload.get("schema") == MULTI_SCHEMA:
            contracts = payload.get("contracts") or {}
            if source is None or source not in contracts:
                raise ValueError(f"{path} holds contracts for {sorted(contracts)}; select one (got {source!r})")
            payload = contracts[source]
        contract = cls.from_dict(payload)
        if source is not None and contract.source is not None and contract.source != source:
            raise ValueError(f"{path} serves source {contract.source!r}; the selected source is {source!r}")
        return contract

    def public_summary(self) -> dict:
        """What the PONG handshake advertises (no tables; the digest binds them)."""
        return {
            "schema": self.schema, "contract_sha": self.contract_sha, "representation": self.representation,
            "anchor": self.anchor, "pose_blocks": list(self.pose_blocks), "anchor_blocks": list(self.anchor_blocks),
            "rotation": self.rotation, "pose_frame": self.pose_frame, "model_dim": self.model_dim,
            "action_raw_dim": self.action_raw_dim, "state_raw_dim": self.state_raw_dim, "horizon": self.horizon,
            "normalize_mode": self.normalize_mode, "normalization_layout": self.normalization_layout,
            "statistics_group": self.statistics_group, "binary_dims": list(self.binary_dims),
            "groups": [{"name": g.name, "kind": g.kind, "raw_indices": list(g.raw_indices)} for g in self.groups],
            "state_valid_required": bool(self.state_valid_required), "output_spaces": list(OUTPUT_SPACES),
            "action_mode": self.action_mode, "source": self.source,
        }


# --------------------------------------------------------------------------- chunk plans


@dataclass(frozen=True, eq=False)
class ChunkPlan:
    """One generated chunk, composed exactly once at creation against the state of its own request."""

    chunk_id: str
    anchor_raw: Optional[np.ndarray]
    actions_model: np.ndarray
    actions_abs: np.ndarray
    created_step: int
    horizon: int
    actions_normalized: Optional[np.ndarray] = None
    contract_sha: Optional[str] = None
    tactile: Optional[dict] = field(default=None, repr=False)

    @classmethod
    def from_result(cls, result: Mapping, *, created_step: int = 0, chunk_id: Optional[str] = None) -> "ChunkPlan":
        actions = result["actions"]
        if hasattr(actions, "detach"):
            actions = actions.detach().cpu().numpy()
        actions_abs = np.asarray(result.get("actions_abs", actions))
        actions_model = result.get("actions_model")
        actions_model = actions_abs if actions_model is None else np.asarray(actions_model)
        normalized = result.get("actions_normalized")
        if len(actions_abs) <= 0:
            raise RuntimeError("Inference result did not contain any actions")
        anchor = result.get("anchor_raw")
        return cls(chunk_id=chunk_id or uuid.uuid4().hex[:16], anchor_raw=None if anchor is None else np.asarray(anchor),
                   actions_model=actions_model, actions_abs=actions_abs, created_step=int(created_step),
                   horizon=int(len(actions_abs)), actions_normalized=None if normalized is None else np.asarray(normalized),
                   contract_sha=result.get("contract_sha"))

    def actions(self, output_space: str = "absolute") -> np.ndarray:
        if output_space not in OUTPUT_SPACES:
            raise ValueError(f"output_space must be one of {OUTPUT_SPACES}, got {output_space!r}")
        return self.actions_abs if output_space == "absolute" else self.actions_model


@dataclass(frozen=True)
class PlanStep:
    """One executed action: the plan it came from and its index in that plan."""

    plan: ChunkPlan
    index: int

    @property
    def action(self) -> np.ndarray:
        return self.plan.actions_abs[self.index]


# --------------------------------------------------------------------------- construction from training config


def _plain(value):
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            try:
                return OmegaConf.to_container(value, resolve=True)
            except Exception:  # unrelated training-only interpolations (e.g. ${now:...})
                return OmegaConf.to_container(value, resolve=False)
    except ImportError:  # pragma: no cover
        pass
    return value


def _clip_vector(stats: Optional[Mapping], meta_clip, width: Optional[int]):
    if stats is not None and stats.get("clip") is not None:
        return stats["clip"]
    if meta_clip is not None and width is not None and len(meta_clip) == width:
        return meta_clip
    return None


def contract_from_config(dl, stats: Optional[Mapping], *, model_dim: Optional[int] = None,
                         horizon: Optional[int] = None, source: Optional[str] = None) -> ActionContract:
    """Build the contract of a checkpoint from its (resolved) dataloader config and ``normalization_stats``.

    Mirrors the deploy normalizer of ``model_loader`` (stats block selection, unify maps, binary dims,
    ``base_proprio``) and adds the representation: ``eef_base_delta`` (68-D, pose blocks ``(0, 34)``),
    Bench2Dex phase-2 ``action_space=relative`` (58-D, ``(0, 29)``) or an explicit
    ``action_representation: chunk_relative`` with ``pose_blocks`` (e.g. a single-arm relative EEF reader).
    """
    from touchwam.data.utils.unify_action import UNIFY_DIM, parse_unify_spec

    dl = _plain(dl) or {}
    stats = None if stats is None else dict(stats)
    mode = canonical_normalize_mode(dl.get("normalize_mode"))
    action_mode = str(dl.get("action_mode") or "joint")
    layout = dl.get("normalization_layout") or "raw"
    if layout not in LAYOUTS:
        raise ValueError(f"unknown normalization_layout {layout!r}")
    unify = bool(dl.get("unify_action", False))
    dataset_type = dl.get("type")

    # --- representation
    representation, pose_blocks, pose_frame, raw_hint, groups = "absolute", (), dl.get("pose_frame") or "base", None, ()
    b2d_blocks_from_map = False
    if action_mode == EEF_BASE_DELTA["action_mode"]:
        representation, pose_blocks, raw_hint = "chunk_relative", EEF_BASE_DELTA["pose_blocks"], EEF_BASE_DELTA["raw_dim"]
        groups = eef_base_delta_groups()
        if dl.get("rotation", "base_left_mul") != "base_left_mul" or dl.get("anchor", "chunk_start") != "chunk_start":
            raise ValueError("eef_base_delta checkpoints use anchor=chunk_start, rotation=base_left_mul")
    elif dataset_type == BENCH2DEX_PHASE2["dataset_type"] and dl.get("action_space") == "relative":
        # Raw layout [L_pose 9, L_hand kL, R_pose 9, R_hand kR]: 58-D with (0, 29) only for Sharpa (20 + 20
        # joints). With a unify map the width and the right pose block come from it (below).
        representation, pose_blocks, raw_hint = "chunk_relative", BENCH2DEX_PHASE2["pose_blocks"], BENCH2DEX_PHASE2["raw_dim"]
        if dl.get("unify_action_map") is not None:
            raw_hint, b2d_blocks_from_map = None, True
    elif dl.get("action_representation") in ("chunk_relative", "relative"):
        representation = "chunk_relative"
        pose_blocks = tuple(int(b) for b in (dl.get("pose_blocks") or ()))
        if not pose_blocks:
            raise ValueError("action_representation=chunk_relative needs dataloader.pose_blocks")
    elif dataset_type == BENCH2DEX_PHASE2["dataset_type"] and dl.get("action_space") not in (None, "absolute"):
        raise ValueError(f"unknown Bench2Dex phase-2 action_space {dl.get('action_space')!r}")

    # --- statistics blocks
    a_stats = s_stats = None
    meta_clip = None
    if mode != "none":
        if stats is None:
            raise ValueError("an active normalize_mode needs normalization statistics")
        a_key = "eef" if layout in MODEL_SPACE_LAYOUTS else action_mode
        if a_key not in stats or not isinstance(stats[a_key], Mapping):
            raise KeyError(f"normalization statistics have no {a_key!r} block (layout {layout}, action_mode "
                           f"{action_mode}); blocks: {sorted(k for k in stats if isinstance(stats[k], Mapping))}")
        a_stats = stats[a_key]
        base_proprio = dl.get("base_proprio", "velocity")
        if base_proprio not in ("velocity", "global_pose"):
            raise ValueError(f"dataloader.base_proprio must be 'velocity' or 'global_pose', got {base_proprio!r}")
        if base_proprio == "global_pose":
            if "eef_base_pose_proprio" not in stats:
                raise KeyError("base_proprio='global_pose' needs an 'eef_base_pose_proprio' statistics block")
            s_stats = stats["eef_base_pose_proprio"]
        else:
            s_stats = stats.get(f"{a_key}_state", a_stats)
        meta = stats.get("bench2dex_phase2") if isinstance(stats.get("bench2dex_phase2"), Mapping) else None
        meta_clip = meta.get("clip") if meta else None
    fields = _MODE_FIELDS.get(mode)
    a_width = None if a_stats is None else int(np.asarray(a_stats[fields[0]]).shape[-1])
    s_width = None if s_stats is None else int(np.asarray(s_stats[fields[0]]).shape[-1])

    # --- slots
    if unify:
        mdim = int(model_dim) if model_dim is not None else UNIFY_DIM
        if layout in MODEL_SPACE_LAYOUTS:
            if a_width is not None and a_width != mdim:
                raise ValueError(f"{layout} statistics are {a_width}-D, the model head is {mdim}-D")
            spec = dl.get("unify_action_map")
            a_slots = (tuple(range(raw_hint)) if raw_hint is not None and spec is None
                       else tuple(parse_unify_spec(spec, mdim)) if spec is not None else tuple(range(mdim)))
            s_spec = dl.get("unify_state_map")
            s_slots = a_slots if s_spec is None else tuple(parse_unify_spec(s_spec, mdim))
        else:
            spec = dl.get("unify_action_map")
            if spec is None:
                if a_width is None:
                    raise ValueError("unify_action without unify_action_map needs statistics to infer the raw width")
                spec = list(range(a_width))
            a_slots = tuple(parse_unify_spec(spec, mdim))
            s_spec = dl.get("unify_state_map")
            s_slots = a_slots if s_spec is None else tuple(parse_unify_spec(s_spec, mdim))
    else:
        width = a_width or (int(model_dim) if model_dim is not None else None)
        if width is None:
            raise ValueError("cannot infer the action width: no statistics and no model action_dim")
        mdim = int(model_dim) if model_dim is not None else width
        if mdim != width:
            raise ValueError(f"model emits {mdim}-D actions but the statistics are {width}-D (no unify map)")
        a_slots = tuple(range(width))
        if s_width is not None and s_width != width:
            raise ValueError(f"state statistics are {s_width}-D and actions {width}-D without a unify map")
        s_slots = a_slots
    if raw_hint is not None and len(a_slots) != raw_hint:
        raise ValueError(f"{action_mode} expects a {raw_hint}-D raw action, the unify map gives {len(a_slots)}")
    if b2d_blocks_from_map:
        # The raw positions of the two wrist poses (unified slots 0-8 and 34-42).
        blocks = []
        for slot in (0, 34):
            if slot not in a_slots:
                raise ValueError(f"Bench2Dex relative unify map has no wrist pose at slot {slot}")
            b = a_slots.index(slot)
            if tuple(a_slots[b:b + 9]) != tuple(range(slot, slot + 9)):
                raise ValueError(f"Bench2Dex relative unify map does not hold the wrist pose {slot}-{slot + 8} in order")
            blocks.append(b)
        pose_blocks = tuple(blocks)

    # --- active masks (unified_valid_slots from phase-2 exports; otherwise the mapped slots)
    valid_slots = dl.get("unified_valid_slots") or {}
    action_active = state_active = None
    if layout in MODEL_SPACE_LAYOUTS and valid_slots:
        if valid_slots.get("eef") is not None:
            action_active = _mask_from_slots([int(i) for i in valid_slots["eef"]], mdim)
        if valid_slots.get("eef_state") is not None:
            state_active = _mask_from_slots([int(i) for i in valid_slots["eef_state"]], mdim)

    a_clip = _clip_vector(a_stats, meta_clip, a_width)
    action_table = NormTable.from_stats(mode, a_stats, clip=a_clip,
                                        width=mdim if layout in MODEL_SPACE_LAYOUTS else len(a_slots))
    state_table = NormTable.from_stats(mode, s_stats, width=mdim if layout in MODEL_SPACE_LAYOUTS else len(s_slots))
    if state_table.steps is not None:  # a step-wise state block: the proprio is row 0
        state_table = NormTable(state_table.mode, state_table.lo[0], state_table.hi[0], state_table.clip)
    return ActionContract(
        model_dim=mdim, action_raw_dim=len(a_slots), state_raw_dim=len(s_slots), action_slots=a_slots,
        state_slots=s_slots, action_table=action_table, state_table=state_table, representation=representation,
        anchor="chunk_start" if representation == "chunk_relative" else None, pose_blocks=pose_blocks,
        pose_frame=pose_frame, groups=groups, horizon=horizon, normalize_mode=mode, normalization_layout=layout,
        binary_dims=tuple(int(d) for d in (dl.get("binary_action_dims") or ())),
        statistics_group=dl.get("statistics_group"), action_active=action_active, state_active=state_active,
        state_valid_required=bool(dl.get("state_valid_required", False)), action_mode=action_mode, source=source,
    )


def load_normalization_stats(path) -> dict:
    from touchwam.data.utils.stats_io import load_stats_dict

    return load_stats_dict(path)


__all__ = [
    "SCHEMA", "CONTRACT_FILENAME", "ActionContract", "ChunkPlan", "DimensionGroup", "NormTable", "PlanStep",
    "QuantileTable", "canonical_normalize_mode", "contract_from_config", "default_groups", "eef_base_delta_groups",
    "load_normalization_stats",
]
