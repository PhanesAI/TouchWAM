"""Pickle-free JSON I/O for action/state normalization statistics.

Publicly distributed checkpoints and datasets store normalization statistics as
plain UTF-8 JSON (``normalization_stats.json``) rather than pickled ``.npy``
object arrays.  This module provides canonical serialization/deserialization
and prefers ``.json`` while keeping optional read compatibility with local
``.npy`` artifacts produced by older training runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

NORMALIZATION_STATS_JSON = "normalization_stats.json"
NORMALIZATION_STATS_NPY = "normalization_stats.npy"
NORMALIZATION_STATS_CANDIDATES = (NORMALIZATION_STATS_JSON, NORMALIZATION_STATS_NPY)

_STAT_ARRAY_KEYS = frozenset({
    "q01",
    "q99",
    "p01",
    "p99",
    "min",
    "max",
    "mean",
    "std",
    "lo",
    "hi",
    "median",
    "scale",
    "offset",
})


def _is_numeric_nested_list(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    first = value[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return True
    if isinstance(first, list):
        return _is_numeric_nested_list(first)
    return False


def to_jsonable_stats(obj: Any) -> Any:
    """Recursively convert numpy arrays/scalars in a stats payload to plain JSON types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable_stats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable_stats(v) for v in obj]
    return obj


def from_jsonable_stats(obj: Any) -> Any:
    """Restore numeric stat array fields from a parsed JSON stats payload to float32 ndarrays."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _STAT_ARRAY_KEYS and _is_numeric_nested_list(v):
                out[k] = np.asarray(v, dtype=np.float32)
            elif isinstance(v, dict):
                out[k] = from_jsonable_stats(v)
            else:
                out[k] = v
        return out
    return obj


def resolve_normalization_stats_path(directory: str | os.PathLike[str]) -> Path | None:
    """Return ``normalization_stats.json`` if present in *directory*, else ``.npy``, else None."""
    base = Path(directory)
    for name in NORMALIZATION_STATS_CANDIDATES:
        candidate = base / name
        if candidate.is_file():
            return candidate
    return None


def resolve_stats_file(path: str | os.PathLike[str]) -> Path:
    """Resolve a stats file path, transparently checking sibling ``.json`` when ``.npy`` is absent."""
    p = Path(path)
    if p.is_file():
        return p
    if p.suffix == ".npy":
        alt = p.with_suffix(".json")
        if alt.is_file():
            return alt
    elif p.suffix == ".json":
        alt = p.with_suffix(".npy")
        if alt.is_file():
            return alt
    return p


def load_stats_dict(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a normalization stats dict from ``.json`` (preferred) or legacy ``.npy``."""
    resolved = resolve_stats_file(path)
    if resolved.suffix.lower() == ".json":
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object in {resolved}, got {type(payload).__name__}")
        return from_jsonable_stats(payload)
    raw = np.load(resolved, allow_pickle=True)
    return raw.item() if getattr(raw, "shape", None) == () else dict(raw)


def save_stats_dict(path: str | os.PathLike[str], payload: dict[str, Any]) -> Path:
    """Atomically write a normalization stats dict as JSON (default for ``.json``) or ``.npy``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        if dst.suffix.lower() == ".json":
            tmp.write_text(json.dumps(to_jsonable_stats(payload), indent=2) + "\n", encoding="utf-8")
        else:
            with open(tmp, "wb") as fh:
                np.save(fh, payload, allow_pickle=True)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


__all__ = [
    "NORMALIZATION_STATS_JSON",
    "NORMALIZATION_STATS_NPY",
    "NORMALIZATION_STATS_CANDIDATES",
    "to_jsonable_stats",
    "from_jsonable_stats",
    "resolve_normalization_stats_path",
    "resolve_stats_file",
    "load_stats_dict",
    "save_stats_dict",
]
