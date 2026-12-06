"""Episode selection applied when a snapshot is built (hour budgets, sampling rules).

A selection is ``{type: <name>, ...kwargs}`` on a source.  It receives one row
per candidate episode (after the span policy) and returns a boolean keep mask;
whole episodes are kept or dropped, never single spans.  Columns:

    bucket, episode_index, length, fps, legal_frames, spans, task_text

``legal_frames / fps / 3600`` is the episode's legal hours.  The result and its
spec are recorded in the snapshot, so a selection is fixed per snapshot.
Register new rules with :func:`register_selection`; the only built-in rule is
``all``.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

SELECTIONS: Dict[str, Callable[..., np.ndarray]] = {}


def register_selection(name: str):
    def wrap(fn):
        SELECTIONS[name] = fn
        return fn
    return wrap


@register_selection("all")
def select_all(table: pd.DataFrame, *, seed: int) -> np.ndarray:
    return np.ones(len(table), dtype=bool)


def apply_selection(spec, table: pd.DataFrame, *, seed: int) -> np.ndarray:
    spec = dict(spec or {"type": "all"})
    name = spec.pop("type", "all")
    if name not in SELECTIONS:
        raise ValueError(f"unknown selection {name!r}; registered: {sorted(SELECTIONS)}")
    keep = np.asarray(SELECTIONS[name](table, seed=seed, **spec), dtype=bool)
    if keep.shape != (len(table),):
        raise ValueError(f"selection {name!r} returned shape {keep.shape}, expected ({len(table)},)")
    return keep
