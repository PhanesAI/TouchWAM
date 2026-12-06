"""Per-window instruction choice over an episode's task and subtask labels.

A policy sees the labels of the window's episode and the window's supervised
frame range ``[start, end)`` (episode frames; ``end`` is exclusive and already
truncated at the end of the legal span).  It returns one text id.

Built-in policy ``hierarchical_v1``:

* ``inside``   -- the window lies inside one subtask segment:
  ``{task: p, subtask: q}``.
* ``crossing`` -- the window overlaps several segments, or one segment plus an
  unlabeled gap: ``{task: p, current: q, next: r}`` where ``current`` is the
  segment holding the decision frame ``start + decision_offset`` (or the first
  overlapped segment when that frame is in a gap) and ``next`` the overlapped
  segment after it.  ``crossing_mode: by_overlap`` instead splits the non-task
  mass over every overlapped segment in proportion to its overlap.
  ``crossing_mode: concat`` gives the window the task text or the time-ordered
  concatenation of every segment it overlaps: ``{task: p, concat: q}``.  A
  segment counts when it overlaps the window by at least
  ``max(1, min_overlap_frames)`` frames; a window left with one segment is an
  ``inside`` window, with none an ``uncovered`` one.  The concatenated texts
  are frozen in the snapshot (``labels.parquet`` ``cat_key`` / ``cat_text``,
  built by scripts/data/derive_snapshot.py --concat-crossing for every
  threshold up to the source's ``prompt_concat.max_min_overlap_frames``).
* ``uncovered`` -- no subtask overlaps the window: the task text.

Missing candidates (no ``next`` segment, no task text) drop out and the
remaining weights are renormalized.  The probabilities are training-time
choices: they are not part of the data snapshot and can change between runs.
Every text a policy can return is a snapshot text, so the offline text cache
covers any setting.

``PromptChoice.supervise_until`` is reserved for a future mode that stops
supervision at the end of the chosen subtask; no built-in policy sets it and
the readers do not consume it yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

PROMPT_POLICIES: Dict[str, Callable[..., "PromptPolicy"]] = {}


def register_prompt_policy(name: str):
    def wrap(cls):
        PROMPT_POLICIES[name] = cls
        return cls
    return wrap


@dataclass(frozen=True)
class EpisodeLabels:
    """Labels of one episode. Segment arrays are sorted by start frame."""

    task: int  # text id, -1 when the episode has no task text
    starts: np.ndarray  # int64 episode frames
    ends: np.ndarray  # int64, exclusive
    texts: np.ndarray  # int64 text ids
    # crossing_mode concat: sorted concat_key() of segment sets -> text id of their concatenation
    cat_keys: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    cat_texts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


CONCAT_JOIN = "sentence_v1"
_KEY_BITS = 33  # a set spans at most 33 consecutive segments (one per frame of a 33-frame window)


def concat_key(indices) -> int:
    """Key of an increasing set of segment indices: first index and a bit mask relative to it."""
    first = int(indices[0])
    mask = 0
    for i in indices:
        off = int(i) - first
        if off >= _KEY_BITS:
            raise ValueError(f"segment set {list(indices)} spans more than {_KEY_BITS} segments")
        mask |= 1 << off
    if first >= 1 << (63 - _KEY_BITS):
        raise ValueError(f"segment index {first} too large for a concat key")
    return (first << _KEY_BITS) | mask


def _sentence(text: str) -> str:
    t = " ".join(str(text).split())
    if not t:
        return t
    t = t[0].upper() + t[1:]
    return t if t[-1] in ".!?" else t + "."


def join_texts(texts) -> str:
    """Concatenated instruction (``sentence_v1``): each text as a sentence, consecutive repeats once."""
    out = []
    for t in texts:
        s = _sentence(t)
        if s and (not out or out[-1].lower() != s.lower()):
            out.append(s)
    return " ".join(out)


def counted_segments(labels: EpisodeLabels, start: int, end: int, min_overlap_frames: int) -> np.ndarray:
    """Indices of the segments overlapping ``[start, end)`` by at least ``max(1, min_overlap_frames)`` frames."""
    hit = np.nonzero((labels.starts < end) & (labels.ends > start))[0]
    if len(hit) == 0 or min_overlap_frames <= 1:
        return hit
    overlap = np.minimum(labels.ends[hit], end) - np.maximum(labels.starts[hit], start)
    return hit[overlap >= min_overlap_frames]


@dataclass(frozen=True)
class PromptChoice:
    text_id: int
    level: str  # "task" | "subtask" | "concat"
    segment: int = -1  # index into the episode's segments, -1 for the task
    supervise_until: Optional[int] = None  # reserved, see module docstring


class PromptPolicy:
    def choose(self, labels: EpisodeLabels, start: int, end: int, rng: np.random.Generator) -> PromptChoice:
        raise NotImplementedError

    def describe(self) -> dict:
        raise NotImplementedError


def _probabilities(spec, keys, what):
    spec = dict(spec or {})
    unknown = set(spec) - set(keys)
    if unknown:
        raise ValueError(f"prompt_policy.{what}: unknown keys {sorted(unknown)}; allowed {list(keys)}")
    values = {k: float(spec.get(k, 0.0)) for k in keys}
    if any(v < 0 or not np.isfinite(v) for v in values.values()) or sum(values.values()) <= 0:
        raise ValueError(f"prompt_policy.{what} needs non-negative weights with a positive sum, got {spec}")
    return values


@register_prompt_policy("hierarchical_v1")
class HierarchicalPromptPolicy(PromptPolicy):
    CROSSING = {"current_next": (("task", "current", "next"), {"task": 0.3, "current": 0.35, "next": 0.35}),
                "by_overlap": (("task", "subtask"), {"task": 0.3, "subtask": 0.7}),
                "concat": (("task", "concat"), {"task": 0.3, "concat": 0.7})}

    def __init__(self, inside=None, crossing=None, uncovered: str = "task", decision_offset: int = 0,
                 crossing_mode: str = "current_next", min_overlap_frames: int = 0):
        self.inside = _probabilities(inside or {"task": 0.3, "subtask": 0.7}, ("task", "subtask"), "inside")
        if crossing_mode not in self.CROSSING:
            raise ValueError(f"prompt_policy.crossing_mode must be one of {sorted(self.CROSSING)}, got {crossing_mode!r}")
        self.crossing_mode = crossing_mode
        keys, default = self.CROSSING[crossing_mode]
        self.crossing = _probabilities(crossing or default, keys, "crossing")
        self.min_overlap_frames = int(min_overlap_frames)
        if self.min_overlap_frames < 0:
            raise ValueError("prompt_policy.min_overlap_frames must be >= 0")
        if self.min_overlap_frames and crossing_mode != "concat":
            raise ValueError("prompt_policy.min_overlap_frames applies to crossing_mode: concat only")
        if uncovered != "task":
            raise ValueError("prompt_policy.uncovered supports only 'task'")
        self.decision_offset = int(decision_offset)
        if self.decision_offset < 0:
            raise ValueError("prompt_policy.decision_offset must be >= 0")

    def describe(self) -> dict:
        out = {"type": "hierarchical_v1", "inside": self.inside, "crossing": self.crossing,
               "crossing_mode": self.crossing_mode, "uncovered": "task", "decision_offset": self.decision_offset}
        if self.crossing_mode == "concat":
            out["min_overlap_frames"] = self.min_overlap_frames
        return out

    @property
    def needs_concat_texts(self) -> bool:
        return self.crossing_mode == "concat"

    @staticmethod
    def _pick(candidates, rng):
        candidates = [(w, c) for w, c in candidates if w > 0 and c is not None and c.text_id >= 0]
        if not candidates:
            raise ValueError("no prompt candidate for this window (episode has neither task nor subtask text)")
        if len(candidates) == 1:
            return candidates[0][1]
        weights = np.asarray([w for w, _ in candidates], dtype=np.float64)
        return candidates[int(rng.choice(len(candidates), p=weights / weights.sum()))][1]

    def choose(self, labels: EpisodeLabels, start: int, end: int, rng: np.random.Generator) -> PromptChoice:
        if end <= start:
            raise ValueError(f"empty window [{start}, {end})")
        task = PromptChoice(labels.task, "task") if labels.task >= 0 else None
        if self.crossing_mode == "concat":
            return self._choose_concat(labels, start, end, task, rng)
        hit = np.nonzero((labels.starts < end) & (labels.ends > start))[0]
        if len(hit) == 0:
            return self._pick([(1.0, task)], rng)
        seg = lambda i: PromptChoice(int(labels.texts[i]), "subtask", int(i))  # noqa: E731
        if len(hit) == 1 and labels.starts[hit[0]] <= start and labels.ends[hit[0]] >= end:
            return self._pick([(self.inside["task"], task), (self.inside["subtask"], seg(hit[0]))], rng)
        if self.crossing_mode == "by_overlap":
            overlap = np.minimum(labels.ends[hit], end) - np.maximum(labels.starts[hit], start)
            share = self.crossing["subtask"] * overlap / overlap.sum()
            return self._pick([(self.crossing["task"], task)] + [(float(w), seg(i)) for w, i in zip(share, hit)], rng)
        decision = min(start + self.decision_offset, end - 1)
        holding = [i for i in hit if labels.starts[i] <= decision < labels.ends[i]]
        current = holding[0] if holding else int(hit[0])
        later = [i for i in hit if i > current]
        nxt = seg(later[0]) if later else None
        return self._pick([(self.crossing["task"], task), (self.crossing["current"], seg(current)),
                           (self.crossing["next"], nxt)], rng)


    def _choose_concat(self, labels, start, end, task, rng):
        seg = lambda i: PromptChoice(int(labels.texts[i]), "subtask", int(i))  # noqa: E731
        kept = counted_segments(labels, start, end, self.min_overlap_frames)
        if len(kept) == 0:
            if task is None:  # only thin edges of segments: fall back to the most overlapped one
                hit = np.nonzero((labels.starts < end) & (labels.ends > start))[0]
                if len(hit) == 0:
                    return self._pick([(1.0, task)], rng)
                overlap = np.minimum(labels.ends[hit], end) - np.maximum(labels.starts[hit], start)
                return seg(int(hit[int(np.argmax(overlap))]))
            return task
        if len(kept) == 1:
            return self._pick([(self.inside["task"], task), (self.inside["subtask"], seg(int(kept[0])))], rng)
        key = concat_key(kept)
        j = int(np.searchsorted(labels.cat_keys, key))
        if j >= len(labels.cat_keys) or labels.cat_keys[j] != key:
            raise KeyError(f"no concatenated text for segments {kept.tolist()} of window [{start}, {end}); "
                           "the snapshot was not built for this min_overlap_frames")
        concat = PromptChoice(int(labels.cat_texts[j]), "concat", int(kept[0]))
        return self._pick([(self.crossing["task"], task), (self.crossing["concat"], concat)], rng)


def build_prompt_policy(spec) -> PromptPolicy:
    """Build a policy from a config mapping ``{type: <name>, ...kwargs}``."""
    if spec is None:
        spec = {}
    spec = {k: (dict(v) if hasattr(v, "items") else v) for k, v in dict(spec).items()}
    name = spec.pop("type", "hierarchical_v1")
    if name not in PROMPT_POLICIES:
        raise ValueError(f"unknown prompt policy {name!r}; registered: {sorted(PROMPT_POLICIES)}")
    return PROMPT_POLICIES[name](**spec)


def window_rng(seed: int, epoch: int, stream: int, index: int) -> np.random.Generator:
    """Per-window generator: same (seed, epoch, source, index) -> same choice on any worker or resume."""
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, int(epoch), int(stream) & 0xFFFFFFFF, int(index)])
