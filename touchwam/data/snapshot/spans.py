"""Span policy: sidecar facts -> legal ``[start, end)`` frame spans of one episode.

The policy is part of a snapshot (it decides which frames training may read),
so it is recorded in SNAPSHOT.json and cannot change at training time.

Defaults (defaults):
  * only ``ok`` episodes (QC passed); no numeric QC, QC FAIL (motion spike),
    undelivered and misaligned episodes are dropped;
  * head/tail static frames are trimmed with no margin where the boundary was
    CHECKED; UNASSESSABLE / not-applicable boundaries are kept untrimmed;
  * interior static intervals (>= 2 s) are kept (``middle_static: keep``);
    ``split`` cuts them out and turns the episode into several spans.
"""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd

DEFAULT_SPAN_POLICY = {
    "allowed_status": ["ok"],
    "trim_head_static": True,
    "trim_tail_static": True,
    "head_keep_seconds": 0.0,
    "tail_keep_seconds": 0.0,
    "middle_static": "keep",
    "middle_static_min_seconds": 2.0,
}


def plain(value):
    """OmegaConf containers -> plain Python (other values unchanged)."""
    try:
        from omegaconf import OmegaConf
    except ImportError:  # pragma: no cover
        return value
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def resolve_span_policy(spec=None) -> dict:
    spec = dict(plain(spec) or {})
    unknown = set(spec) - set(DEFAULT_SPAN_POLICY)
    if unknown:
        raise ValueError(f"span_policy: unknown keys {sorted(unknown)}")
    policy = {**DEFAULT_SPAN_POLICY, **spec}
    if policy["middle_static"] not in ("keep", "split"):
        raise ValueError("span_policy.middle_static must be keep or split")
    if min(policy["head_keep_seconds"], policy["tail_keep_seconds"], policy["middle_static_min_seconds"]) < 0:
        raise ValueError("span_policy seconds must be >= 0")
    policy["allowed_status"] = sorted(str(s) for s in policy["allowed_status"])
    policy["head_keep_seconds"] = float(policy["head_keep_seconds"])
    policy["tail_keep_seconds"] = float(policy["tail_keep_seconds"])
    policy["middle_static_min_seconds"] = float(policy["middle_static_min_seconds"])
    return policy


def _record_range(ep, length: int) -> Tuple[int, int]:
    """Episode frames covered by the delivered record ([0, length) for whole-episode records)."""
    try:
        s, e = ep["record_start_frame"], ep["record_end_frame"]
    except (KeyError, IndexError):
        return 0, length
    if s is None or e is None or pd.isna(s) or pd.isna(e) or int(s) < 0:
        return 0, length
    return max(0, int(s)), min(length, int(e))


def episode_spans(ep, intervals: pd.DataFrame, policy: dict, fps: float) -> Tuple[List[Tuple[int, int]], str]:
    """Legal spans of one sidecar episode row and the reason when there are none.

    ``ep`` carries length, status, head/tail_status, motion_start_frame and
    motion_end_frame; ``intervals`` holds this episode's interval rows.  When the
    sidecar records the delivered clip (``record_start_frame`` / ``record_end_frame``,
    v2+ sidecars), frames outside it carry no annotation and are
    never legal; older sidecars have whole-episode records only.
    """
    if ep["status"] not in policy["allowed_status"]:
        return [], str(ep["status"])
    length = int(ep["length"])
    rec_start, rec_end = _record_range(ep, length)
    start, end = rec_start, rec_end
    if policy["trim_head_static"] and ep["head_status"] == "CHECKED" and int(ep["motion_start_frame"]) > 0:
        start = max(rec_start, int(ep["motion_start_frame"]) - int(round(policy["head_keep_seconds"] * fps)))
    if policy["trim_tail_static"] and ep["tail_status"] == "CHECKED" and 0 <= int(ep["motion_end_frame"]) < length:
        end = min(rec_end, int(ep["motion_end_frame"]) + int(round(policy["tail_keep_seconds"] * fps)))
    if end <= start:
        return [], "empty_after_boundary_trim"
    spans = [(start, end)]
    if policy["middle_static"] == "split" and len(intervals):
        min_frames = policy["middle_static_min_seconds"] * fps
        cuts = sorted((int(r.start_frame), int(r.end_frame)) for r in intervals.itertuples()
                      if r.kind == "middle_static" and r.end_frame - r.start_frame >= min_frames - 1e-6)
        out = []
        for s, e in spans:
            cur = s
            for cs, ce in cuts:
                if ce <= cur or cs >= e:
                    continue
                if cs > cur:
                    out.append((cur, cs))
                cur = max(cur, ce)
            if cur < e:
                out.append((cur, e))
        spans = out
        if not spans:
            return [], "empty_after_middle_split"
    return spans, "ok"
