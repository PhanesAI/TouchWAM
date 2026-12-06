"""Convenience loader for published TouchWAM dataset releases.

Every published dataset directory follows the layout::

    TouchWAM-<Name>/
      core/                       LeRobot v3 or v2.x buckets
      annotations/SNAPSHOT.json   (or one sub-directory per snapshot; the eef_base_delta one is the default)
      specs/hand_slots/...        optional dexterous hand slot specifications

:func:`published_dataset_config` derives the exact ``build_dataset`` configuration from
``SNAPSHOT.json`` (including camera candidates, hand-slot specs, and zero-preprocessing inline
tactile stores when tactile modality is required), and :func:`load_published_dataset` instantiates
the ready-to-iterate dataset.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

READER_TO_DATASET_TYPE = {
    "EefBaseDeltaDataset": "snapshot_eef_base_delta",
    "Phase2EefDataset": "snapshot_phase2",
    "RWRLEefDataset": "rwrl_eef",
    "SnapshotAgiBotWorldDataset": "snapshot_agibotworld",
    "SnapshotRoboCOINDataset": "snapshot_robocoin",
    "SnapshotInternDataA1Dataset": "snapshot_interndata_a1",
    "SnapshotDroidDataset": "snapshot_droid",
}


def _resolve_snapshot_dir(dataset_root: Path, snapshot: Optional[str | Path]) -> Path:
    if snapshot is not None:
        cand = Path(snapshot)
        if not cand.is_absolute():
            for base in (dataset_root / "annotations", dataset_root):
                if (base / cand / "SNAPSHOT.json").is_file():
                    return base / cand
        if (cand / "SNAPSHOT.json").is_file():
            return cand
        raise FileNotFoundError(f"No SNAPSHOT.json found for snapshot={snapshot!r} under {dataset_root}")

    ann = dataset_root / "annotations"
    if (ann / "SNAPSHOT.json").is_file():
        return ann
    if (ann / "phase2" / "SNAPSHOT.json").is_file():
        return ann / "phase2"
    nested = sorted(p.parent for p in ann.glob("*/SNAPSHOT.json") if p.is_file())
    if len(nested) == 1:
        return nested[0]
    if nested:
        names = [str(p.relative_to(ann)) for p in nested]
        raise ValueError(f"{dataset_root}: multiple snapshots found ({names}); pass snapshot=...")
    raise FileNotFoundError(f"No SNAPSHOT.json found under {ann}")


def _infer_cameras_spec(source_meta: dict) -> dict[str, list[str]]:
    brc = source_meta.get("bucket_reader_config") or {}
    tuples = [tuple(v.get("cameras") or ()) for v in brc.values() if v.get("cameras")]
    if not tuples:
        rc_cams = tuple((source_meta.get("reader_config") or {}).get("cameras") or ())
        if rc_cams:
            tuples = [rc_cams]

    head: list[str] = []
    left_wrist: list[str] = []
    right_wrist: list[str] = []

    def add_unique(dst: list[str], cam: str) -> None:
        if cam not in dst:
            dst.append(cam)

    # First pass: 3-camera tuples unambiguously define head / left_wrist / right_wrist.
    for cams in tuples:
        add_unique(head, cams[0])
        if len(cams) >= 3:
            add_unique(left_wrist, cams[1])
            add_unique(right_wrist, cams[2])

    # Second pass: 2-camera tuples place the single wrist camera into right_wrist if it is
    # already known as a right wrist or named with "right" (without "left"), else left_wrist.
    for cams in tuples:
        if len(cams) == 2:
            w = cams[1]
            lower = w.lower()
            if w in right_wrist or ("right" in lower and "left" not in lower):
                add_unique(right_wrist, w)
            else:
                add_unique(left_wrist, w)

    spec: dict[str, list[str]] = {"head": head}
    if left_wrist:
        spec["left_wrist"] = left_wrist
    if right_wrist:
        spec["right_wrist"] = right_wrist
    return spec


def _default_inline_tactile(core_root: Path, source_meta: dict) -> dict[str, Any]:
    from touchwam.tactile.inline_stores import WUJI_COLS
    from touchwam.tactile.sharpa_video_history import KEY as SHARPA_KEY

    buckets = source_meta.get("buckets") or []
    if not buckets:
        raise ValueError("Cannot infer inline tactile store for a snapshot source with no buckets")
    info_path = core_root / buckets[0] / "meta/info.json"
    feats = json.loads(info_path.read_text()).get("features") or {}
    if SHARPA_KEY in feats and feats[SHARPA_KEY].get("dtype") == "video":
        return {
            "store": "sharpa_inline",
            "future_observations": True,
            "future_alignment": "video",
            "future_context": True,
        }
    if all(c in feats for c in WUJI_COLS):
        return {
            "store": "wuji_inline",
            "future_observations": True,
            "future_alignment": "video",
            "future_context": True,
        }
    raise ValueError(
        f"Snapshot requires tactile modality but {info_path} does not match a built-in inline tactile "
        "store; pass tactile={...} explicitly (e.g. from scripts/data/export_tactile.py)."
    )


def published_dataset_config(
    dataset_dir: str | Path,
    *,
    snapshot: Optional[str | Path] = None,
    source: Optional[str] = None,
    tactile: Optional[dict[str, Any]] = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a ``build_dataset`` config dict for a published TouchWAM dataset directory."""
    root = Path(dataset_dir).resolve(strict=True)
    core_root = root / "core"
    if not core_root.is_dir():
        raise FileNotFoundError(f"{root}: missing core/ directory")
    snap_dir = _resolve_snapshot_dir(root, snapshot)
    snap = json.loads((snap_dir / "SNAPSHOT.json").read_text())
    sources = snap.get("sources") or {}
    if source is None:
        if len(sources) != 1:
            raise ValueError(f"{snap_dir}: multiple sources {sorted(sources)}; pass source=...")
        source = next(iter(sources))
    elif source not in sources:
        raise KeyError(f"{snap_dir}: unknown source {source!r}; available: {sorted(sources)}")

    src_meta = sources[source]
    rc = src_meta["reader_config"]
    reader_name = rc["reader"]
    if reader_name not in READER_TO_DATASET_TYPE:
        raise ValueError(f"Unsupported snapshot reader {reader_name!r}")

    cfg: dict[str, Any] = {
        "type": READER_TO_DATASET_TYPE[reader_name],
        "dataset_dir": str(core_root),
        "snapshot_mode": "load",
        "snapshot_dir": str(snap_dir),
        "snapshot_source": source,
        "num_frames": int(rc["num_frames"]),
        "video_stride": int(rc["video_stride"]),
        "window_stride": int(rc["window_stride"]),
        "normalize_mode": rc.get("normalize_mode", "quantile"),
        "unify_action": bool(rc.get("unify", True)),
    }

    if reader_name == "EefBaseDeltaDataset":
        cfg["cameras"] = _infer_cameras_spec(src_meta)
        cfg["modality"] = rc["modality"]
        cfg["gripper"] = bool(rc.get("gripper", True))
        cfg["state"] = bool(rc.get("state", True))
        cfg["require_end_effector"] = bool(rc.get("require_end_effector", True))
        if rc.get("hand_slots"):
            cfg["hand_slots"] = [
                {
                    "spec": hs["spec"],
                    "features": hs["features"],
                    **({"buckets": hs["buckets"]} if hs.get("buckets") is not None else {}),
                }
                for hs in rc["hand_slots"]
            ]
        if "tactile" in str(rc.get("modality", "")):
            cfg["tactile"] = dict(tactile) if tactile is not None else _default_inline_tactile(core_root, src_meta)
        elif tactile is not None:
            cfg["tactile"] = dict(tactile)
    elif tactile is not None:
        cfg["tactile"] = dict(tactile)

    cfg.update(overrides)
    return cfg


def load_published_dataset(
    dataset_dir: str | Path,
    *,
    split: str = "train",
    snapshot: Optional[str | Path] = None,
    source: Optional[str] = None,
    tactile: Optional[dict[str, Any]] = None,
    **overrides: Any,
):
    """Load any published TouchWAM dataset directory via ``build_dataset``."""
    from touchwam.data.registry import build_dataset

    cfg = published_dataset_config(dataset_dir, snapshot=snapshot, source=source, tactile=tactile, **overrides)
    return build_dataset(cfg, split=split)


class PublishedSnapshotDataset:
    """Config-driven wrapper registered as ``type: published_snapshot``.

    Allows Hydra training configs (e.g. ``configs/dataloader/touchwam_pretrain_example.yaml``)
    to point ``dataloader.dataset_dir`` directly at any published ``TouchWAM-<Name>/`` directory.
    """

    @classmethod
    def from_config(cls, config, split: str = "train"):
        from omegaconf import OmegaConf

        raw = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else dict(config)
        dataset_dir = raw.pop("dataset_dir", None)
        if not dataset_dir:
            raise ValueError("published_snapshot dataloader requires dataset_dir")
        raw.pop("type", None)
        raw.pop("weight", None)
        snapshot = raw.pop("snapshot", None)
        source = raw.pop("source", None)
        tactile = raw.pop("tactile", None)
        overrides = {k: v for k, v in raw.items() if v is not None}
        return load_published_dataset(
            dataset_dir,
            split=split,
            snapshot=snapshot,
            source=source,
            tactile=tactile,
            **overrides,
        )
