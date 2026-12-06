"""Snapshot-backed variants of the native AgiBot, RoboCOIN, InternData-A1 and DROID readers.

Each class is the native reader with :class:`SnapshotReaderMixin` in front, so the
sample contract (cameras, payload assembly, gripper direction, unify map, masks,
window and tail rules, decode, jitter) is the native code. What changes:

* rows / legal spans / language come from the snapshot (annotation sidecar + span policy);
* normalization statistics are computed over the snapshot's legal rows with the rules
  of each reader's native stats script (``snapshot/stats.py``) and turned into the
  training transform by the same assembly as the native ``_load_stats``:

  ==============  ====================================  ==============================
  reader          native script / grouping              blocks, rows
  ==============  ====================================  ==============================
  AgiBot          agibotworld_stats_computation:        per column (ee_base, gripper |
                  one pooled set for every bucket       dex, robot_velocity), action
                                                        and state separate; action
                                                        drops each span's last row
  RoboCOIN        robocoin_stats_computation:           ``eef`` 20-D action + state
                  per robot_type                        rows pooled 1:1; ``hand`` for
                                                        dex buckets
  InternData-A1   interndata_a1_stats_computation:      ``eef`` 20-D action + state
                  per embodiment                        pooled; single-arm right half
                                                        pinned to identity
  DROID           oxe_stats_computation                 ``eef`` 10-D state + action
                                                        pooled; raw std kept
  ==============  ====================================  ==============================

* native trims are off (AgiBot ``use_segment_annotations: false``, RoboCOIN /
  InternData ``trim_csv: null``); the annotation numeric QC replaces them.

Checkpoints export the transforms in the native packaging form
(``normalization_sources_for_config``): RoboCOIN per robot type (native method),
InternData-A1 per embodiment and DROID as ``{"eef": ...}`` with their unify maps, and
AgiBot as one unified 80-D ``{"eef", "eef_state"}`` pair (the packaged AgiBot schema).
"""
from __future__ import annotations

import copy
import logging
from typing import List

import numpy as np

from touchwam.data.agibotworld import (
    _DEX_PER_HAND,
    _MOVE_SRC_DIMS,
    _ROT6D_DIMS_DEX30,
    _STAT_FIELDS,
    AgiBotWorldDataset,
    _action_gripper_to_open_convention,
    _state_gripper_to_open_convention,
)
from touchwam.data.bases import LeRobotV3Reader, MultiLeRobotV3Reader
from touchwam.data.hand_slots import orient_stats
from touchwam.data.interndata_a1 import InternDataA1Dataset, MultiInternDataA1Dataset
from touchwam.data.oxe_droid import OxeDroidDataset
from touchwam.data.robocoin import MultiRobotCOINDataset, RoboCOINDataset, is_robocoin_bucket_excluded
from touchwam.data.snapshot.reader import SnapshotMultiMixin, SnapshotReaderMixin
from touchwam.data.snapshot.stats import not_last_rows
from touchwam.data.utils.eef import ARM10_DIM, EEF_DIM, eef14_to_eef20
from touchwam.data.utils.lerobotv3 import DataContractError
from touchwam.data.utils.normalization import (
    ROT6D_DIMS_ARM10,
    ROT6D_DIMS_EEF20,
    materialize_eef_stats,
    pin_rot6d_identity,
)
from touchwam.data.utils.oxe_schema import droid_euler7_to_arm10, droid_pose6_closedness_to_arm10

logger = logging.getLogger(__name__)

_IDENTITY = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0}


def _modality(buckets) -> str:
    modes = {getattr(b, "training_modality", "video_action") for b in buckets}
    if len(modes) != 1:
        raise DataContractError(f"snapshot source buckets must share one training modality, got {modes}")
    return modes.pop()


def _stack(df, col) -> np.ndarray:
    return np.stack(df[col].values).astype(np.float32)


def _payload(stats) -> dict:
    return {k: np.asarray(stats[k], dtype=np.float32).copy() for k in _STAT_FIELDS}


def _resolved(config, bucket, **extra) -> dict:
    out = copy.deepcopy(dict(config))
    out.update(action_mode="eef", normalize_mode=bucket._normalize_mode, unify_action=bucket._unify, **extra)
    if bucket._unify:
        out["unify_action_map"] = bucket._unify_dst_index.tolist()
        out["unify_state_map"] = bucket._unify_state_dst_index.tolist()
    return out


def _same_payload(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return a.keys() == b.keys() and all(np.array_equal(a[s][k], b[s][k]) for s in a for k in _STAT_FIELDS)


# --------------------------------------------------------------------------- AgiBot


class SnapshotAgiBotWorldDataset(SnapshotReaderMixin, AgiBotWorldDataset):
    SNAPSHOT_EXTRA_KEYS = ("use_segment_annotations", "segment_max_trim_ratio", "enable_action_supervision")

    def __init__(self, dataset_dir, *, use_segment_annotations: bool = False, **kwargs):
        if use_segment_annotations:
            raise ValueError("snapshot AgiBot reads annotation QC spans; set use_segment_annotations: false")
        super().__init__(dataset_dir, use_segment_annotations=False, **kwargs)

    def _snapshot_stats_group(self) -> str:
        return "agibot"  # native stats_g2a.json: one pooled file for every bucket

    def _snapshot_stat_blocks(self, df, lengths):
        """agibotworld_stats_computation._partial_bucket: state = every span row, action = all but the last."""
        act = not_last_rows(lengths)
        out = {"action.ee_base": _stack(df, "action.ee_base")[act],
               "observation.state.ee_base": _stack(df, "observation.state.ee_base")}
        if self._is_dex:
            out["action.dex"] = _stack(df, "action.dex")[act]
            out["observation.state.dex"] = _stack(df, "observation.state.dex")
        else:
            out["action.gripper"] = _action_gripper_to_open_convention(_stack(df, "action.gripper"))[act]
            out["observation.state.gripper"] = _state_gripper_to_open_convention(_stack(df, "observation.state.gripper"))
        if self._action_has_move:
            out["action.robot_velocity"] = _stack(df, "action.robot_velocity")[act]
        if self._proprio_has_move:
            out["observation.state.robot_velocity"] = _stack(df, "observation.state.robot_velocity")
        return out

    def _snapshot_materialize(self, g):
        """Native AgiBotWorldDataset._load_stats assembly (per-stream blocks, rot6d pinned)."""
        if g is None:
            return super()._snapshot_materialize(None)
        hint = f"snapshot {self._snapshot.snapshot_id}/{self._snap_source}/stats.json"

        def mat(key, dim):
            if key not in g:
                raise KeyError(f"AgiBotWorld bucket {self._dataset_id}: '{key}' missing from {hint}")
            return materialize_eef_stats(g[key], self._normalize_mode, dim=dim, strict_minmax=False,
                                         source_hint=f"{hint}: {key}")

        def build(prefix):
            ee = mat(f"{prefix}.ee_base", 18)
            combined = {}
            if self._is_dex and self._unify:
                fing = mat(f"{prefix}.dex", 2 * _DEX_PER_HAND)
                for k in _STAT_FIELDS:
                    e, h = ee[k], fing[k]
                    combined[k] = np.concatenate([e[0:9], h[0:_DEX_PER_HAND], e[9:18],
                                                  h[_DEX_PER_HAND:2 * _DEX_PER_HAND]]).astype(np.float32)
                pin_rot6d_identity(combined, _ROT6D_DIMS_DEX30)
                combined = orient_stats(combined, self._hand_sign)
            else:
                grip = mat(f"{prefix}.gripper", 2)
                for k in _STAT_FIELDS:
                    e, gg = ee[k], grip[k]
                    combined[k] = np.concatenate([e[0:9], gg[0:1], e[9:18], gg[1:2]]).astype(np.float32)
                pin_rot6d_identity(combined, ROT6D_DIMS_EEF20)
            if self._has_move:
                moves = self._action_has_move if prefix == "action" else self._proprio_has_move
                if moves:
                    vel = mat(f"{prefix}.robot_velocity", 3)
                else:
                    vel = {k: np.full(3, v, dtype=np.float32) for k, v in _IDENTITY.items()}
                src = list(_MOVE_SRC_DIMS)
                for k in _STAT_FIELDS:
                    combined[k] = np.concatenate([combined[k], vel[k][src]]).astype(np.float32)
            return combined

        self._action_norm_stats = build("action")
        self._proprio_norm_stats = build("observation.state")
        return self._action_norm_stats

    @classmethod
    def _multibucket_wrapper(cls):
        return SnapshotMultiAgiBotWorldDataset


class SnapshotMultiAgiBotWorldDataset(SnapshotMultiMixin, MultiLeRobotV3Reader):
    def __init__(self, buckets: List[SnapshotAgiBotWorldDataset]):
        super().__init__(buckets)
        self.training_modality = _modality(self._buckets)
        self.normalization_stats_path = None

    def normalization_sources_for_config(self, config):
        """One unified 80-D ``{eef, eef_state}`` transform (packaged AgiBot schema; unused slots identity).

        The native statistics are pooled per column across buckets, so every bucket's raw
        transform scatters into the same unified vector; disagreement is a contract error.
        """
        b0 = self._buckets[0]
        resolved = copy.deepcopy(dict(config))
        resolved.update(action_mode="eef", normalize_mode=b0._normalize_mode, unify_action=True,
                        normalization_layout="unified_80")
        if b0._action_norm_stats is None:
            return {"unified80": dict(config=resolved, training_modality=self.training_modality, stats_path=None,
                                      stats_payload=None)}
        width = int(b0._unify_dim)
        payload = {s: {k: np.full(width, v, dtype=np.float32) for k, v in _IDENTITY.items()} for s in ("eef", "eef_state")}
        filled = {s: np.zeros(width, dtype=bool) for s in payload}
        for b in self._buckets:
            for s, stats, idx, used in (("eef", b._action_norm_stats, b._unify_dst_index, b._unify_dim_mask),
                                        ("eef_state", b._proprio_norm_stats, b._unify_state_dst_index,
                                         b._unify_proprio_dim_mask)):
                # Only slots this bucket supervises / feeds: a masked slot's stats are never applied
                # (e.g. identity state velocity of action-only moving buckets 446 / 596).
                idx = np.asarray(idx)
                keep = np.asarray(used, dtype=bool)[idx]
                idx = idx[keep]
                seen = filled[s][idx]
                for k in _STAT_FIELDS:
                    vals = np.asarray(stats[k], dtype=np.float32)[keep]
                    if not np.array_equal(payload[s][k][idx][seen], vals[seen]):
                        raise DataContractError(f"AgiBot bucket {b._dataset_id}: '{s}.{k}' disagrees with other "
                                                "buckets in the unified transform")
                    payload[s][k][idx] = vals
                filled[s][idx] = True
        resolved["unified_valid_slots"] = {s: np.flatnonzero(f).tolist() for s, f in filled.items()}
        return {"unified80": dict(config=resolved, training_modality=self.training_modality, stats_path=None,
                                  stats_payload=payload)}

    @classmethod
    def from_config(cls, config, split: str = "train"):
        return SnapshotAgiBotWorldDataset.from_config(config, split)


# --------------------------------------------------------------------------- RoboCOIN


class SnapshotRoboCOINDataset(SnapshotReaderMixin, RoboCOINDataset):
    def __init__(self, dataset_dir, *, trim_csv=None, **kwargs):
        if trim_csv is not None:
            raise ValueError("snapshot RoboCOIN reads annotation QC spans; set trim_csv: null")
        super().__init__(dataset_dir, **kwargs)

    def _snapshot_stats_group(self) -> str:
        return str(self._robot_type)  # native stats_<robot_type>.json

    def _snapshot_stat_blocks(self, df, lengths):
        """robocoin_stats_computation: eef action + state rows pooled; dex fingers as ``hand``."""
        eef_a, eef_s = _stack(df, "eef_sim_pose_action"), _stack(df, "eef_sim_pose_state")
        if self._has_grip:
            grip_a, grip_s = _stack(df, "gripper_open_scale_action"), _stack(df, "gripper_open_scale_state")
        else:
            grip_a = np.zeros((len(eef_a), 2), dtype=np.float32)
            grip_s = np.zeros((len(eef_s), 2), dtype=np.float32)
        out = {"eef": np.concatenate([eef14_to_eef20(eef_a, grip_a), eef14_to_eef20(eef_s, grip_s)])}
        if self._dex_unify:
            raw_a, raw_s = _stack(df, "action"), _stack(df, "observation.state")
            (aL, aR), (sL, sR) = self._fidx_act, self._fidx_state
            out["hand"] = np.concatenate([np.concatenate([raw_a[:, aL], raw_a[:, aR]], axis=1),
                                          np.concatenate([raw_s[:, sL], raw_s[:, sR]], axis=1)])
        return out

    @classmethod
    def _snapshot_finalize_stats(cls, group, blocks, buckets):
        if len({b._has_grip for b in buckets}) > 1:
            raise DataContractError(f"RoboCOIN robot_type {group!r} mixes grippered and no-gripper buckets; the "
                                    "shared 20-D eef block would mix zero-filled gripper slots (native rule)")
        pin_rot6d_identity(blocks["eef"], ROT6D_DIMS_EEF20)
        blocks["eef"]["pool"] = "action+state"
        if "hand" in blocks:
            dofs = {(int(b._k_left), int(b._k_right)) for b in buckets if b._dex_unify}
            if len(dofs) != 1:
                raise DataContractError(f"RoboCOIN robot_type {group!r} mixes hand DOF {sorted(dofs)}")
            blocks["hand"]["dof_left"], blocks["hand"]["dof_right"] = dofs.pop()
            blocks["hand"]["pool"] = "action+state"
        return blocks

    def _snapshot_materialize(self, g):
        """Native RoboCOINDataset._load_stats assembly: eef 20-D, dex [pose, fingers] combined."""
        if g is None:
            return super()._snapshot_materialize(None)
        hint = f"snapshot {self._snapshot.snapshot_id}/{self._snap_source}/stats.json:{self._robot_type}"
        eef = materialize_eef_stats(g["eef"], self._normalize_mode, dim=EEF_DIM, strict_minmax=False,
                                    source_hint=f"{hint}: eef", force_rot6d_identity=True)
        if not self._dex_unify:
            return eef
        hand_raw = g.get("hand")
        kL, kR = int(self._k_left), int(self._k_right)
        if not hand_raw or (hand_raw.get("dof_left"), hand_raw.get("dof_right")) != (kL, kR):
            raise DataContractError(f"RoboCOIN bucket {self._dataset_id}: hand stats in {hint} do not match "
                                    f"finger DOF ({kL}, {kR})")
        hand = materialize_eef_stats(hand_raw, self._normalize_mode, dim=kL + kR, strict_minmax=False,
                                     source_hint=f"{hint}: hand")
        combined = {k: np.concatenate([eef[k][0:9], hand[k][0:kL], eef[k][10:19], hand[k][kL:kL + kR]]).astype(np.float32)
                    for k in _STAT_FIELDS}
        return orient_stats(combined, self._hand_sign)  # snapshot stats are raw; the reader signs the hand values

    @classmethod
    def _snapshot_skip_bucket(cls, path) -> bool:
        return is_robocoin_bucket_excluded(path)

    @classmethod
    def _multibucket_wrapper(cls):
        return SnapshotMultiRoboCOINDataset


class SnapshotMultiRoboCOINDataset(SnapshotMultiMixin, MultiRobotCOINDataset):
    """Checkpoints use the native per-robot-type export (MultiRobotCOINDataset.normalization_sources_for_config)."""

    training_modality = "video_action"

    def __init__(self, buckets: List[SnapshotRoboCOINDataset]):
        super().__init__(buckets)
        self.normalization_stats_path = None

    @classmethod
    def from_config(cls, config, split: str = "train"):
        return SnapshotRoboCOINDataset.from_config(config, split)


# --------------------------------------------------------------------------- InternData-A1


class SnapshotInternDataA1Dataset(SnapshotReaderMixin, InternDataA1Dataset):
    training_modality = "video_action"

    def __init__(self, dataset_dir, *, trim_csv=None, **kwargs):
        if trim_csv is not None:
            raise ValueError("snapshot InternData-A1 reads annotation QC spans; set trim_csv: null")
        super().__init__(dataset_dir, **kwargs)

    def _filter_episodes(self, eps_df):
        if self._snap_mode == "load":
            # Rows and spans are frozen in the snapshot; the native filter only adds trims (off) and the
            # population digest its own stats files are checked against (replaced by snapshot stats).
            return eps_df
        return super()._filter_episodes(eps_df)

    def _snapshot_stats_group(self) -> str:
        return str(self._embodiment)  # native stats_<embodiment>.json

    def _snapshot_stat_blocks(self, df, lengths):
        """interndata_a1_stats_computation: both streams of every kept row, pooled."""
        n = len(df)
        return {"eef": np.concatenate([self._eef20(df, "action", n), self._eef20(df, "state", n)])}

    @classmethod
    def _snapshot_finalize_stats(cls, group, blocks, buckets):
        layouts = {b._arm_layout for b in buckets}
        if len(layouts) != 1:
            raise DataContractError(f"InternData-A1 embodiment {group!r} mixes arm layouts {sorted(layouts)}")
        pin_rot6d_identity(blocks["eef"], ROT6D_DIMS_EEF20)
        if layouts.pop() == "single_arm":
            pin_rot6d_identity(blocks["eef"], tuple(range(ARM10_DIM, EEF_DIM)))  # masked right-arm padding
        blocks["eef"]["pool"] = "action+state"
        return blocks

    def _snapshot_materialize(self, g):
        """Native InternDataA1Dataset._load_stats: 20-D eef, rot6d forced to identity."""
        if g is None:
            return super()._snapshot_materialize(None)
        return materialize_eef_stats(g["eef"], self._normalize_mode, dim=EEF_DIM, strict_minmax=False,
                                     source_hint=f"snapshot {self._snapshot.snapshot_id}/{self._snap_source}: eef",
                                     force_rot6d_identity=True)

    @classmethod
    def _multibucket_wrapper(cls):
        return SnapshotMultiInternDataA1Dataset


class SnapshotMultiInternDataA1Dataset(SnapshotMultiMixin, MultiInternDataA1Dataset):
    training_modality = "video_action"

    def __init__(self, buckets: List[SnapshotInternDataA1Dataset]):
        super().__init__(buckets)
        self.normalization_stats_path = None

    def normalization_sources_for_config(self, config):
        """One ``{"eef": ...}`` raw transform per embodiment (as RoboCOIN exports per robot type)."""
        sources = {}
        for b in self._buckets:
            stats = b._normalization_stats
            entry = dict(config=_resolved(config, b, normalization_embodiment=b._embodiment),
                         training_modality="video_action", stats_path=None,
                         stats_payload=None if stats is None else {"eef": _payload(stats)})
            prev = sources.get(b._embodiment)
            if prev is None:
                sources[b._embodiment] = entry
            elif prev["config"] != entry["config"] or not _same_payload(prev["stats_payload"], entry["stats_payload"]):
                raise DataContractError(f"InternData-A1 embodiment {b._embodiment!r} has incompatible transforms")
        return dict(sorted(sources.items()))

    @classmethod
    def from_config(cls, config, split: str = "train"):
        return SnapshotInternDataA1Dataset.from_config(config, split)


# --------------------------------------------------------------------------- DROID


class SnapshotDroidDataset(SnapshotReaderMixin, OxeDroidDataset):
    """DROID single-arm wrist EEF. The native no-prompt exclusion certificate is not needed:
    episodes come from the annotation sidecar and prompts from annotation captions."""

    training_modality = "video_action"
    SNAPSHOT_STATS_FLOOR_STD = False  # oxe_stats_computation keeps the raw std
    SNAPSHOT_STATS_WORKER_CAP = 1_000_000  # native quantiles are exact; keep the reservoir large
    SNAPSHOT_STATS_GLOBAL_CAP = 8_000_000

    def _build_episode_index(self, info: dict):
        if self._snap_mode == "build":
            return LeRobotV3Reader._build_episode_index(self, info)
        return super()._build_episode_index(info)

    def _load_excluded_episode_indices(self) -> set:
        if self._snap_mode == "build":
            return LeRobotV3Reader._load_excluded_episode_indices(self)
        return set()

    def _snapshot_stats_group(self) -> str:
        return "droid"  # native meta/eef_stats.json

    def _snapshot_stat_blocks(self, df, lengths):
        """oxe_stats_computation (DROID): 10-D wrist arm, state and action rows pooled."""
        action = droid_euler7_to_arm10(_stack(df, "other_information.action_wrist_pose"))
        state = droid_pose6_closedness_to_arm10(_stack(df, "other_information.observation_gripper_pose6d"),
                                                _stack(df, "state")[:, 6:7])
        return {"eef": np.concatenate([state, action])}

    @classmethod
    def _snapshot_finalize_stats(cls, group, blocks, buckets):
        pin_rot6d_identity(blocks["eef"], ROT6D_DIMS_ARM10)
        blocks["eef"]["pool"] = "state+action"
        return blocks

    def _snapshot_materialize(self, g):
        """Native default _load_stats for eef_stats.json: 10-D, strict min/max."""
        if g is None:
            return super()._snapshot_materialize(None)
        return materialize_eef_stats(g["eef"], self._normalize_mode, dim=self.STATS_DIM,
                                     strict_minmax=self.STATS_STRICT_MINMAX,
                                     source_hint=f"snapshot {self._snapshot.snapshot_id}/{self._snap_source}: eef")

    @classmethod
    def _multibucket_wrapper(cls):
        return SnapshotMultiDroidDataset


class SnapshotMultiDroidDataset(SnapshotMultiMixin, MultiLeRobotV3Reader):
    training_modality = "video_action"

    def __init__(self, buckets: List[SnapshotDroidDataset]):
        super().__init__(buckets)
        self.normalization_stats_path = None

    def normalization_sources_for_config(self, config):
        """The single 10-D arm transform as ``{"eef": ...}`` (native eef_stats.json values)."""
        b = self._buckets[0]
        stats = b._normalization_stats
        return {"droid": dict(config=_resolved(config, b, normalization_arm="left_10d"), training_modality="video_action",
                              stats_path=None, stats_payload=None if stats is None else {"eef": _payload(stats)})}

    @classmethod
    def from_config(cls, config, split: str = "train"):
        return SnapshotDroidDataset.from_config(config, split)


__all__ = [
    "SnapshotAgiBotWorldDataset", "SnapshotMultiAgiBotWorldDataset", "SnapshotRoboCOINDataset",
    "SnapshotMultiRoboCOINDataset", "SnapshotInternDataA1Dataset", "SnapshotMultiInternDataA1Dataset",
    "SnapshotDroidDataset", "SnapshotMultiDroidDataset",
]
