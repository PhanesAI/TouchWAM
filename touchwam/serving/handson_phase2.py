"""HandsOn Phase 2 preprocessing and deployment geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from touchwam.data.eef_base_delta import apply_table, compose, invert_table, rot_matrices
from touchwam.data.handson import DST, eef52_to_unified58
from touchwam.data.handson_phase2 import slots
from touchwam.data.utils.normalization_package import read_normalization_package
from touchwam.data.utils.unify_action import UNIFY_DIM, map_to_unify, parse_unify_spec, unmap_from_unify


class HandsOnPhase2Normalizer:
    """Step-wise quantile normalizer for HandsOn relative EEF + absolute Wuji-20 checkpoints."""

    def __init__(self, checkpoint_dir, cfg):
        root = Path(checkpoint_dir)
        contract_path = root / "training_data_contract.json"
        if contract_path.is_file():
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            expected = {
                "dataset_type": "handson_phase2",
                "action_representation": "chunk_start_relative_pose_absolute_wuji20",
                "state_semantics": "current_measured",
                "anchor": "chunk_start",
                "rotation": "base_left_mul",
                "pose_frame": "simulation_world",
                "normalization": "stepwise_quantile",
                "horizon": 32,
                "video_frames": 9,
                "video_stride": 4,
                "fps": 30,
                "image_resize_mode": "letterbox",
            }
            if any(contract.get(key) != value for key, value in expected.items()):
                raise ValueError("Checkpoint differs from the HandsOn Phase 2 training contract")
        source = read_normalization_package(root)["sources"]["handson"]
        source_config = source["config"]
        if (
            cfg.action_mode != "eef_base_delta"
            or cfg.normalize_mode != "quantile"
            or not cfg.unify_action
            or cfg.horizon != 32
            or cfg.video_stride != 4
            or cfg.image_resize_mode != "letterbox"
            or source_config["normalization_layout"] != "raw_58_stepwise"
        ):
            raise ValueError("Unexpected HandsOn Phase 2 normalization configuration")
        for name in ("unify_action_map", "unify_state_map"):
            if not (
                np.array_equal(parse_unify_spec(cfg[name]), DST)
                and np.array_equal(parse_unify_spec(source_config[name]), DST)
            ):
                raise ValueError(f"HandsOn Phase 2 {name} differs from training")
        from touchwam.data.utils.stats_io import load_stats_dict

        stats = load_stats_dict(root / source["stats_file"])
        self.action = self._table(stats["eef"], (32, 58))
        self.state = self._table(stats["eef_state"], (58,))
        self.stats_sha256 = source["stats_sha256"]
        # Scatter map of the 58 supervised slots in the 80-D head. Generation reads it to keep the 22 unused
        # slots on the analytic noise path (BaseTouchWAMArchitecture._resolve_inactive_action_dims): training
        # masks them out of the loss, so their predicted flow is unconstrained and must not be integrated.
        self._dst_index = np.asarray(DST, dtype=np.int64)
        self._unify_dim = int(UNIFY_DIM)

    @staticmethod
    def _table(stats, shape):
        lo, hi, clip = (np.asarray(stats[k], dtype=np.float64) for k in ("q01", "q99", "clip"))
        if (
            lo.shape != shape
            or hi.shape != shape
            or clip.shape != (58,)
            or any(not np.isfinite(x).all() for x in (lo, hi, clip))
            or np.any(hi <= lo)
            or np.any(clip <= 0)
        ):
            raise ValueError("Invalid HandsOn Phase 2 normalization table")
        return lo, hi, clip

    def normalize(self, state):
        unified, _ = map_to_unify(apply_table(state, *self.state), DST, UNIFY_DIM)
        return unified.astype(np.float32)

    def unnormalize(self, action):
        if action.shape != (32, UNIFY_DIM):
            raise ValueError(f"Expected the trained (32,{UNIFY_DIM}) action horizon, got {action.shape}")
        raw = unmap_from_unify(action, DST)
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite action in a supervised slot")
        lo, hi, _ = self.action
        return invert_table(raw, lo, hi)


def absolute_eef52(delta58, state52):
    """Compose each chunk-relative row against the measured anchor state, packing right hand first."""
    anchor = slots(eef52_to_unified58(np.asarray(state52).reshape(1, 52)))[0]
    absolute = compose(slots(delta58), anchor)[:, DST]
    if not np.isfinite(absolute).all():
        raise ValueError("Cannot convert the predicted delta poses into finite absolute EEF52")
    result = np.empty((len(absolute), 52), dtype=np.float32)
    for src, dst in ((29, 0), (0, 26)):
        side = absolute[:, src : src + 29]
        result[:, dst : dst + 3] = side[:, :3]
        result[:, dst + 3 : dst + 6] = Rotation.from_matrix(rot_matrices(side[:, 3:9])).as_rotvec()
        result[:, dst + 6 : dst + 26] = side[:, 9:29]
    return result
