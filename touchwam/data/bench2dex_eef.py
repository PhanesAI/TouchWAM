"""Bench2Dex dual iiwa/Sharpa -> TouchWAM EEF + dexterous-hand data.

Numeric sidecars contain raw 58-D values; the reader normalizes and scatters
them into TouchWAM's 80 unified action slots. RGB stays in the original HDF5 files.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import shutil
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from touchwam.data.bases import BaseDataset
from touchwam.data.bench2dex import CAMERAS, _decode_rgb, _segments, _stats, _text
from touchwam.data.transforms.multiview import assemble_multiview_layout
from touchwam.data.utils import get_cfg
from touchwam.data.utils.normalization import apply_normalization, pin_rot6d_identity
from touchwam.data.utils.unify_action import map_to_unify, parse_unify_spec
from touchwam.data.utils.urdf_fk import URDFKinematics, pose9

ROBOT = "multi_iiwa7_with_sharpa"
ROOT = "link_0"
END_LINKS = ("left_hand_C_MC", "multi_right_hand_C_MC")
# Match the 22-joint Sharpa semantics used by our pretraining checkpoint.
# Bench2Dex omits thumb_MCP_AA and pinky_CMC; their slots must stay masked.
CANONICAL_HAND_NAMES = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)
BENCH_HAND_NAMES = tuple(n for n in CANONICAL_HAND_NAMES if n not in ("thumb_MCP_AA", "pinky_CMC"))
UNIFY_MAP = ["0-8", "10-12", "14-26", "28-31", "34-42", "44-46", "48-60", "62-65"]
DST = parse_unify_spec(UNIFY_MAP)
ROT_DIMS = list(range(3, 9)) + list(range(32, 38))


def sharpa_hand_names(active_map: dict) -> tuple[list[str], list[str]]:
    active = active_map["robots"][ROBOT]["active_joint_names"]
    hands = tuple([n for n in active if n.startswith(prefix)] for prefix in ("left_", "multi_right_"))
    if [len(hand) for hand in hands] != [20, 20] or len(set(active)) != 54:
        raise ValueError("Expected 14 arm + 40 active Sharpa hand joints")
    return hands


def convert_joints(q: np.ndarray, names: list[str], fk: URDFKinematics, hands) -> np.ndarray:
    lookup = {name: i for i, name in enumerate(names)}
    if len(lookup) != len(names):
        raise ValueError("Duplicate joint names")
    parts = []
    for end, hand in zip(END_LINKS, hands):
        parts.extend((pose9(fk.forward(q, names, end)), q[:, [lookup[n] for n in hand]]))
    return np.concatenate(parts, axis=-1).astype(np.float32)


def valid_segments(valid: np.ndarray, sim_steps: np.ndarray, stride: int, length: int) -> list[list[int]]:
    """Never form a window across a missing or repeated simulator timestamp."""
    result = []
    for start, end in _segments(valid, 1):
        cuts = [start, *(np.flatnonzero(np.diff(sim_steps[start:end]) != stride) + start + 1), end]
        result.extend([int(a), int(b)] for a, b in zip(cuts, cuts[1:]) if b - a >= length)
    return result


def audit_camera_fk(h5: h5py.File, fk: URDFKinematics, q: np.ndarray, names: list[str], valid,
                    camera_definition_overrides=None) -> dict:
    """Check asset geometry against independent recorded wrist extrinsics.

    Some replay files have stale mounted-camera poses: camera[t+1] matches
    FK(qpos[t]). This audits the metadata, NOT the timing of scene pixels;
    it must not silently shift the RGB/action correspondence.
    """
    defs = {d["camera_id"]: d for d in json.loads(_text(h5["meta/camera_definitions"][()]))}
    jitter = json.loads(_text(h5["meta/scene_generalization_sample"][()]))["spatial"]["camera"]["cameras"]
    world_base = np.eye(4)
    world_base[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    world_base[:3, 3] = [-0.35, -0.5, 0.75]
    ros_to_camera_world = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    rows = np.flatnonzero(valid[:-1] & valid[1:])
    if len(rows) < 10:
        raise ValueError("Too few rows for wrist-camera FK audit")
    rows = rows[np.linspace(0, len(rows) - 1, min(64, len(rows)), dtype=int)]
    report = {}
    for cam in CAMERAS[1:]:
        d, j = defs[cam], jitter.get(cam, {})
        original_definition = d
        if camera_definition_overrides and cam in camera_definition_overrides:
            d = {**d, **camera_definition_overrides[cam]}
        offset = np.eye(4)
        offset[:3, 3] = np.array(d["offset_xyz"]) + j.get("offset_xyz_offset_m", [0, 0, 0])
        offset[:3, :3] = (
            Rotation.from_euler(
                "xyz", np.array(d["offset_rpy"]) + np.deg2rad(j.get("rpy_offset_deg", [0, 0, 0]))
            ).as_matrix()
            @ ros_to_camera_world
        )
        prediction = world_base @ fk.forward(q[rows], names, d["parent_link"]) @ offset
        candidates = []
        for lag in (0, 1):
            recorded = h5[f"cameras/{cam}/extrinsic_world_from_cam"][rows + lag]
            position = np.linalg.norm(prediction[:, :3, 3] - recorded[:, :3, 3], axis=1)
            angle = Rotation.from_matrix(prediction[:, :3, :3] @ recorded[:, :3, :3].transpose(0, 2, 1)).magnitude()
            candidates.append(
                {
                    "recorded_pose_lag_rows": lag,
                    "max_position_error_m": float(position.max()),
                    "max_rotation_error_rad": float(angle.max()),
                }
            )
        best = min(candidates, key=lambda c: c["max_position_error_m"] + c["max_rotation_error_rad"])
        if best["max_position_error_m"] > 1e-4 or best["max_rotation_error_rad"] > 1e-3:
            raise ValueError(f"URDF/camera geometry mismatch for {h5.filename}/{cam}: {candidates}")
        report[cam] = {"best": best, "candidates": candidates,
                       "recorded_definition": original_definition,
                       "audited_definition": d}
    return report


def prepare_eef(input_dir, output_dir, urdf_path, active_map_path, scene_path, *, val_fraction=0.1, seed=42,
                  audited_task=None, camera_definition_overrides=None):
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    urdf_path, active_map_path, scene_path = map(Path, (urdf_path, active_map_path, scene_path))
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite conversion: {output_dir}")
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    paths = sorted(input_dir.glob("episode_*.hdf5"))
    if not paths:
        raise FileNotFoundError(input_dir)
    hands = sharpa_hand_names(yaml.safe_load(active_map_path.read_text()))
    fk = URDFKinematics(urdf_path, ROOT)
    prompt = yaml.safe_load(scene_path.read_text())["description"].strip()
    audited_entries = None
    if audited_task is not None:
        if (audited_task['task'] != scene_path.stem or
                audited_task['scene_sha256'] != hashlib.sha256(scene_path.read_bytes()).hexdigest()):
            raise ValueError('Offline audit scene mismatch')
        audited_entries = {entry['source']: entry for entry in audited_task['entries']}
    stage = output_dir.with_name(output_dir.name + ".partial")
    stage.mkdir(parents=True, exist_ok=False)
    (stage / "episodes").mkdir()
    episodes, excluded = [], []
    arrays = {}
    for path in paths:
        before = path.stat()
        with h5py.File(path, "r") as h5:
            original_success = bool(h5["meta/success"][()])
            original_eligible = bool(h5["meta/demo_eligible"][()])
            evidence = None
            if audited_entries is not None:
                evidence = audited_entries.get(path.name)
                if evidence is None or (evidence['bytes'], evidence['mtime_ns']) != (before.st_size, before.st_mtime_ns):
                    raise ValueError(f'Offline audit source mismatch: {path}')
                accepted = evidence['offline_terminal_dwell_pass']
            else:
                accepted = original_success and original_eligible
            if not accepted:
                excluded.append({"path": path.name, "reason": "offline terminal dwell failed" if evidence else "not successful demo"})
                continue
            if _text(h5["meta/robot_key"][()]) != ROBOT or _text(h5["meta/action_type"][()]) != "absolute":
                raise ValueError(f"Unexpected embodiment/action type: {path}")
            if _text(h5["meta/scene_name"][()]) != scene_path.stem:
                raise ValueError(f"Scene/prompt mismatch: {path}")
            state_names = [_text(v) for v in h5["robot/joint_names"][:]]
            action_names = [_text(v) for v in h5["action/action_names"][:]]
            state, action = h5["robot/qpos"][:], h5["action/commanded"][:]
            n = len(state)
            if state.shape != (n, len(state_names)) or action.shape != (n, len(action_names)):
                raise ValueError(f"Invalid state/action shape: {path}")
            steps = h5["time/sim_step"][:]
            stride = int(h5["meta/step_stride"][()])
            fps = 1 / (stride * float(h5["meta/physics_dt"][()]))
            if not np.isclose(fps, 20) or len(steps) != n or np.any(np.diff(steps) < 0):
                raise ValueError(f"Expected ordered 20 Hz recording: {path}")
            homing = int(h5["meta/homing_start_sim_step"][()])
            if homing <= 0:
                raise ValueError(f"Missing homing boundary: {path}")
            valid = np.asarray(h5["frame_valid"][:], bool) & np.asarray(h5["action/action_valid"][:], bool)
            valid &= np.isfinite(state).all(axis=1) & np.isfinite(action).all(axis=1) & (steps < homing)
            for cam in CAMERAS:
                if len(h5[f"cameras/{cam}/rgb"]) != n:
                    raise ValueError(f"Camera length mismatch: {path}/{cam}")
            segments = valid_segments(valid, steps, stride, 33)
            if not segments:
                excluded.append({"path": path.name, "reason": "no valid 33-frame segment"})
                continue
            audit = audit_camera_fk(h5, fk, state, state_names, valid, camera_definition_overrides)
            converted_state, converted_action = np.zeros((n, 58), np.float32), np.zeros((n, 58), np.float32)
            converted_state[valid] = convert_joints(state[valid], state_names, fk, hands)
            converted_action[valid] = convert_joints(action[valid], action_names, fk, hands)
            match = re.fullmatch(r"episode_(\d+)(?:_\d+)?\.hdf5", path.name)
            if match is None:
                raise ValueError(f"Unexpected source episode filename: {path}")
            relative = f"episodes/{path.stem}.npz"
            np.savez_compressed(
                stage / relative, action=converted_action, state=converted_state, valid=valid, sim_step=steps
            )
            episode = {
                "source": path.name,
                "numeric": relative,
                "bytes": before.st_size,
                "mtime_ns": before.st_mtime_ns,
                "group": match.group(1),
                "segments": segments,
                "raw_frames": n,
                "valid_frames": int(valid.sum()),
                "prompt": prompt,
                "original_prompt": _text(h5["meta/instruction"][()]),
                "original_task_manifest": _text(h5["meta/task_manifest"][()]),
                "camera_fk_audit": audit,
                "success": original_success,
                "demo_eligible": original_eligible,
                "eligibility_basis": "offline_terminal_dwell" if evidence else "source_success_and_demo_eligible",
                "offline_audit": evidence,
            }
            episodes.append(episode)
            arrays[path.name] = (converted_action, converted_state)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed during conversion: {path}")
        print(f"Converted {path.name}: {n} rows, {sum(b - a - 32 for a, b in segments)} windows", flush=True)
    if not episodes:
        raise ValueError("No eligible episodes")
    groups = sorted({ep["group"] for ep in episodes})
    count = min(len(groups) - 1, max(1, round(len(groups) * val_fraction))) if val_fraction else 0
    val_groups = set(np.random.default_rng(seed).choice(groups, size=count, replace=False).tolist())
    stats_rows = [[], []]
    for ep in episodes:
        ep["split"] = "val" if ep["group"] in val_groups else "train"
        if ep["split"] == "train":
            for i, array in enumerate(arrays[ep["source"]]):
                # All retained rows belong to at least one training window.
                stats_rows[i].extend(array[a:b] for a, b in ep["segments"])
    stats = {key: _stats(np.concatenate(rows)) for key, rows in zip(("eef", "eef_state"), stats_rows)}
    for block in stats.values():
        pin_rot6d_identity(block, ROT_DIMS)
    np.save(stage / "normalization_stats.npy", stats)
    shutil.copyfile(urdf_path, stage / "robot.urdf")
    shutil.copyfile(active_map_path, stage / "active_dof_maps.yml")
    shutil.copyfile(scene_path, stage / "scene.yaml")
    report = {
        split: {
            "episodes": sum(ep["split"] == split for ep in episodes),
            "source_groups": len({ep["group"] for ep in episodes if ep["split"] == split}),
            "windows": sum(b - a - 32 for ep in episodes if ep["split"] == split for a, b in ep["segments"]),
        }
        for split in ("train", "val")
    }
    manifest = {
        "schema": "bench2dex_eef_v1",
        "source_root": str(input_dir),
        "robot_key": ROBOT,
        "num_frames": 33,
        "fps": 20,
        "raw_dim": 58,
        "unify_dim": 80,
        "unify_action_map": UNIFY_MAP,
        "root_link": ROOT,
        "end_links": END_LINKS,
        "hand_joint_names": hands,
        "pose_representation": "absolute xyz metres + rotation columns 0 then 1, common robot root",
        "hand_representation": "absolute joint angles radians",
        "urdf_sha256": hashlib.sha256(urdf_path.read_bytes()).hexdigest(),
        "camera_layout": CAMERAS,
        "rgb_row_offset": 0,
        "alignment": "state[t], commanded[t:t+32], RGB[t:t+33:4]; no action shift",
        "camera_audit_note": "Pose lag is recorded per episode. Replay mount pose lag does not establish whole-image lag; preserve source RGB row alignment.",
        "prompt_source": str(scene_path.resolve()),
        "seed": seed,
        "val_fraction": val_fraction,
        "stats_path": "normalization_stats.npy",
        "stats_fit_split": "train",
        "report": report,
        "excluded": excluded,
        "episodes": episodes,
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (stage / "report.json").write_text(json.dumps(report, indent=2))
    stage.rename(output_dir)
    return manifest


class Bench2DexEefDataset(BaseDataset):
    def __init__(
        self,
        manifest_path,
        *,
        split="train",
        source_root=None,
        num_frames=33,
        video_stride=4,
        window_stride=1,
        height=384,
        width=320,
        normalize_mode="min-max",
        task_name=None,
    ):
        self.root = Path(manifest_path).resolve().parent
        manifest = json.loads(Path(manifest_path).read_text())
        if manifest["schema"] != "bench2dex_eef_v1" or num_frames != 33 or video_stride != 4:
            raise ValueError("Expected Bench2Dex EEF v1: 33 raw frames, stride 4, 32 actions")
        expected_hands = [[prefix + name for name in BENCH_HAND_NAMES]
                          for prefix in ("left_", "multi_right_")]
        if manifest.get("hand_joint_names") != expected_hands:
            raise ValueError("Manifest hand joint order differs from the verified Bench2Dex 20-joint order")
        if not np.array_equal(parse_unify_spec(manifest["unify_action_map"]), DST):
            raise ValueError("Manifest must use the pretrained Sharpa 22-joint slot mapping")
        if split not in ("train", "val") or window_stride < 1:
            raise ValueError("Invalid split or window stride")
        if normalize_mode not in ("min-max", "quantile", "z-score", "none", None):
            raise ValueError(f"Invalid normalization: {normalize_mode}")
        self.source_root = Path(source_root or manifest["source_root"])
        self.episodes = [ep for ep in manifest["episodes"] if ep["split"] == split
                         and (task_name is None or ep.get('task_name') == task_name)]
        self.action_dim = 80
        self.normalization_stats_path = str(self.root / manifest["stats_path"])
        from touchwam.data.utils.stats_io import load_stats_dict

        self.stats = load_stats_dict(self.normalization_stats_path)
        self.normalize_mode = normalize_mode
        self.height, self.width = height, width
        self.windows, self.offsets, self.numeric = [], [0], []
        for idx, ep in enumerate(self.episodes):
            path = self.source_root / ep["source"]
            if path.stat().st_size != ep["bytes"]:
                raise ValueError(f"Source changed since conversion: {path}")
            with np.load(self.root / ep["numeric"]) as data:
                self.numeric.append((data["action"], data["state"]))
            for a, b in ep["segments"]:
                count = max(0, (b - a - num_frames) // window_stride + 1)
                if count:
                    self.windows.append((idx, a, window_stride))
                    self.offsets.append(self.offsets[-1] + count)
        if not self.windows:
            raise ValueError(f"No {split} windows")

    @classmethod
    def from_config(cls, config, split="train"):
        mapping = list(get_cfg(config, "unify_action_map", UNIFY_MAP))
        if not np.array_equal(parse_unify_spec(mapping), DST) or get_cfg(config, "action_mode", "eef") != "eef":
            raise ValueError("Config differs from converted Bench2Dex EEF action layout")
        return cls(
            get_cfg(config, "manifest_path"),
            split=split,
            **{
                key: get_cfg(config, key, default)
                for key, default in (
                    ("source_root", None),
                    ("num_frames", 33),
                    ("video_stride", 4),
                    ("window_stride", 1),
                    ("height", 384),
                    ("width", 320),
                    ("normalize_mode", "min-max"),
                    ("task_name", None),
                )
            },
        )

    def __len__(self):
        return self.offsets[-1]

    def observation_extras(self, h5, episode, start, segment_start):
        """Optional observation modalities, read under the same HDF5 handle."""
        return {}

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        segment = bisect.bisect_right(self.offsets, idx) - 1
        episode_idx, first, stride = self.windows[segment]
        start = first + (idx - self.offsets[segment]) * stride
        ep = self.episodes[episode_idx]
        actions, states = self.numeric[episode_idx]
        action = apply_normalization(actions[start : start + 32], self.stats["eef"], self.normalize_mode)
        state = apply_normalization(states[start : start + 1], self.stats["eef_state"], self.normalize_mode)
        action, action_mask = map_to_unify(action, DST, unify_dim=80)
        state, state_mask = map_to_unify(state, DST, unify_dim=80)
        action_mask = np.broadcast_to(action_mask, action.shape).copy()
        state_mask = np.broadcast_to(state_mask, state.shape).copy()
        video = []
        with h5py.File(self.source_root / ep["source"], "r") as h5:
            for t in range(start, start + 33, 4):
                frames = {cam: _decode_rgb(h5[f"cameras/{cam}/rgb"][t]) for cam in CAMERAS}
                video.append(assemble_multiview_layout(frames, CAMERAS, self.height, self.width))
            extras = self.observation_extras(h5, ep, start, first)
        return {
            **extras,
            "video": video,
            "vace_video": None,
            "first_frame_image": [video[0]],
            "video_mask": torch.ones(9, dtype=torch.bool),
            "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(action_mask),
            "proprio": torch.from_numpy(state),
            "proprio_mask": torch.from_numpy(state_mask),
            "prompt": ep["prompt"],
        }
