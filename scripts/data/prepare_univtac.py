"""Validate local UniVTAC trajectories and write train-only EEF normalization statistics.

  python scripts/data/prepare_univtac.py --data-dir <root>/univtac_insert_HDMI \
      --stats-path <root>/stats/insert_HDMI/normalization_stats.json --urdf-path <root>/panda.urdf

Writes the statistics, data_report.json and preview.png side by side. Changing the
data, URDF, seed or split requires new statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from touchwam.data.univtac import (
    CAMERA_LAYOUT,
    CAMERAS,
    TACTILE_CAMERAS,
    EpisodeIndex,
    UniVTACDataset,
    source_contract,
)
from touchwam.data.utils.franka_kinematics import FrankaKinematics
from touchwam.data.univtac_actions import fit_phase2_stats
from touchwam.data.utils.normalization import pin_rot6d_identity


def summarize(values: np.ndarray) -> dict:
    stats = {
        "mean": values.mean(axis=0),
        "std": values.std(axis=0),
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        "q01": np.quantile(values, 0.01, axis=0).astype(np.float32),
        "q99": np.quantile(values, 0.99, axis=0).astype(np.float32),
    }
    pin_rot6d_identity(stats, tuple(range(3, 10)))
    return stats


def validate_video(path: Path, length: int, fps: float) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty video: {path}")
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"Expected one video stream in {path}")
        stream = container.streams.video[0]
        if stream.average_rate is None or not np.isclose(float(stream.average_rate), fps):
            raise ValueError(f"Video fps disagrees with dataset metadata: {path}")
        if stream.frames and stream.frames != length:
            raise ValueError(f"Video frame count disagrees with episode metadata: {path}")


def prepare_statistics(index: EpisodeIndex, kinematics: FrankaKinematics, train_ratio=0.9, seed=42,
                       modality="visuotactile", action_mode="eef"):
    """Validate every episode and fit the selected action representation on the train split."""
    if modality not in {"vision", "visuotactile"}:
        raise ValueError("modality must be vision or visuotactile")
    if modality == "visuotactile":
        index.validate_tactile_metadata()
    metadata = source_contract(index, kinematics, float(train_ratio), int(seed), action_mode)
    train_identifiers = set(metadata["train_episodes"])
    train_actions, train_states = [], []
    cameras = (*CAMERAS, *(TACTILE_CAMERAS if modality == "visuotactile" else ()))
    for episode in index.episodes:
        state, action, _ = index.read(episode)
        eef_state = kinematics.to_eef10(state)
        eef_action = kinematics.to_eef10(action[:-1])
        for camera in cameras:
            validate_video(index.path(episode, camera), len(state), index.fps)
        if modality == "visuotactile":
            validity = index.tactile_validity(episode)
            if not validity.any(axis=0).all():
                raise ValueError(f"Episode {episode['episode_index']}: a tactile surface has no observed packets")
        if int(episode["episode_index"]) in train_identifiers:
            train_actions.append(eef_action)
            train_states.append(eef_state)
    if action_mode == "eef_base_delta":
        stats = fit_phase2_stats(train_states, train_actions)
    else:
        stats = {"eef": summarize(np.concatenate(train_actions)), "eef_state": summarize(np.concatenate(train_states))}
    return {**stats, "univtac_metadata": metadata}


def write_statistics(path: Path, payload: dict, *, overwrite=False) -> None:
    from touchwam.data.utils.stats_io import load_stats_dict, save_stats_dict

    path = Path(path).expanduser().resolve()
    if path.exists() and not overwrite:
        existing = load_stats_dict(path)
        if existing.get("univtac_metadata") != payload["univtac_metadata"]:
            raise FileExistsError(f"{path} belongs to a different data/kinematics/split contract; use --overwrite")
    save_stats_dict(path, payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="One UniVTAC LeRobot v2.1 task directory")
    parser.add_argument("--stats-path", type=Path, required=True)
    parser.add_argument("--urdf-path", type=Path, required=True, help="UniVTAC Franka URDF (panda_hand endpoint)")
    parser.add_argument("--ee-link", default="panda_hand")
    parser.add_argument("--gripper-open", type=float, default=0.039)
    parser.add_argument("--gripper-closed", type=float, default=0.0)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modality", choices=("visuotactile", "vision"), default="visuotactile")
    parser.add_argument("--action-mode", choices=("eef", "eef_base_delta"), default="eef",
                        help="For phase-2 checkpoints use eef_base_delta")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    index = EpisodeIndex(args.data_dir)
    kinematics = FrankaKinematics(
        args.urdf_path, ee_link=args.ee_link, gripper_closed=args.gripper_closed, gripper_open=args.gripper_open,
    )
    payload = prepare_statistics(index, kinematics, args.train_ratio, args.seed, args.modality, args.action_mode)
    stats_path = args.stats_path.expanduser().resolve()
    write_statistics(stats_path, payload, overwrite=args.overwrite)
    configuration = {
        "dataset_dir": str(index.root),
        "normalization_stats_path": str(stats_path),
        "urdf_path": str(args.urdf_path.expanduser().resolve()),
        "ee_link": args.ee_link,
        "gripper_closed": args.gripper_closed,
        "gripper_open": args.gripper_open,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "modality": args.modality,
        "action_mode": args.action_mode,
        "normalize_mode": "quantile" if args.action_mode == "eef_base_delta" else "min-max",
        "height": args.height,
        "width": args.width,
    }
    if args.action_mode == "eef_base_delta" and args.modality == "visuotactile":
        from hydra import compose, initialize_config_dir
        with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[2] / "configs")):
            cfg = compose(config_name="experiment/posttrain_sim/univtac_phase2")
        configuration["tactile_spec"] = cfg.model.architecture.tactile
    train = UniVTACDataset.from_config(configuration)
    first = train[0]
    terminal = train[-1]
    preview = stats_path.parent / "preview.png"
    first["video"][0].save(preview)
    validation_windows = 0
    if payload["univtac_metadata"]["val_episodes"]:
        validation = UniVTACDataset.from_config(configuration, split="val")
        validation_windows = len(validation)
        validation[0]
    report = {
        "dataset_dir": str(index.root),
        "episodes": len(index.episodes),
        "frames": index.info["total_frames"],
        "fps": index.fps,
        "train_episodes": len(train.episodes),
        "val_episodes": len(payload["univtac_metadata"]["val_episodes"]),
        "train_windows": len(train),
        "val_windows": validation_windows,
        "action_shape": list(first["action"].shape),
        "proprio_shape": list(first["proprio"].shape),
        "video_frames": len(first["video"]),
        "canvas_size": list(first["video"][0].size),
        "modality": args.modality,
        "cameras": list(CAMERAS),
        "camera_layout": list(CAMERA_LAYOUT),
        "tactile_cameras": list(TACTILE_CAMERAS) if args.modality == "visuotactile" else [],
        "last_window_valid_actions": int(terminal["action_mask"].any(dim=1).sum()),
        "stats_path": str(stats_path),
        "preview": str(preview),
        "contract": payload["univtac_metadata"],
        "training_data_contract": train.training_data_contract,
    }
    if args.modality == "visuotactile":
        if "future_tactile_observation_maps" in first:
            report["future_tactile_context_shape"] = list(first["future_tactile_observation_maps"].shape)
        report.update(
            tactile_encoder_names=first["tactile_encoder_names"],
            tactile_codec=first["tactile_codec"],
            tactile_observation_shape=list(first["tactile_observation_maps"].shape),
            tactile_target_shape=list(first["future_tactile_maps"].shape),
            tactile_regions=first["tactile_region_names"],
            tactile_history_times_s=first["tactile_history_times_s"].tolist(),
            future_tactile_times_s=first["future_tactile_times_s"].tolist(),
        )
    (stats_path.parent / "data_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "contract"}, indent=2))
    return report


if __name__ == "__main__":
    main()
