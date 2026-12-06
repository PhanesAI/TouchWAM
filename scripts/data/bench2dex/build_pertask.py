#!/usr/bin/env python3
"""Build one self-contained TouchWAM release per Bench2Dex task, for any of its robots.

Reads the raw teleoperation HDF5 (``<source-root>/<task>/replay-generalization``)
and never writes it. Per task the release holds metadata, EEF/hand label sidecars
and statistics fitted on that task's train split; RGB and tacmaps stay in the
source files. Labels are ``action/commanded`` clipped to the URDF limits, then FK;
state is FK of qpos.

Layout of ``<output-root>/<task>/``::

    manifest.json            reader contract (schema bench2dex_touchwam_native_v3)
    normalization.json       tactile pixel statistics, train frames only
    model_data_overrides.json, train_overrides.json   model/launcher settings
    action_audit.json, validation.json, READY.json
    prepared/{manifest.json,normalization_stats.npy,robot.urdf,active_dof_maps.yml,scene.yaml,embodiment.json,episodes/}
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from touchwam.data.bench2dex import CAMERAS, _stats, _text  # noqa: E402
from touchwam.data.bench2dex_eef import valid_segments  # noqa: E402
from touchwam.data.bench2dex_embodiment import (  # noqa: E402
    convert_rows, derive_embodiment, sanitized_urdf_text,
)
from touchwam.data.utils.normalization import pin_rot6d_identity  # noqa: E402
from touchwam.kinematics import URDFKinematics  # noqa: E402

SCHEMA = "bench2dex_touchwam_native_v3"
SUBSET = "replay-generalization"
WINDOW = 33
FPS = 20
LABEL_PROCESSING = "clip_commanded_to_urdf_limits_then_fk"


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def episode_group(path: Path) -> str:
    match = re.fullmatch(r"episode_(\d+)(?:_\d+)?\.hdf5", path.name)
    if match is None:
        raise ValueError(f"Unexpected source episode filename: {path}")
    return match.group(1)


def split_groups(groups, val_fraction, seed) -> set[str]:
    """Deterministic per-task train/val group split (matching prepare_eef)."""
    groups = sorted(set(groups))
    count = min(len(groups) - 1, max(1, round(len(groups) * val_fraction))) if val_fraction else 0
    return set(np.random.default_rng(seed).choice(groups, size=count, replace=False).tolist())


# Wrist-camera audit: recorded camera poses must be explained by FK of qpos through
# one rigid world_from_root and one rigid link_from_camera per camera (hand-eye fit).
# The mount itself is fitted, because the camera_definitions offset convention is not
# the same for every robot/scene; the gate is that FK explains the camera motion.
AUDIT_POSITION_M, AUDIT_ROTATION_RAD = 5e-4, 5e-3
ROOT_AGREEMENT_M, ROOT_AGREEMENT_RAD = 1e-3, 5e-3


def _transform(p):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(p[:3]).as_matrix()
    out[:3, 3] = p[3:]
    return out


def fit_hand_eye(link, recorded):
    """Least-squares world_from_root W and link_from_camera X with recorded ~= W @ link @ X."""
    from scipy.optimize import least_squares

    def residual(p):
        pred = _transform(p[:6]) @ link @ _transform(p[6:])
        rot = Rotation.from_matrix(pred[:, :3, :3] @ recorded[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        return np.concatenate([(pred[:, :3, 3] - recorded[:, :3, 3]).ravel(), 0.3 * rot.ravel()])

    best = None
    for trial in range(4):
        x0 = np.zeros(6) if trial == 0 else np.r_[np.random.default_rng(trial).normal(0, 1.5, 3), np.zeros(3)]
        w0 = recorded[0] @ np.linalg.inv(link[0] @ _transform(x0))
        p0 = np.r_[Rotation.from_matrix(w0[:3, :3]).as_rotvec(), w0[:3, 3], x0]
        result = least_squares(residual, p0)
        if best is None or result.cost < best.cost:
            best = result
        if best.cost < 1e-10:
            break
    pred = _transform(best.x[:6]) @ link @ _transform(best.x[6:])
    position = np.linalg.norm(pred[:, :3, 3] - recorded[:, :3, 3], axis=1)
    angle = Rotation.from_matrix(pred[:, :3, :3] @ recorded[:, :3, :3].transpose(0, 2, 1)).magnitude()
    return float(position.max()), float(angle.max()), _transform(best.x[:6]), _transform(best.x[6:])


def audit_wrist_cameras(h5, fk, q, names, valid) -> dict:
    """Recorded wrist extrinsics vs FK of the URDF (hand-eye fit), both wrists sharing one robot root."""
    defs = {d["camera_id"]: d for d in json.loads(_text(h5["meta/camera_definitions"][()]))}
    rows = np.flatnonzero(valid[:-1] & valid[1:])
    if len(rows) < 10:
        raise ValueError("Too few rows for wrist-camera FK audit")
    rows = rows[np.linspace(0, len(rows) - 1, min(48, len(rows)), dtype=int)]
    report, bases = {}, []
    for cam in ("cam_wrist_left", "cam_wrist_right"):
        link = fk.forward(q[rows], names, defs[cam]["parent_link"])
        candidates = []
        for lag in (0, 1):
            position, angle, world, mount = fit_hand_eye(link, h5[f"cameras/{cam}/extrinsic_world_from_cam"][rows + lag])
            candidates.append(dict(recorded_pose_lag_rows=lag, max_position_error_m=position,
                                   max_rotation_error_rad=angle, world_from_root=world.tolist(),
                                   link_from_camera=mount.tolist()))
        best = min(candidates, key=lambda c: c["max_position_error_m"] + c["max_rotation_error_rad"])
        if best["max_position_error_m"] > AUDIT_POSITION_M or best["max_rotation_error_rad"] > AUDIT_ROTATION_RAD:
            raise ValueError(f"URDF FK does not explain {h5.filename}/{cam}: "
                             f"{[{k: c[k] for k in ('recorded_pose_lag_rows', 'max_position_error_m', 'max_rotation_error_rad')} for c in candidates]}")
        bases.append(np.asarray(best["world_from_root"]))
        report[cam] = dict(best=best, parent_link=defs[cam]["parent_link"])
    gap = float(np.linalg.norm(bases[0][:3, 3] - bases[1][:3, 3]))
    turn = float(Rotation.from_matrix(bases[0][:3, :3] @ bases[1][:3, :3].T).magnitude())
    if gap > ROOT_AGREEMENT_M or turn > ROOT_AGREEMENT_RAD:
        raise ValueError(f"Left/right wrist cameras imply different robot roots: {gap:.2e} m, {turn:.2e} rad")
    report["left_right_root_agreement"] = dict(position_m=gap, rotation_rad=turn)
    return report


def convert_episode(job) -> dict:
    """One raw episode -> label sidecar + audit record. Runs in a worker process."""
    (path, rel, task, robot_key, urdf, embodiment, split, prompt, stage, scene_name) = job
    cv2.setNumThreads(1)
    path, stage = Path(path), Path(stage)
    before = path.stat()
    digest = sha256(path)
    fk = URDFKinematics(urdf, embodiment["root_link"])
    used = [n for s in ("left", "right") for n in embodiment["sides"][s]["arm_joints"] + embodiment["sides"][s]["hand_joints"]]
    limits = embodiment["joint_limits"]
    sites = embodiment["tacmap_sites"]
    record = dict(source=rel, task_name=task, group=f"{task}/{episode_group(path)}", split=split, prompt=prompt,
                  stamp=dict(bytes=before.st_size, mtime_ns=before.st_mtime_ns), sha256=digest)
    with h5py.File(path, "r") as h5:
        if _text(h5["meta/robot_key"][()]) != robot_key or _text(h5["meta/action_type"][()]) != "absolute":
            raise ValueError(f"Unexpected embodiment/action type: {path}")
        # Released scene files may be renamed (62 was recorded as 62_pet_shoebox_accessory_pack);
        # the recorded scene_file names the YAML actually used.
        if scene_name not in (_text(h5["meta/scene_name"][()]), Path(_text(h5["meta/scene_file"][()])).stem):
            raise ValueError(f"Scene mismatch: {path}")
        state_names = [_text(v) for v in h5["robot/joint_names"][:]]
        action_names = [_text(v) for v in h5["action/action_names"][:]]
        if state_names != action_names or set(used) - set(action_names):
            raise ValueError(f"Joint names differ from the embodiment: {path}")
        qpos = np.asarray(h5["robot/qpos"][:], dtype=np.float64)
        commanded = np.asarray(h5["action/commanded"][:], dtype=np.float64)
        n = len(qpos)
        steps = np.asarray(h5["time/sim_step"][:])
        wall = np.asarray(h5["time/timestamp_ns"][:])
        frame = np.asarray(h5["time/frame_index"][:])
        stride = int(h5["meta/step_stride"][()])
        dt = float(h5["meta/physics_dt"][()])
        if (qpos.shape != (n, len(state_names)) or commanded.shape != qpos.shape or len(steps) != n
                or not np.isclose(1 / (stride * dt), FPS) or np.any(np.diff(steps) <= 0)
                or not np.array_equal(frame, np.arange(n)) or np.any(np.diff(wall) <= 0)):
            raise ValueError(f"Expected an ordered 20 Hz recording: {path}")
        homing = int(h5["meta/homing_start_sim_step"][()])
        if homing <= 0:
            raise ValueError(f"Missing homing boundary: {path}")
        for cam in CAMERAS:
            if len(h5[f"cameras/{cam}/rgb"]) != n:
                raise ValueError(f"Camera length mismatch: {path}/{cam}")
        valid = np.asarray(h5["frame_valid"][:], bool) & np.asarray(h5["action/action_valid"][:], bool)
        valid &= np.isfinite(qpos).all(axis=1) & np.isfinite(commanded).all(axis=1) & (steps < homing)
        segments = valid_segments(valid, steps, stride, WINDOW)
        record.update(raw_frames=n, success=bool(h5["meta/success"][()]),
                      demo_eligible=bool(h5["meta/demo_eligible"][()]),
                      original_prompt=_text(h5["meta/instruction"][()]))
        if not segments:
            return dict(record, excluded="no valid 33-frame segment")
        record["camera_fk_audit"] = audit_wrist_cameras(h5, fk, qpos, state_names, valid)
        index = [state_names.index(name) for name in used]
        lo = np.array([limits[name][0] for name in used])
        hi = np.array([limits[name][1] for name in used])
        clipped = commanded.copy()
        clipped[:, index] = np.clip(commanded[:, index], lo, hi)
        selected = commanded[valid][:, index]
        outside = (selected < lo) | (selected > hi)
        correction = np.abs(clipped[valid][:, index] - selected)
        state = np.zeros((n, embodiment["raw_dim"]), np.float32)
        action = np.zeros((n, embodiment["raw_dim"]), np.float32)
        state[valid] = convert_rows(qpos[valid], state_names, fk, embodiment)
        action[valid] = convert_rows(clipped[valid], action_names, fk, embodiment)
        numeric = Path(task) / "episodes" / (path.stem + ".npz")
        (stage / "prepared" / numeric).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(stage / "prepared" / numeric, action=action, state=state, valid=valid, sim_step=steps)
        hist = np.zeros((len(sites), 256), np.int64)
        observation_hist = np.zeros(256, np.int64)
        active = np.zeros(len(sites), np.int64)
        maxima = np.zeros(len(sites), np.uint8)
        streams = []
        recorded_sites = {_text(v) for v in h5["robot/tactile/meta/site_names"][:]}
        if recorded_sites != set(sites):
            raise ValueError(f"Tacmap sites differ from the embodiment: {path}")
        for i, site in enumerate(sites):
            ds = h5[f"robot/tactile/tacmap/{site}"]
            if ds.shape != (n, 240, 240) or ds.dtype != np.uint8:
                raise ValueError(f"Native tacmap schema changed: {path}/{site}")
            stream = hashlib.sha256()
            for a, b in segments:
                for lo_row in range(a, b, 32):
                    x = ds[lo_row:min(lo_row + 32, b)]
                    stream.update(x.tobytes())
                    hist[i] += np.bincount(x.reshape(-1), minlength=256)
                    active[i] += np.count_nonzero(x.reshape(len(x), -1).any(axis=1))
                    maxima[i] = max(maxima[i], x.max())
                    if split == "train":
                        obs = np.stack([cv2.resize(v, (224, 224), interpolation=cv2.INTER_AREA) for v in x])
                        observation_hist += np.bincount(obs.reshape(-1), minlength=256)
            streams.append(stream.hexdigest())
        record.update(
            numeric=str(numeric), segments=segments, valid_frames=int(valid.sum()),
            clock=dict(physics_dt=dt, step_stride=stride, sim_step_first=int(steps[0]), sim_step_last=int(steps[-1]),
                       sim_step_sha256=hashlib.sha256(steps.tobytes()).hexdigest(),
                       timestamp_ns_sha256=hashlib.sha256(wall.tobytes()).hexdigest()),
            nonzero_sensor_frames=active.tolist(), max_u8=maxima.tolist(), selected_tacmap_sha256=streams,
            action_clip=dict(valid_rows=int(valid.sum()), outside_values=int(outside.sum()),
                             changed_values=int((correction > 1e-9).sum()),
                             changed_rows=int((correction > 1e-9).any(axis=1).sum()),
                             max_abs_correction_rad=float(correction.max(initial=0))),
            _outside_by_joint=outside.sum(axis=0).tolist(), _train_observation_histogram=observation_hist.tolist(),
        )
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed during conversion: {path}")
    record["numeric_sha256"] = sha256(stage / "prepared" / numeric)
    return record


def build_task(task, args) -> Path:
    source_root, assets = Path(args.source_root).resolve(), Path(args.assets_root).resolve()
    output = Path(args.output_root).resolve() / task
    if output.exists():
        raise FileExistsError(f"Release exists; releases are immutable: {output}")
    paths = sorted((source_root / task / SUBSET).glob("episode_*.hdf5"))
    if not paths:
        raise FileNotFoundError(source_root / task / SUBSET)
    scene_path = Path(args.scenes_dir) / f"{task}.yaml"
    scene = yaml.safe_load(scene_path.read_text())
    prompt = scene["description"].strip()
    active_map_path = assets / "active_dof_maps.yml"
    active_map = yaml.safe_load(active_map_path.read_text())
    with h5py.File(paths[0], "r") as h5:
        robot_key = _text(h5["meta/robot_key"][()])
        defs = {d["camera_id"]: d for d in json.loads(_text(h5["meta/camera_definitions"][()]))}
        sites = [_text(v) for v in h5["robot/tactile/meta/site_names"][:]]
    info = active_map["robots"][robot_key]
    raw_urdf = assets / info["urdf_path"].split("Bench2Dex/", 1)[1]
    stage = output.with_name(output.name + ".partial")
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "prepared").mkdir(parents=True)
    removed = []
    urdf = stage / "prepared" / "robot.urdf"
    urdf.write_text(sanitized_urdf_text(raw_urdf, info.get("name_sanitize"), removed))
    embodiment = derive_embodiment(robot_key, urdf, active_map,
                                   {s: defs[f"cam_wrist_{s}"]["parent_link"] for s in ("left", "right")}, sites)
    embodiment.update(source_urdf=str(raw_urdf), source_urdf_sha256=sha256(raw_urdf),
                      removed_duplicate_leaf_frames=removed)
    write_json(stage / "prepared" / "embodiment.json", embodiment)
    val_groups = split_groups([episode_group(p) for p in paths], args.val_fraction, args.seed)
    split_source = f"numpy default_rng({args.seed}).choice over sorted groups, val_fraction={args.val_fraction}"
    jobs = [(str(p), str(p.relative_to(source_root)), task, robot_key, str(urdf), embodiment,
             "val" if episode_group(p) in val_groups else "train", prompt, str(stage), task) for p in paths]
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(convert_episode, jobs):
            records.append(record)
            if len(records) % 20 == 0:
                print(f"{task}: converted {len(records)}/{len(jobs)}", flush=True)
    excluded = [dict(source=r["source"], reason=r["excluded"]) for r in records if "excluded" in r]
    records = [r for r in records if "excluded" not in r]
    if not any(r["split"] == "train" for r in records) or not any(r["split"] == "val" for r in records):
        raise ValueError(f"{task}: empty train or val split")
    # Action/state statistics: retained train rows only, rot6d pinned to identity.
    rows = {"eef": [], "eef_state": []}
    for r in records:
        if r["split"] == "train":
            with np.load(stage / "prepared" / r["numeric"]) as z:
                for key, name in (("eef", "action"), ("eef_state", "state")):
                    rows[key].extend(z[name][a:b] for a, b in r["segments"])
    stats = {key: _stats(np.concatenate(value)) for key, value in rows.items()}
    for block in stats.values():
        pin_rot6d_identity(block, embodiment["rot6d_raw_dims"])
    np.save(stage / "prepared" / "normalization_stats.npy", stats)
    shutil.copyfile(active_map_path, stage / "prepared" / "active_dof_maps.yml")
    shutil.copyfile(scene_path, stage / "prepared" / "scene.yaml")
    # Tactile pixel statistics, all train frames, all fingertips, equal pixel weight.
    hist = sum(np.asarray(r.pop("_train_observation_histogram"), np.int64) for r in records if r["split"] == "train")
    for r in records:
        r.pop("_train_observation_histogram", None)
    count = int(hist.sum())
    levels = np.arange(256, dtype=np.float64) / 255
    mean = float(hist @ levels / count)
    std = float(np.sqrt(hist @ (levels - mean) ** 2 / count))
    norm = {"mean": [2 * mean - 1] * 3, "std": [2 * std] * 3, "pre_scale": 2, "pre_bias": -1}
    outside_by_joint = np.sum([r.pop("_outside_by_joint") for r in records], axis=0)
    used = [n for s in ("left", "right") for n in embodiment["sides"][s]["arm_joints"] + embodiment["sides"][s]["hand_joints"]]
    report = {split: dict(episodes=sum(r["split"] == split for r in records),
                          source_groups=len({r["group"] for r in records if r["split"] == split}),
                          windows=sum(b - a - 32 for r in records if r["split"] == split for a, b in r["segments"]))
              for split in ("train", "val")}
    prepared_manifest = dict(
        schema="bench2dex_pertask_prepared_v1", task_names=[task], robot_key=robot_key, source_root=str(source_root),
        source_subset=SUBSET, num_frames=WINDOW, fps=FPS, raw_dim=embodiment["raw_dim"], unify_dim=80,
        unify_action_map=embodiment["unify_action_map"], embodiment="embodiment.json",
        camera_layout=list(CAMERAS), rgb_row_offset=0,
        alignment="state[t], commanded[t:t+32], RGB[t:t+33:4]; no action shift",
        prompt_source=str(scene_path.resolve()), seed=args.seed, val_fraction=args.val_fraction,
        split_source=split_source,
        stats_path="normalization_stats.npy", stats_fit_split="train", action_label_processing=LABEL_PROCESSING,
        eligibility="every replay-generalization episode with a valid 33-frame window; meta/success is recorded but "
                    "not used (it is False for audited-successful Sharpa demonstrations)",
        report=report, excluded=excluded,
        episodes=[{k: r[k] for k in ("source", "numeric", "group", "split", "task_name", "segments", "raw_frames",
                                      "valid_frames", "prompt", "original_prompt", "success", "demo_eligible",
                                      "camera_fk_audit")} for r in records],
    )
    write_json(stage / "prepared" / "manifest.json", prepared_manifest)
    write_json(stage / "prepared" / "report.json", report)
    audit = dict(
        status="passed", processing=LABEL_PROCESSING, source_hdf5_immutable=True, episodes=len(records),
        valid_rows=sum(r["action_clip"]["valid_rows"] for r in records),
        raw_action_outside_limit_values=sum(r["action_clip"]["outside_values"] for r in records),
        changed_values=sum(r["action_clip"]["changed_values"] for r in records),
        changed_rows=sum(r["action_clip"]["changed_rows"] for r in records),
        max_abs_correction_rad=max(r["action_clip"]["max_abs_correction_rad"] for r in records),
        outside_by_joint=dict(zip(used, outside_by_joint.tolist())), urdf_sha256=sha256(urdf),
        camera_fk_audit_max_position_error_m=max(
            r["camera_fk_audit"][c]["best"]["max_position_error_m"] for r in records
            for c in ("cam_wrist_left", "cam_wrist_right")),
        note="robot/qpos is unchanged; only arm and active hand commands are clipped before FK",
    )
    write_json(stage / "action_audit.json", audit)
    sensors = len(embodiment["tacmap_sites"])
    meta = dict(
        schema=SCHEMA, task_name=task, robot_key=robot_key, builder_sha256=sha256(__file__),
        codec="tactile_intensity_v1", storage="existing_hdf5_no_pixel_copy",
        source_root=str(source_root), prepared_root="prepared", source_manifest="prepared/manifest.json",
        source_manifest_sha256=sha256(stage / "prepared" / "manifest.json"),
        action_stats="prepared/normalization_stats.npy",
        action_stats_sha256=sha256(stage / "prepared" / "normalization_stats.npy"),
        embodiment=embodiment, unify_action_map=embodiment["unify_action_map"],
        site_names=embodiment["tacmap_sites"], region_names=embodiment["tactile_regions"],
        sensor_names=["bench2dex_sim"] * sensors, encoder_names=["SharpaWave"] * sensors,
        native_hw=[240, 240], observation_hw=[224, 224], label_hw=[32, 32], fps=FPS,
        history_rows=[-3, -2, -1, 0], future_rows=list(range(2, 17, 2)),
        clock="simulation steps; timestamp_ns is recording wall clock, not the sampling clock",
        orientation="named HDF5 sensor maps unchanged; no extra flip/rotation",
        observation_resize="opencv INTER_AREA uint8 /255", label_resize="torch area float32 /255",
        normalization_file="normalization.json", training_modality="video_action_tactile",
        action_label_processing=LABEL_PROCESSING,
        episodes={r["source"]: {k: r[k] for k in (
            "stamp", "sha256", "numeric", "numeric_sha256", "split", "task_name", "group", "raw_frames",
            "valid_frames", "segments", "clock", "nonzero_sensor_frames", "max_u8", "selected_tacmap_sha256",
            "prompt", "action_clip")} for r in records},
    )
    write_json(stage / "manifest.json", meta)
    write_json(stage / "normalization.json", dict(
        source="bench2dex_sim", encoder="SharpaWave", fit_split="train", task=task,
        population="all selected train frames, all fingertip sites and all 224x224 pixels; equal pixel weight",
        observation_resize="opencv INTER_AREA uint8, then /255", pixel_count=count, mean_01=mean, std_01=std,
        model_normalization=norm, histogram=hist.tolist()))
    overrides = {"model": {"architecture": {"tactile": {
        "fps": FPS, "history": 4, "future_stride": 2, "future_frames": 8,
        "observation_encoder": {"source_to_encoder": {"bench2dex_sim": ["SharpaWave"]},
                                "normalizations": {"bench2dex_sim": {"SharpaWave": norm}}}}}}}
    write_json(stage / "model_data_overrides.json", overrides)
    unify = "[" + ",".join(embodiment["unify_action_map"]) + "]"
    write_json(stage / "train_overrides.json", dict(
        note="Hydra overrides for experiment/posttrain_sim/bench2dex_phase2; paths assume this release stays here.",
        overrides=[
            f"dataloader.manifest_path={output / 'manifest.json'}",
            f"dataloader.task_name={task}",
            f"dataloader.unify_action_map={unify}",
            f"dataloader.unify_state_map={unify}",
            "model.architecture.tactile.observation_encoder.normalizations.bench2dex_sim.SharpaWave.mean="
            f"[{norm['mean'][0]!r},{norm['mean'][1]!r},{norm['mean'][2]!r}]",
            "model.architecture.tactile.observation_encoder.normalizations.bench2dex_sim.SharpaWave.std="
            f"[{norm['std'][0]!r},{norm['std'][1]!r},{norm['std'][2]!r}]",
        ]))
    write_json(stage / "reader_config.json", {"type": "bench2dex_touchwam_native", "manifest_path": str(output / "manifest.json"),
                                              "task_name": task, "seed": args.seed, "height": 384, "width": 320,
                                              "normalize_mode": "min-max", "source_kind": "robot",
                                              "expected_modalities": ["video_action_tactile"]})
    write_json(stage / "validation.json", dict(
        status="passed", task=task, robot_key=robot_key, episodes=len(records), excluded=len(excluded),
        report=report, groups_disjoint=True, source_full_sha256_recorded=True, all_selected_native_pixels_read=True,
        camera_fk_audit="passed", normalization_val_frames=0, pixel_bytes_written=0, rgb_action_bytes_copied=0,
        full_model_training_validated=False, closed_loop_evaluation_validated=False))
    files = ["manifest.json", "normalization.json", "model_data_overrides.json", "train_overrides.json",
             "action_audit.json", "validation.json", "reader_config.json"]
    write_json(stage / "READY.json", dict(schema=SCHEMA, files={name: sha256(stage / name) for name in files}))
    stage.rename(output)
    print(json.dumps(dict(task=task, robot=robot_key, output=str(output), report=report, excluded=len(excluded),
                          tactile_mean_01=mean, tactile_std_01=std,
                          reference=audit.get("reference_comparison")), ensure_ascii=False), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs="+", required=True, help="Scene names, or 'all' for every task under --source-root")
    parser.add_argument("--source-root", required=True, help="teleopdata/dataset with <task>/replay-generalization")
    parser.add_argument("--assets-root", required=True, help="Directory with active_dof_maps.yml and Robots_p/")
    parser.add_argument("--scenes-dir", required=True, help="Bench2Dex scenes/ (task prompts and budgets)")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tasks = args.task
    if tasks == ["all"]:
        tasks = sorted(p.name for p in Path(args.source_root).iterdir() if (p / SUBSET).is_dir())
    for task in tasks:
        build_task(task, args)


if __name__ == "__main__":
    main()
