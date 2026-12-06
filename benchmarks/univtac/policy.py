"""TouchWAM observations and bounded EEF -> joint control for UniVTAC.

Isaac Sim is deliberately not imported here: the observation, history and
kinematic contracts can be checked on CPU before starting the simulator.
"""

from __future__ import annotations

from collections import deque
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from touchwam.data.utils.franka_kinematics import ARM_JOINT_NAMES, FrankaKinematics


class InverseKinematicsError(RuntimeError):
    """An EEF prediction cannot be executed within the URDF joint limits."""


def rotation_from_6d(value):
    """Project the two column vectors used by training to a proper rotation."""
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("Rotation must contain six finite column-vector values")
    first, second = value[:3], value[3:]
    first_norm, second_norm = np.linalg.norm(first), np.linalg.norm(second)
    if min(first_norm, second_norm) < 1e-8:
        raise ValueError("Degenerate zero-length rotation column")
    first = first / first_norm
    second = second - np.dot(first, second) * first
    if np.linalg.norm(second) / second_norm < 1e-5:
        raise ValueError("Degenerate parallel rotation columns")
    second = second / np.linalg.norm(second)
    return np.column_stack((first, second, np.cross(first, second)))


class FrankaInverseKinematics:
    """Match TouchWAM's bounded, warm-started Panda IK controller.

    The target is the absolute ``panda_hand`` pose in ``panda_link0``; no
    sensor-dependent gripper-center translation is introduced. Execution uses
    UniVTAC's existing qpos interface, which advances one simulator step.
    Each target stays within 0.35 rad of the measured joints by default, while
    the previous accepted solution seeds the next solve within those bounds.
    """

    def __init__(self, kinematics, *, position_tolerance=0.002, rotation_tolerance=0.02,
                 max_nfev=100, max_joint_step=0.35):
        self.kinematics = kinematics
        self.position_tolerance = float(position_tolerance)
        self.rotation_tolerance = float(rotation_tolerance)
        self.max_nfev = int(max_nfev)
        self.max_joint_step = float(max_joint_step)
        if not np.isfinite([self.position_tolerance, self.rotation_tolerance, self.max_joint_step]).all() or min(
            self.position_tolerance, self.rotation_tolerance, self.max_joint_step
        ) <= 0:
            raise ValueError("IK tolerances and maximum joint step must be positive and finite")
        if self.max_nfev < 1:
            raise ValueError("IK iteration limit must be positive")
        joints = {j.get("name"): j for j in ET.fromstring(kinematics.urdf_path.read_bytes()).findall("joint")}
        limits = []
        for name in ARM_JOINT_NAMES:
            limit = joints[name].find("limit")
            if limit is None or limit.get("lower") is None or limit.get("upper") is None:
                raise ValueError(f"URDF joint {name} has no finite bounds")
            limits.append([float(limit.get("lower")), float(limit.get("upper"))])
        bounds = np.asarray(limits)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("Invalid arm joint limits in URDF")
        self.lower, self.upper = bounds.T
        self._previous = None

    def reset(self):
        self._previous = None

    def transform(self, arm_joints):
        """Use float64 FK so the solver's finite differences are not quantized."""
        arm = np.asarray(arm_joints, dtype=np.float64)
        if arm.shape != (7,) or not np.isfinite(arm).all():
            raise ValueError("Arm state must contain seven finite joint positions")
        transform = np.eye(4)
        for origin, axis, index in self.kinematics._chain:
            transform = transform @ origin
            if index is not None:
                transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(arm[index] * axis).as_matrix()
        return transform

    def solve(self, action, measured_joint8):
        action = np.asarray(action, dtype=np.float64)
        joints = np.asarray(measured_joint8, dtype=np.float64)
        if action.shape != (10,) or not np.isfinite(action).all():
            raise ValueError("Deploy must return one unnormalized absolute EEF10 action")
        if joints.shape != (8,) or not np.isfinite(joints).all():
            raise ValueError("IK requires eight finite measured joint values")
        target_rotation = rotation_from_6d(action[3:9])
        # Permit only the same small measured-state integration overshoot as
        # TouchWAM; returned targets remain inside the actual URDF joint limits.
        if np.any(joints[:7] < self.lower - 1e-3) or np.any(joints[:7] > self.upper + 1e-3):
            raise InverseKinematicsError("Observed arm state is outside the Panda URDF joint limits")
        lower = np.maximum(self.lower, joints[:7] - self.max_joint_step)
        upper = np.minimum(self.upper, joints[:7] + self.max_joint_step)
        reference = joints[:7]
        seed = reference if self._previous is None else self._previous
        seed = np.clip(seed, lower + 1e-10, upper - 1e-10)

        def residual(arm):
            pose = self.transform(arm)
            position = pose[:3, 3] - action[:3]
            orientation = Rotation.from_matrix(target_rotation @ pose[:3, :3].T).as_rotvec()
            return np.concatenate((position, 0.2 * orientation, 1e-4 * (arm - reference)))

        result = least_squares(residual, seed, bounds=(lower, upper), max_nfev=self.max_nfev,
                               ftol=1e-10, xtol=1e-10, gtol=1e-10)
        pose = self.transform(result.x)
        position_error = np.linalg.norm(pose[:3, 3] - action[:3])
        rotation_error = Rotation.from_matrix(target_rotation @ pose[:3, :3].T).magnitude()
        if (not np.isfinite(result.x).all() or position_error > self.position_tolerance
                or rotation_error > self.rotation_tolerance):
            raise InverseKinematicsError(
                f"IK rejected target: position error {position_error:.6f} m, "
                f"rotation error {rotation_error:.6f} rad (solver status {result.status}, "
                f"max_joint_step={self.max_joint_step} rad)"
            )
        finger = self.kinematics.gripper_closed + (np.clip(action[9], -1, 1) + 1) * 0.5 * (
            self.kinematics.gripper_open - self.kinematics.gripper_closed
        )
        self._previous = result.x.copy()
        return np.r_[result.x, finger].astype(np.float32)


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _rgb(value, name):
    value = _numpy(value)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3 or min(value.shape[:2]) < 1:
        raise ValueError(f"{name} must be a nonempty uint8 RGB image in HWC order")
    return Image.fromarray(value)


class UniVTACObservationAdapter:
    """Match the training camera, tactile, prompt and raw proprio contracts."""

    def __init__(self, cfg, kinematics, *, source_fps):
        from omegaconf import OmegaConf
        from touchwam.data.univtac import (
            CAMERA_LAYOUT, TACTILE_ENCODER, TACTILE_REGIONS, TACTILE_SENSOR, UNIFIED_TACTILE_ENCODER,
            tactile_time_offsets,
        )
        from touchwam.data.utils.unify_action import parse_unify_spec

        self.cfg, self.kinematics = cfg, kinematics
        self.dl = cfg.dataloader
        self.spec = OmegaConf.to_container(cfg.model.architecture.tactile, resolve=True)
        if getattr(self.dl, "modality", None) != "visuotactile":
            raise ValueError("UniVTAC evaluation requires a checkpoint fine-tuned with tactile inputs")
        if tuple(self.dl.camera_layout) != tuple(CAMERA_LAYOUT) or not self.dl.multiview:
            raise ValueError("UniVTAC checkpoint camera layout must match the training adapter")
        self.action_mode = getattr(self.dl, "action_mode", "eef")
        if self.action_mode not in ("eef", "eef_base_delta"):
            raise ValueError(f"Unsupported UniVTAC action mode {self.action_mode!r}")
        expected = np.arange(10) if self.action_mode == "eef_base_delta" else np.arange(34, 44)
        action_map = parse_unify_spec(self.dl.unify_action_map)
        state_spec = getattr(self.dl, "unify_state_map", None)
        if (not self.dl.unify_action or not np.array_equal(expected, action_map)
                or (state_spec is not None and not np.array_equal(expected, parse_unify_spec(state_spec)))):
            raise ValueError(f"UniVTAC {self.action_mode} requires action and proprio slots {expected[0]}:{expected[-1]+1}")
        if TACTILE_SENSOR not in self.spec["sensor_names"]:
            raise ValueError("Checkpoint is missing its UniVTAC tactile source identity; fine-tune it first")
        if not self.spec.get("rgb_enabled") or not set(TACTILE_REGIONS) <= set(self.spec["region_names"]):
            raise ValueError("Checkpoint must support both UniVTAC gripper RGB regions")
        frontend = self.spec.get("observation_encoder", {})
        self.streaming_touch = frontend.get("kind") == "unified_tactile_v1"
        self.encoder_name = (UNIFIED_TACTILE_ENCODER if self.streaming_touch else
                             str(getattr(self.dl, "tactile_encoder_name", TACTILE_ENCODER)))
        self.encoder_names = [item["name"] for item in frontend.get("sensors", [])]
        if self.encoder_name not in self.encoder_names:
            raise ValueError(f"Checkpoint is missing tactile frontend {self.encoder_name!r}")
        self.observation_size = frontend.get("image_size", 224)
        self.history = int(self.spec["history"])
        self.fps = float(source_fps)
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("UniVTAC dataset source FPS must be positive")
        self.history_times, self.future_times = tactile_time_offsets(
            self.history, int(self.spec["future_frames"]), int(self.spec["future_stride"]), float(self.spec["fps"]),
            dataset_fps=self.fps if self.streaming_touch else None,
        )
        max_samples = int(np.ceil((self.history - 1) / self.spec["fps"] * self.fps)) + 3
        self.frames = deque(maxlen=max_samples)
        self.tick = 0

    def reset(self):
        self.frames.clear()
        self.tick = 0

    def encode(self, observation, instruction):
        import torch
        from touchwam.data.univtac import (
            CAMERAS, TACTILE_CAMERAS, TACTILE_REGIONS, TACTILE_SENSOR,
            build_tactile_frame, compose_observation, select_tactile_times,
        )
        from touchwam.data.transforms.multiview import format_prompt_for_inference
        from touchwam.tactile.regions import RGB_CODEC, collate_regions

        try:
            head = _rgb(observation["observation"]["head"]["rgb"], "head RGB")
            wrist = _rgb(observation["observation"]["wrist"]["rgb"], "wrist RGB")
            tactile = {
                TACTILE_CAMERAS[0]: _rgb(observation["tactile"]["left_tactile"]["rgb_marker"], "left tactile RGB"),
                TACTILE_CAMERAS[1]: _rgb(observation["tactile"]["right_tactile"]["rgb_marker"], "right tactile RGB"),
            }
            joints = _numpy(observation["embodiment"]["joint"])
        except KeyError as error:
            raise ValueError(f"Required UniVTAC observation is missing: {error}") from error
        if joints.ndim != 1 or joints.shape[0] not in (8, 9):
            raise ValueError("UniVTAC joint observation must contain seven arm joints and one/two fingers")
        raw_state = self.kinematics.to_eef10(joints[:8])
        size = int(self.spec["rgb_map_size"])
        timestamp = self.tick / self.fps
        self.frames.append((timestamp, build_tactile_frame(tactile, size=size),
                            build_tactile_frame(tactile, size=self.observation_size, as_uint8=self.streaming_touch)))
        # Same causal hold as the dataset: never use a packet newer than the
        # requested history timestamp, including at episode start.
        maps = torch.zeros(self.history, 2, 3, size, size)
        observation_maps = self.frames[-1][2].new_zeros((self.history, *self.frames[-1][2].shape))
        valid = torch.zeros(self.history, 2, dtype=torch.bool)
        times = np.asarray([frame[0] for frame in self.frames])
        indices, history_valid, _, _ = select_tactile_times(
            timestamp, times, self.history_times, self.future_times,
            max_age_s=1.5 / self.fps, future_tolerance_s=0.51 / self.fps,
        )
        for i, (index, observed) in enumerate(zip(indices, history_valid)):
            if observed:
                maps[i], observation_maps[i] = self.frames[index][1:]
                valid[i] = True
        sample = {
            "tactile_maps": maps, "tactile_valid": valid,
            "tactile_codec": RGB_CODEC, "tactile_region_names": list(TACTILE_REGIONS),
            "tactile_layout_present": torch.ones(2, dtype=torch.bool),
            "tactile_sensor_names": [TACTILE_SENSOR] * 2,
            "tactile_observation_maps": observation_maps,
            "tactile_observation_spatial_valid": torch.ones(2, 1, *observation_maps.shape[-2:], dtype=torch.bool),
            "tactile_encoder_names": [self.encoder_name] * 2,
        }
        packet = collate_regions([sample], map_size=size, history=self.history,
                                 future_frames=int(self.spec["future_frames"]),
                                 region_names=self.spec["region_names"], sensor_names=self.spec["sensor_names"],
                                 codec=RGB_CODEC, observation_map_size=self.observation_size,
                                 encoder_names=self.encoder_names)
        packet = {key: value for key, value in packet.items() if not key.startswith("future_")}
        if self.streaming_touch:
            packet["future_tactile_times_s"] = torch.tensor(self.future_times, dtype=torch.float32)
        image = compose_observation({CAMERAS[0]: head, CAMERAS[1]: wrist}, modality="visuotactile",
                                    height=int(self.dl.height), width=int(self.dl.width))
        self.tick += 1
        return dict(image=image, prompt=format_prompt_for_inference(instruction), state=raw_state,
                    timestamp_s=timestamp, tactile_codec=RGB_CODEC, **packet)


class Policy:
    """UniVTAC-compatible ``eval/reset/close`` policy backed by local TouchWAM."""

    def __init__(self, args):
        from omegaconf import OmegaConf
        from touchwam.serving.model_loader import load_from_checkpoint_dir
        from touchwam.serving.server import merge_deploy_cfg
        from touchwam.serving.engine import JointInferenceEngine
        from touchwam.serving.executors import resolve_execution_config
        from touchwam.serving.policy import TouchWAMPolicy

        device = args.get("device", "cuda:0")
        text_encoder_device = args.get("text_encoder_device")
        prompt_embed_file = args.get("prompt_embed_file")
        # The loader keeps UMT5 and the unused video decoder off the GPU from the
        # start: a full-model load on CUDA already exceeds a 24 GiB card.
        cfg, architecture = load_from_checkpoint_dir(
            str(args["checkpoint"]), device=device, ckpt_name=args.get("checkpoint_name"),
            text_encoder_device=text_encoder_device, prompt_embed_file=prompt_embed_file,
            offload_vae_decoder=True,
        )
        self.placement = dict(device=device, text_encoder_device=text_encoder_device,
                              prompt_embed_file=prompt_embed_file, decoder_offloaded=True)
        deploy = OmegaConf.create({
            "inference": {"denoise_steps": int(args.get("denoise_steps", 10)), "denoise_mode": "sync",
                          "inference_mode": "sync", "inference_horizon": int(args.get("inference_horizon", 8))},
            "optimization": {"decode_video": False, "dit_cache": {"enabled": False},
                             "compile": {"enabled": False}, "prompt_embed_file": prompt_embed_file},
        })
        self.cfg = merge_deploy_cfg(cfg, deploy)
        urdf = args.get("urdf") or cfg.dataloader.urdf_path
        self.kinematics = FrankaKinematics(urdf, ee_link=getattr(cfg.dataloader, "ee_link", "panda_hand"),
                                          gripper_open=float(getattr(cfg.dataloader, "gripper_open", 0.039)),
                                          gripper_closed=float(getattr(cfg.dataloader, "gripper_closed", 0)))
        source_fps = args.get("dataset_fps")
        if source_fps is None:
            from touchwam.data.utils.stats_io import load_stats_dict, resolve_normalization_stats_path

            stats_path = resolve_normalization_stats_path(args["checkpoint"])
            if stats_path is None:
                raise FileNotFoundError(
                    f"Missing normalization_stats.json (or .npy) in checkpoint: {args['checkpoint']}"
                )
            stats = load_stats_dict(stats_path)
            source_fps = stats["univtac_metadata"]["source_fps"]
        self.adapter = UniVTACObservationAdapter(self.cfg, self.kinematics, source_fps=source_fps)
        self.ik = FrankaInverseKinematics(self.kinematics)
        self.model = TouchWAMPolicy(JointInferenceEngine(self.cfg, architecture=architecture), self.cfg,
                               execution_config=resolve_execution_config(self.cfg))
        self._absolute_actions = deque()

    def eval(self, task, observation):
        import torch
        encoded = self.adapter.encode(observation, task.instruction)
        if self.adapter.action_mode == "eef_base_delta":
            from touchwam.data.univtac_actions import compose_actions

            if not self._absolute_actions:
                relative_actions = self.model.predict_chunk(encoded)
                self._absolute_actions.extend(compose_actions(relative_actions, encoded["state"]))
            action = self._absolute_actions.popleft()
        else:
            action = self.model.predict_action(encoded)
        qpos = self.ik.solve(action, _numpy(observation["embodiment"]["joint"])[:8])
        execution_ok, success = task.take_action(torch.as_tensor(qpos, device=task.device), action_type="qpos")
        if not execution_ok:
            raise RuntimeError("UniVTAC rejected the joint command")
        return bool(success)

    def reset(self):
        self._absolute_actions = deque()
        self.adapter.reset()
        self.ik.reset()
        self.model.reset()

    def close(self):
        self.model.shutdown()

    def release_episode_memory(self):
        """Drop completed-episode tensors, including VAE features left by OOM."""
        import gc
        import torch
        self.reset()
        vae = self.model.engine.architecture.video_backbone.vae
        vae.model.clear_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
