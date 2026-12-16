"""Native RGB + named joints (+ live tacmaps for TouchWAM) -> model service -> absolute joint targets.

No simulator imports: this adapter runs in the Isaac environment.
The model server owns normalization and its receding-horizon action buffer.
"""

from __future__ import annotations

import json
from collections import deque
import logging
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.optimize._numdiff import _adjust_scheme_to_bounds, _compute_absolute_step
from scipy.spatial.transform import Rotation

from benchmarks.bench2dex.runtime import TOUCHWAM_VERSION
from benchmarks.utils.client import build_payload, encode_numpy_b64
from benchmarks.utils.transport import WSPolicyClient
from touchwam.kinematics import URDFKinematics, pose9

LOG = logging.getLogger(__name__)
ROBOT = "multi_iiwa7_with_sharpa"
ENDS = ("left_hand_C_MC", "multi_right_hand_C_MC")
ARMS = ([f"A{i}" for i in range(1, 8)], [f"multi_A{i}" for i in range(1, 8)])
CAMERAS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right")


def default_sharpa_embodiment(active_map):
    """Embodiment record of a Sharpa export that carries no embodiment metadata."""
    active = yaml.safe_load(Path(active_map).read_text())["robots"][ROBOT]["active_joint_names"]
    hands = [[n for n in active if n.startswith(p)] for p in ("left_", "multi_right_")]
    if [len(h) for h in hands] != [20, 20] or len(set(active)) != 54:
        raise ValueError("Expected dual iiwa7 + 40 active Sharpa finger joints")
    return dict(robot_key=ROBOT, root_link="link_0", hand_dofs=[20, 20], raw_dim=58,
                sides={side: dict(end_link=end, arm_joints=arm, hand_joints=hand)
                       for side, end, arm, hand in zip(("left", "right"), ENDS, ARMS, hands)})


def rotation_from_6d(value):
    """Gram-Schmidt, interpreting the two vectors as matrix COLUMNS."""
    a, b = np.asarray(value, dtype=np.float64).reshape(2, 3)
    if not np.isfinite(value).all() or np.linalg.norm(a) < 1e-8:
        raise ValueError("Nonfinite or degenerate rotation6d")
    x = a / np.linalg.norm(a)
    y = b - x * np.dot(x, b)
    if np.linalg.norm(y) < 1e-8:
        raise ValueError("Collinear rotation6d columns")
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


class DexKinematics:
    """Same FK as training, bounded local IK with continuous redundant posture.

    ``embodiment`` (from the export metadata) names each side's arm chain, hand base
    link and active hand joints; the raw action is ``[L pose9, L hand, R pose9, R hand]``.
    """

    def __init__(self, urdf, active_map, *, embodiment=None, command_limits=None):
        if embodiment is None:
            embodiment = default_sharpa_embodiment(active_map)
        self.robot_key = embodiment["robot_key"]
        self.fk = URDFKinematics(urdf, embodiment["root_link"])
        sides = [embodiment["sides"][side] for side in ("left", "right")]
        self.arms = tuple(list(side["arm_joints"]) for side in sides)
        self.ends = tuple(side["end_link"] for side in sides)
        self.hands = tuple(list(side["hand_joints"]) for side in sides)
        self.offsets = (0, 9 + len(self.hands[0]))
        self.raw_dim = 18 + len(self.hands[0]) + len(self.hands[1])
        if embodiment.get("raw_dim", self.raw_dim) != self.raw_dim:
            raise ValueError("Embodiment raw_dim differs from its hand joints")
        active = yaml.safe_load(Path(active_map).read_text())["robots"][self.robot_key]["active_joint_names"]
        self.active = list(active)
        used = [n for arm, hand in zip(self.arms, self.hands) for n in arm + hand]
        if len(set(used)) != len(used) or set(used) != set(active):
            raise ValueError("Embodiment arm/hand joints must cover the active joints exactly once")
        self.limits = {}
        for joint in ET.parse(urdf).getroot().findall("joint"):
            limit = joint.find("limit")
            if limit is not None:
                self.limits[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
        # Some recorded position commands exceed physical stops. Training FK
        # encodes those raw commands, so bounded physical IK alone cannot invert
        # them. Optional TRAIN-only command bounds allow reconstruction before
        # clipping the emitted joint targets to the unchanged physical limits.
        self.command_limits = dict(self.limits)
        for name, bounds in (command_limits or {}).items():
            if name not in {n for arm in self.arms for n in arm}:
                raise ValueError(f"Unexpected arm command limit: {name}")
            bounds = np.asarray(bounds, dtype=float)
            physical = self.limits[name]
            if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                    or bounds[0] > physical[0] or bounds[1] < physical[1]):
                raise ValueError(f"Command limits must contain physical limits: {name}")
            self.command_limits[name] = tuple(bounds)
        self.last_command = None
        self.last_ik_command = None
        self.ik_failures = 0
        self.projected_arm_targets = 0
        self.last_diagnostics = []
        # TOUCHWAM_BATCHED_IK=0 restores scipy's per-point finite-difference Jacobian.
        self.batched_jacobian = os.environ.get("TOUCHWAM_BATCHED_IK", "1") == "1"

    def _validate(self, q, names):
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (len(names),) or not np.isfinite(q).all() or len(set(names)) != len(names):
            raise ValueError("Expected finite qpos with unique corresponding joint names")
        missing = set(self.active) - set(names)
        if missing:
            raise ValueError(f"Missing active joints: {sorted(missing)}")
        return dict(zip(names, q))

    def state(self, q, names):
        values = self._validate(q, names)
        parts = []
        for end, hand in zip(self.ends, self.hands):
            parts.extend((pose9(self.fk.forward(np.asarray(q)[None], names, end))[0], [values[n] for n in hand]))
        return np.concatenate(parts).astype(np.float32)

    def reset(self):
        self.last_command = None
        self.last_ik_command = None
        self.ik_failures = 0
        self.projected_arm_targets = 0
        self.last_diagnostics = []

    def joint_action(self, action, q, names):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.raw_dim,) or not np.isfinite(action).all():
            raise ValueError(f"Expected physical raw{self.raw_dim} action, got {action.shape}")
        measured = self._validate(q, names)
        # Disabled joints are zero command targets, matching replay/training.
        command = dict.fromkeys(names, 0.0)
        ik_command = dict(command)
        diagnostics = []
        for side, (arm, end, hand, offset) in enumerate(zip(self.arms, self.ends, self.hands, self.offsets)):
            seed_values = self.last_command if self.last_command is not None else measured
            lo, hi = np.array([self.limits[n] for n in arm]).T
            seed = np.clip([seed_values[n] for n in arm], lo + 1e-7, hi - 1e-7)
            projected = False
            try:
                target_r = rotation_from_6d(action[offset + 3 : offset + 9])
                target_p = action[offset : offset + 3]

                def error(q_arm, regularize=True):
                    t = self.fk.forward(q_arm[None], arm, end)[0]
                    pose_error = np.r_[
                        t[:3, 3] - target_p, 0.25 * Rotation.from_matrix(target_r @ t[:3, :3].T).as_rotvec()
                    ]
                    return np.r_[pose_error, 0.001 * (q_arm - seed)] if regularize else pose_error

                def error_rows(q_rows):
                    # error() of every row, with one batched FK call.
                    t = self.fk.forward(q_rows, arm, end)
                    rot = Rotation.from_matrix(target_r[None] @ np.swapaxes(t[:, :3, :3], 1, 2)).as_rotvec()
                    return np.concatenate((t[:, :3, 3] - target_p, 0.25 * rot, 0.001 * (q_rows - seed)), axis=1)

                def jacobian_for(bounds):
                    # scipy's 2-point finite difference (its own step and bound rules, see
                    # scipy.optimize._numdiff._dense_difference), with the perturbed points
                    # evaluated in one batched call instead of one FK call per joint.
                    if not self.batched_jacobian:
                        return "2-point"
                    lb, ub = (np.asarray(b, dtype=np.float64) for b in bounds)

                    def jacobian(x0):
                        f0 = np.atleast_1d(error(x0))
                        h = _compute_absolute_step(None, x0, f0, "2-point")
                        h, _ = _adjust_scheme_to_bounds(x0, h, 1, "1-sided", lb, ub)
                        points = np.repeat(x0[None], x0.size, axis=0)
                        points[np.arange(x0.size), np.arange(x0.size)] += h
                        dx = points[np.arange(x0.size), np.arange(x0.size)] - x0
                        return ((error_rows(points) - f0) / dx[:, None]).T

                    return jacobian

                result = least_squares(error, seed, jac=jacobian_for((lo, hi)), bounds=(lo, hi), max_nfev=60,
                                       ftol=1e-7, xtol=1e-7, gtol=1e-7)
                residual = error(result.x, regularize=False)
                position_error = float(np.linalg.norm(residual[:3]))
                rotation_error = float(np.linalg.norm(residual[3:]) / 0.25)
                accepted = position_error <= 0.005 and rotation_error <= 0.05
                command_lo, command_hi = np.array([self.command_limits[n] for n in arm]).T
                if not accepted and (np.any(command_lo < lo) or np.any(command_hi > hi)):
                    previous_raw = self.last_ik_command or measured
                    raw_seed = np.clip([previous_raw[n] for n in arm], command_lo + 1e-7, command_hi - 1e-7)
                    reconstructed = least_squares(
                        error, raw_seed, jac=jacobian_for((command_lo, command_hi)), bounds=(command_lo, command_hi),
                        max_nfev=100, ftol=1e-7, xtol=1e-7, gtol=1e-7,
                    )
                    raw_residual = error(reconstructed.x, regularize=False)
                    raw_position_error = float(np.linalg.norm(raw_residual[:3]))
                    raw_rotation_error = float(np.linalg.norm(raw_residual[3:]) / 0.25)
                    if raw_position_error <= 0.005 and raw_rotation_error <= 0.05:
                        result = reconstructed
                        position_error, rotation_error = raw_position_error, raw_rotation_error
                        accepted = True
                        projected = bool(np.any(result.x < lo) or np.any(result.x > hi))
                solution = result.x if accepted else seed
            except ValueError:
                accepted = False
                solution = seed
                position_error = rotation_error = float("inf")
            if not accepted:
                self.ik_failures += 1
                if self.ik_failures <= 5 or self.ik_failures % 100 == 0:
                    LOG.warning(
                        "IK held arm %s (pos=%.4fm, rot=%.4frad); failures=%s",
                        side,
                        position_error,
                        rotation_error,
                        self.ik_failures,
                    )
            ik_command.update(zip(arm, solution))
            command.update(zip(arm, np.clip(solution, lo, hi)))
            if projected:
                self.projected_arm_targets += 1
                if self.projected_arm_targets <= 5 or self.projected_arm_targets % 100 == 0:
                    LOG.info("Reconstructed raw arm %s command and clipped to physical limits; projections=%s",
                             side, self.projected_arm_targets)
            for name, value in zip(hand, action[offset + 9 : offset + 9 + len(hand)], strict=True):
                command[name] = float(np.clip(value, *self.limits[name]))
            diagnostics.append(
                {"accepted": accepted, "position_error_m": position_error, "rotation_error_rad": rotation_error,
                 "projected_to_physical_limits": projected}
            )
        self.last_command = command
        self.last_ik_command = ik_command
        self.last_diagnostics = diagnostics
        return np.asarray([command[n] for n in names], dtype=np.float32)


# Alias used by the Sharpa evaluation entry points.
SharpaKinematics = DexKinematics


class TouchWAMPolicy:
    uses_raw_observation = True
    returns_action_chunks = False

    def __init__(self, assets_dir, *, url="ws://127.0.0.1:8848", smoke_hold=False, client=None):
        assets = Path(assets_dir)
        self.smoke_hold = smoke_hold
        metadata = json.loads((assets / "benchmark_metadata.json").read_text())
        self.kinematics = DexKinematics(
            assets / "robot.urdf", assets / "active_dof_maps.yml",
            embodiment=metadata.get("embodiment"), command_limits=metadata.get("arm_command_limits"),
        )
        self.robot_key = self.kinematics.robot_key
        # Fingertip layout and pixel normalization the checkpoint was trained with.
        self.tactile_sites = metadata.get("tactile_sites") or None
        self.tactile_regions = metadata.get("tactile_regions") or None
        self.tactile_normalization = metadata.get("tactile_normalization") or None
        self.allowed_prompts = set(metadata["task_prompts"].values())
        # Phase-2 exports: "relative" chunks are base-frame deltas from the proprio sent with the request.
        self.action_space = metadata.get("action_space", "absolute")
        if self.action_space not in ("relative", "absolute"):
            raise ValueError(f"Unknown action_space in the export: {self.action_space}")
        # Named hand slots: the model sees every hand joint multiplied by its sign (its own inverse), as the
        # training reader signs them (touchwam/data/bench2dex_phase2.py Layout.signed). The proprio sent and the
        # actions received are multiplied by it; released checkpoints carry no sign (all +1).
        self.joint_sign = np.asarray(metadata.get("raw_joint_sign") or np.ones(self.kinematics.raw_dim), np.float64)
        if self.joint_sign.shape != (self.kinematics.raw_dim,) or not np.isin(self.joint_sign, (-1.0, 1.0)).all():
            raise ValueError("raw_joint_sign must be +1/-1 per raw dimension")
        if (self.joint_sign[[b + i for b in self.kinematics.offsets for i in range(9)]] != 1).any():
            raise ValueError("raw_joint_sign may only flip hand joints")
        # Proprio history (export metadata proprio_history): every request also carries the states
        # k * stride_rows control steps earlier (k = 1..lags), clamped to the first state of the episode, as in
        # training (rows t0 - k * stride clamped to the segment start).
        ph = metadata.get("proprio_history")
        self.proprio_history = (int(ph["lags"]), int(ph["stride_rows"])) if ph else None
        self._states = []
        self.expected_checkpoint = metadata.get("checkpoint_filename")
        self.expected_hash = metadata.get("checkpoint_sha256")
        self.expected_model_version = metadata.get("model_version")
        self.client = client if client is not None else (None if smoke_hold else WSPolicyClient(url, timeout=600))
        self.t = 0
        self.temporal_agg = False
        # "chunk": ask the server for all actions up to its next replan and send cameras only
        # then, so the simulator can skip rendering in between. "step": one request with
        # cameras every control step (the original cadence). Same actions either way.
        self.observation_stride = os.environ.get("TOUCHWAM_OBSERVATION_STRIDE", "chunk")
        if self.observation_stride not in ("chunk", "step"):
            raise ValueError("TOUCHWAM_OBSERVATION_STRIDE must be 'chunk' or 'step'")
        self._chunk = deque()
        self.server_requests = 0
        self.request_seconds = []
        self.tactile_contract = None
        self.tactile_history = None
        self.tactile_diagnostics = {}
        # Wire v2 servers advertise their action contract and compose relative chunks themselves
        # (once, against the state sent with the request that produced the chunk).
        self.server_contract = None
        if self.client is not None:
            contract = self.client.ping()
            self.server_contract = self._server_action_contract(contract)
            if contract.get("representation") != "eef" or contract.get("binary_action_dims"):
                raise ValueError(f"Expected unified EEF checkpoint without binary finger channels: {contract}")
            if self.expected_checkpoint and contract.get("checkpoint", {}).get("filename") != self.expected_checkpoint:
                raise ValueError(f"Model server checkpoint differs from evaluation assets: {contract}")
            if self.expected_hash and contract.get("checkpoint", {}).get("sha256") != self.expected_hash:
                raise ValueError("Model server checkpoint SHA256 differs from evaluation assets")
            self.tactile_contract = contract.get("tactile")
        if self.expected_model_version == TOUCHWAM_VERSION and (
                not self.tactile_contract or self.tactile_contract.get("model_version") != TOUCHWAM_VERSION):
            raise ValueError("TouchWAM evaluation requires a matching tactile model service handshake")
        if self.tactile_contract:
            if self.tactile_contract.get("model_version") != TOUCHWAM_VERSION:
                raise ValueError(f"Unsupported tactile input contract: {self.tactile_contract}")
            from touchwam.tactile.bench2dex_online import NORMALIZATION, REGIONS, SITES, NativeHistory

            self.tactile_history = NativeHistory(
                self.tactile_contract, sites=self.tactile_sites or SITES, regions=self.tactile_regions or REGIONS,
                normalization=self.tactile_normalization or NORMALIZATION)
        self._reset_tactile()
        if self.client_composes and self.client is not None and not self.chunk_observation:
            raise ValueError("Relative actions need chunk requests (the anchor is the proprio of the request); "
                             "per-step requests and prediction recording need a wire-v2 server that composes them")

    def _server_action_contract(self, pong):
        """The server's action contract (wire v2), checked against this export; ``None`` for older servers."""
        if int(pong.get("protocol_version", 1)) < 2 or not pong.get("action_contract"):
            return None
        contract = pong["action_contract"]
        expected = "chunk_relative" if self.action_space == "relative" else "absolute"
        if contract.get("representation") != expected:
            raise ValueError(f"Export action_space={self.action_space} but the server's contract is "
                             f"{contract.get('representation')}")
        if contract.get("action_raw_dim") != self.kinematics.raw_dim:
            raise ValueError(f"Server action contract is {contract.get('action_raw_dim')}-D, this robot's raw action "
                             f"is {self.kinematics.raw_dim}-D")
        if expected == "chunk_relative" and list(contract.get("pose_blocks") or []) != list(self.kinematics.offsets):
            raise ValueError(f"Server pose blocks {contract.get('pose_blocks')} differ from the kinematics "
                             f"{list(self.kinematics.offsets)}")
        return contract

    @property
    def client_composes(self):
        """Only against a pre-v2 server: relative chunks are composed here with the request state."""
        return self.action_space == "relative" and self.server_contract is None

    def _wire_fields(self):
        if self.server_contract is None:
            return {}
        return {"protocol_version": 2, "contract_sha": self.server_contract["contract_sha"]}

    @property
    def requires_tactile(self):
        return self.tactile_history is not None

    def _reset_tactile(self):
        if self.tactile_history is not None:
            self.tactile_history.reset()
        self.tactile_diagnostics = dict(
            enabled=self.requires_tactile, observation_frames=0, valid_sensor_frames=0,
            contact_sensor_frames=0, full_history_frames=0,
            skipped_frames=0, requests=0, requests_with_full_history=0,
        )
        self._tactile_history_full = False

    def _tactile_payload(self, observation):
        if not self.requires_tactile:
            return {}
        raw = observation.get("tactile")
        d = self.tactile_diagnostics
        if raw is None and not self.needs_tactile_observation():
            # Not one of the frames the next request sends: the simulator did not sample it.
            self.tactile_history.skip()
            self._tactile_history_full = False
            d["skipped_frames"] += 1
            return {}
        if raw is None or "tactile_timestamp_s" not in observation:
            raise ValueError("TouchWAM requires live tactile maps and simulation timestamps every 20 Hz observation")
        packet, valid, current = self.tactile_history.append(observation["tactile_timestamp_s"], raw)
        self._tactile_history_full = bool(valid.all())
        d["observation_frames"] += 1
        d["valid_sensor_frames"] += int(valid[-1].sum())
        d["contact_sensor_frames"] += int(current.reshape(len(current), -1).any(-1).sum())
        d["full_history_frames"] += int(valid.all())
        d["representation"] = "native_uint8_intensity"
        d["max_intensity"] = max(d.get("max_intensity", 0), int(current.max()))
        return {"bench2dex_tactile_v1": packet}

    @property
    def chunk_observation(self):
        # Prediction recording compares every step's real observation with the forecast,
        # so it keeps the per-step cadence.
        return (self.observation_stride == "chunk" and self.client is not None and not self.smoke_hold
                and os.environ.get("TOUCHWAM_RECORD_PREDICTIONS") != "1")

    def needs_camera_observation(self):
        """False while actions of the last chunk remain: this step's images will not be read."""
        return not (self.chunk_observation and self._chunk)

    def needs_tactile_observation(self):
        """Whether this step's tactile maps can reach the model.

        A request carries the last ``history`` 20 Hz frames, so only the request step and the
        ``history - 1`` steps before it are read; the simulator may skip sampling the others.
        """
        if not self.requires_tactile:
            return False
        return not self.chunk_observation or len(self._chunk) < self.tactile_history.shape[0]

    def _payload_state(self, state):
        """Raw proprio of a request in the model's joint signs: one row, or 1 + lags rows with a history."""
        if self.proprio_history is None:
            return (np.asarray(state, np.float64) * self.joint_sign).tolist()
        lags, stride = self.proprio_history
        past = self._states
        rows = [np.asarray(state, np.float64)] + [past[max(len(past) - 1 - k * stride, 0)] for k in range(1, lags + 1)]
        return (np.stack(rows) * self.joint_sign).reshape(-1).tolist()

    def reset_model(self, seed=None):
        self._states = []
        self.kinematics.reset()
        self.t = 0
        self._chunk.clear()
        self.server_requests = 0
        self.request_seconds = []
        self._reset_tactile()
        if self.client is not None:
            self.client.reset()

    def get_action(self, observation):
        if observation.get("robot_key") != self.robot_key:
            raise ValueError(f"This export was trained on {self.robot_key}, not {observation.get('robot_key')}")
        joint = observation["joint_action"]
        names, q = list(joint["joint_names"]), np.asarray(joint["qpos"])
        state = self.kinematics.state(q, names)
        if self.proprio_history is not None:
            self._states.append(np.asarray(state, np.float64))
        instruction = observation.get("language", "").strip()
        if instruction not in self.allowed_prompts:
            raise ValueError(f"Task instruction differs from training: {instruction!r}")
        # Every 20 Hz step feeds the tactile history, also the steps that send nothing.
        tactile = self._tactile_payload(observation)
        if self.chunk_observation and self._chunk:
            action = self._chunk.popleft()
        else:
            # Require the actual three feeds. Silent fallback/black cameras would
            # hide a simulator configuration error and invalidate the evaluation.
            images = []
            for camera in CAMERAS:
                rgb = np.asarray(observation["observation"][camera]["rgb"])
                if rgb.ndim != 3 or rgb.shape[-1] < 3 or rgb.dtype != np.uint8 or not rgb.size:
                    raise ValueError(f"Invalid native RGB camera {camera}: {rgb.shape}, {rgb.dtype}")
                images.append(encode_numpy_b64(np.ascontiguousarray(rgb[..., :3])))
            payload = build_payload(*images, prompt=instruction, state=self._payload_state(state))
            payload.update(tactile)
            payload.update(self._wire_fields())
            if os.environ.get("TOUCHWAM_RECORD_PREDICTIONS") == "1":
                payload["prediction_context"] = dict(
                    group=os.environ.get("TOUCHWAM_PREDICTION_GROUP", "evaluation"),
                    task=os.environ["TASK_NAME"],
                    episode=int(os.environ.get("TOUCHWAM_PREDICTION_EPISODE", "1")),
                    attempt=os.environ.get("TOUCHWAM_PREDICTION_ATTEMPT", "attempt_01"),
                    control_step=self.t,
                    timestamp_s=float(observation["tactile_timestamp_s"]),
                )
            self.server_requests += not self.smoke_hold
            if tactile:
                self.tactile_diagnostics["requests"] += 1
                self.tactile_diagnostics["requests_with_full_history"] += self._tactile_history_full
            if self.smoke_hold:
                action = state
            elif self.chunk_observation:
                started = time.monotonic()
                response = self.client.predict_once({**payload, "take_chunk": True})
                self.request_seconds.append(round(time.monotonic() - started, 3))
                # A server from before chunk responses ignores take_chunk and answers one action;
                # that is a chunk of one, so every step sends an observation as it always did.
                actions = np.asarray(response.get("actions") or [response["action"]], dtype=np.float64) * self.joint_sign
                if self.client_composes:
                    from touchwam.geometry import compose
                    actions = compose(actions, state, self.kinematics.offsets)
                self._chunk.extend(actions)
                action = self._chunk.popleft()
            else:
                started = time.monotonic()
                response = self.client.predict_once(payload)
                self.request_seconds.append(round(time.monotonic() - started, 3))
                action = np.asarray(response["action"], dtype=np.float64) * self.joint_sign
        target = self.kinematics.joint_action(action, q, names)
        if self.t == 0:
            LOG.info(
                "TouchWAM obs: RGB=%s, %s state%s -> %s joint targets; smoke_hold=%s",
                [np.asarray(observation["observation"][c]["rgb"]).shape for c in CAMERAS],
                self.robot_key, len(state), len(target),
                self.smoke_hold,
            )
        self.t += 1
        return target

    def close(self):
        if self.client is not None:
            self.client.close()
