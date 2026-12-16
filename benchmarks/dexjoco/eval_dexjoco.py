#!/usr/bin/env python3
"""Closed-loop DexJoCo evaluation client for the TouchWAM WebSocket policy server.

Runs inside the ``dexjoco`` MuJoCo environment (no torch required) and talks to
``scripts/deploy.py`` running in the ``touchwam`` environment.

Example (single task):
    MUJOCO_GL=egl PYTHONPATH=./data \\
      ./data benchmarks/dexjoco/eval_dexjoco.py \\
      --task water_plant --regime rand_obj --port 8848 --episodes 50 \\
      --output ./data

Example (all 11 tasks sequentially against one server):
    MUJOCO_GL=egl PYTHONPATH=./data \\
      ./data benchmarks/dexjoco/eval_dexjoco.py \\
      --all-tasks --regime rand_obj --port 8848 --episodes 50 \\
      --output ./data
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

import imageio
import numpy as np
import yaml

from benchmarks.utils.client import build_payload, encode_numpy_b64, resize_for_lshape_slot
from benchmarks.utils.transport import WSPolicyClient
from touchwam.dexjoco_geometry import (
    canonical50_state_mask,
    canonical50_to_dexjoco_action,
    compose50,
    dexjoco_state_to_canonical50,
)
from touchwam.dexjoco_tactile import (
    CONTACT3_SHAPE,
    DexJoCoTactileHistory,
    resolve_dexjoco_tactile_contract,
)

LOG = logging.getLogger("dexjoco_eval")

# Official DexJoCo (eval_dexjoco_openpi.py) and ME-Dex-1.0 (runtime/dexjoco/evaluate.py)
# execute 30 fixed warmup steps on click_mouse right after env.reset() to align with the dataset.
CLICK_MOUSE_WARMUP_STEPS = 30
CLICK_MOUSE_WARMUP_ACTION = np.array(
    [
        -4.4294e-01, 1.3729e-06, 1.5170e00,
        -3.14156462e00, -6.91584035e-05, -1.40317984e-03,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.263, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)

ALL_TASKS = (
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
    "bimanual_photograph",
    "bimanual_unlock_ipad",
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)


def _compose_preview_frame(raw_imgs: dict, camera_mapping: dict, dual_arm: bool) -> np.ndarray:
    """Build a compact 384x320 L-shape RGB frame (uint8) matching what the policy sees."""
    head = resize_for_lshape_slot(raw_imgs[camera_mapping["base"]], "head_camera")
    if dual_arm:
        left = resize_for_lshape_slot(raw_imgs[camera_mapping["wrist_left"]], "left_wrist_camera")
        right = resize_for_lshape_slot(raw_imgs[camera_mapping["wrist_right"]], "right_wrist_camera")
    else:
        left = np.zeros((128, 160, 3), dtype=np.uint8)
        right = resize_for_lshape_slot(raw_imgs[camera_mapping["wrist"]], "right_wrist_camera")
    bottom = np.concatenate([left, right], axis=1)
    return np.concatenate([head, bottom], axis=0)


class _MultiHandCollector:
    """Adapter exposing ``capture_substep`` + ``mujoco`` for ``CaptureMjStep``."""

    def __init__(self, collectors: dict[str, Any], mujoco_mod: Any) -> None:
        self.collectors = collectors
        self.mujoco = mujoco_mod

    def capture_substep(self, data: Any) -> None:
        for collector in self.collectors.values():
            collector.capture_substep(data)


def _load_collector_modules(collector_dir: Path):
    cdir = str(Path(collector_dir).resolve())
    if cdir not in sys.path:
        sys.path.insert(0, cdir)
    import mujoco
    from physics import CaptureMjStep
    from tactile_collector import make_collectors

    return mujoco, CaptureMjStep, make_collectors


def _flush_tactile_step(
    collectors: dict[str, Any],
    data: Any,
    dual_arm: bool,
    step_idx: int,
    fps: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    hand_order = ("left", "right") if dual_arm else ("right",)
    n_pads = 16 * len(hand_order)
    fc = np.zeros((n_pads, 3, *CONTACT3_SHAPE), dtype=np.float32)
    nf = np.zeros((n_pads, 3), dtype=np.float32)
    for hi, hand in enumerate(hand_order):
        c = collectors[hand]
        if c._physics_steps < 1:
            c.record_empty_interval(
                data,
                observation_index=step_idx,
                sim_time_end_s=float(data.time),
                interval_seconds=float(1.0 / fps),
            )
        else:
            c.flush_interval(data, observation_index=step_idx, sim_time_end_s=float(data.time))
        row = c.rows.pop()
        s0, s1 = hi * 16, (hi + 1) * 16
        fc[s0:s1] = row["force_canonical"]
        nf[s0:s1] = row["net_force"]
    return fc, nf


def _build_obs_payload(
    raw_imgs: dict,
    obs: dict,
    camera_mapping: dict,
    dual_arm: bool,
    *,
    tactile_packet: Optional[dict] = None,
) -> tuple[dict, np.ndarray]:
    head_arr = resize_for_lshape_slot(raw_imgs[camera_mapping["base"]], "head_camera")
    head_b64 = encode_numpy_b64(head_arr)
    if dual_arm:
        left_arr = resize_for_lshape_slot(raw_imgs[camera_mapping["wrist_left"]], "left_wrist_camera")
        right_arr = resize_for_lshape_slot(raw_imgs[camera_mapping["wrist_right"]], "right_wrist_camera")
        left_b64 = encode_numpy_b64(left_arr)
        right_b64 = encode_numpy_b64(right_arr)
    else:
        left_b64 = None
        right_arr = resize_for_lshape_slot(raw_imgs[camera_mapping["wrist"]], "right_wrist_camera")
        right_b64 = encode_numpy_b64(right_arr)

    state50 = dexjoco_state_to_canonical50(obs["state"], dual_arm=dual_arm)
    payload = build_payload(
        head=head_b64,
        left_wrist=left_b64,
        right_wrist=right_b64,
        prompt=str(obs["prompt"]),
        state=state50.astype(np.float32).tolist(),
    )
    payload["state_mask"] = canonical50_state_mask(dual_arm)
    payload["take_chunk"] = True
    if tactile_packet is not None:
        payload["dexjoco_tactile_v1"] = tactile_packet
    return payload, state50


def evaluate_task(
    config_path: Path,
    client: WSPolicyClient,
    *,
    output_dir: Path,
    episodes: int,
    seed: int,
    rand_full: bool,
    randomize_dynamics: bool,
    action_space: str,
    exec_horizon: Optional[int],
    max_steps: Optional[int],
    save_videos: int,
    video_fps: int = 30,
    tactile_cfg: Optional[dict] = None,
    tactile_collector_dir: Optional[Path] = None,
) -> dict:
    from dexjoco_openpi_client.dexjoco_openpi_env import DexJoCoOpenPIEnv

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    env_name = cfg["env_name"]
    camera_mapping = cfg["camera_mapping"]
    dual_arm = cfg["robot_type"] == "dual_arm"
    prompt = cfg["prompt"]

    _set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = output_dir / "videos"
    if save_videos != 0:
        videos_dir.mkdir(parents=True, exist_ok=True)

    env = DexJoCoOpenPIEnv(
        env_name=env_name,
        camera_mapping=camera_mapping,
        seed=seed,
        rand_full=rand_full,
        randomize_dynamics=randomize_dynamics,
        dual_arm=dual_arm,
        prompt=prompt,
        render_mode="rgb_array",
    )
    env.start()
    tactile_history = None
    mujoco_mod = CaptureMjStep = make_collectors = None
    if tactile_cfg is not None:
        if tactile_collector_dir is None:
            raise ValueError("tactile_collector_dir is required when live tactile is enabled")
        mujoco_mod, CaptureMjStep, make_collectors = _load_collector_modules(tactile_collector_dir)
        tactile_history = DexJoCoTactileHistory(
            dual_arm=dual_arm,
            representation=tactile_cfg["representation"],
            scale=tactile_cfg["scale"],
            sensor_name=tactile_cfg["sensor_name"],
            encoder_name=tactile_cfg["encoder_name"],
            history=tactile_cfg["history"],
            fps=tactile_cfg["fps"],
        )

    ep_records = []
    successes = 0
    try:
        for ep in range(episodes):
            ep_t0 = time.monotonic()
            env.reset()
            client.reset()
            collectors = multi = mj_model = mj_data = None
            if tactile_history is not None:
                tactile_history.reset()
                raw_env = env.env.unwrapped
                mj_model, mj_data = raw_env._model, raw_env._data
                collectors = make_collectors(
                    mj_model, bimanual=dual_arm, surface_tolerance_m=0.003, fn_epsilon_n=1.0e-9
                )
                multi = _MultiHandCollector(collectors, mujoco_mod)
                # Initial reset frame (zero contact before the first physics action).
                n_pads = 32 if dual_arm else 16
                tactile_history.append(
                    0.0,
                    force_canonical=np.zeros((n_pads, 3, *CONTACT3_SHAPE), dtype=np.float32),
                    net_force=np.zeros((n_pads, 3), dtype=np.float32),
                )

            tactile_step_idx = 0
            if env_name == "click_mouse":
                for _ in range(CLICK_MOUSE_WARMUP_STEPS):
                    if tactile_history is not None:
                        with CaptureMjStep(multi, mj_model, mj_data):
                            env.step(CLICK_MOUSE_WARMUP_ACTION)
                        tactile_step_idx += 1
                        fc, nf = _flush_tactile_step(
                            collectors, mj_data, dual_arm, tactile_step_idx, fps=tactile_history.fps
                        )
                        tactile_history.append(
                            tactile_step_idx / float(tactile_history.fps), force_canonical=fc, net_force=nf
                        )
                    else:
                        env.step(CLICK_MOUSE_WARMUP_ACTION)

            record_video = (save_videos < 0) or (ep < save_videos)
            frames: List[np.ndarray] = []
            step_count = 0
            infer_times: List[float] = []

            if record_video:
                frames.append(_compose_preview_frame(env.get_raw_images(), camera_mapping, dual_arm))

            while not env.is_done and not env.is_success:
                if max_steps is not None and step_count >= max_steps:
                    break
                obs = env.get_obs()
                raw_imgs = env.get_raw_images()
                tactile_packet = tactile_history.build_packet() if tactile_history is not None else None
                payload, anchor50 = _build_obs_payload(
                    raw_imgs, obs, camera_mapping, dual_arm, tactile_packet=tactile_packet
                )

                t_req = time.monotonic()
                resp = client.predict_once(payload)
                infer_times.append(time.monotonic() - t_req)

                served = resp.get("action_space")
                expected = "chunk_relative" if action_space == "relative" else "absolute"
                if served is not None and served != expected:
                    # Composing absolute targets (or executing deltas as poses) would run silently.
                    raise RuntimeError(f"--action-space {action_space} expects {expected} actions, "
                                       f"the server returns {served}")
                raw_actions = np.asarray(resp.get("actions") or [resp["action"]], dtype=np.float64)
                if raw_actions.ndim == 1:
                    raw_actions = raw_actions[None, :]
                if action_space == "relative":
                    phys50 = compose50(raw_actions, anchor50, dual_arm=dual_arm)
                else:
                    phys50 = raw_actions
                dex_actions = canonical50_to_dexjoco_action(phys50, dual_arm=dual_arm)

                n_exec = len(dex_actions) if exec_horizon is None else min(len(dex_actions), exec_horizon)
                for k in range(n_exec):
                    if env.is_done or env.is_success:
                        break
                    if max_steps is not None and step_count >= max_steps:
                        break
                    if tactile_history is not None:
                        with CaptureMjStep(multi, mj_model, mj_data):
                            env.step(dex_actions[k])
                        step_count += 1
                        tactile_step_idx += 1
                        fc, nf = _flush_tactile_step(
                            collectors, mj_data, dual_arm, tactile_step_idx, fps=tactile_history.fps
                        )
                        tactile_history.append(
                            tactile_step_idx / float(tactile_history.fps), force_canonical=fc, net_force=nf
                        )
                    else:
                        env.step(dex_actions[k])
                        step_count += 1
                    if record_video:
                        frames.append(_compose_preview_frame(env.get_raw_images(), camera_mapping, dual_arm))

            ok = bool(env.is_success)
            successes += int(ok)
            wall_s = time.monotonic() - ep_t0
            video_path = None
            if record_video and frames:
                tag = "succ" if ok else "fail"
                vpath = videos_dir / f"ep_{ep:03d}_{tag}.mp4"
                imageio.mimsave(str(vpath), frames, fps=video_fps, macro_block_size=1)
                video_path = str(vpath)

            rec = {
                "episode": ep,
                "success": ok,
                "done": bool(env.is_done),
                "steps": step_count,
                "infer_calls": len(infer_times),
                "mean_infer_s": round(float(np.mean(infer_times)), 4) if infer_times else 0.0,
                "wall_s": round(wall_s, 3),
                "video": video_path,
            }
            ep_records.append(rec)
            LOG.info(
                "[%s] ep %d/%d success=%s steps=%d infer_calls=%d mean_infer=%.3fs wall=%.1fs (cum=%d/%d=%.1f%%)",
                env_name, ep + 1, episodes, ok, step_count, len(infer_times),
                rec["mean_infer_s"], wall_s, successes, ep + 1, 100.0 * successes / (ep + 1),
            )
    finally:
        env.close()

    result = {
        "task": env_name,
        "config": str(config_path),
        "dual_arm": dual_arm,
        "regime": "rand_full" if rand_full else "rand_obj",
        "randomize_dynamics": randomize_dynamics,
        "action_space": action_space,
        "tactile_representation": tactile_cfg["representation"] if tactile_cfg else None,
        "exec_horizon": exec_horizon,
        "max_steps": max_steps,
        "seed": seed,
        "episodes": episodes,
        "successes": successes,
        "success_rate": round(successes / max(episodes, 1), 4),
        "episode_results": ep_records,
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _resolve_configs(args) -> List[tuple[str, Path]]:
    if args.config is not None:
        p = Path(args.config).resolve()
        with open(p) as f:
            name = yaml.safe_load(f)["env_name"]
        return [(name, p)]

    dex_root = Path(args.dexjoco_root).resolve()
    regime_dir = "rand_full" if (args.rand_full or args.regime == "rand_full") else "rand_obj"
    tasks = list(ALL_TASKS) if args.all_tasks else list(args.tasks)
    out = []
    for t in tasks:
        p = dex_root / "configs" / regime_dir / f"{t}.yaml"
        if not p.is_file():
            raise FileNotFoundError(f"DexJoCo task config not found: {p}")
        out.append((t, p))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop DexJoCo evaluator for TouchWAM policy server")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--config", type=str, help="Explicit DexJoCo task YAML path")
    grp.add_argument("--task", dest="tasks", nargs="+", help="One or more DexJoCo task names")
    grp.add_argument("--all-tasks", action="store_true", help="Evaluate all 11 DexJoCo tasks")

    parser.add_argument("--dexjoco-root", type=str, default=os.environ.get("DEXJOCO_ROOT", "./dexjoco"))
    parser.add_argument("--regime", choices=("rand_obj", "rand_full"), default="rand_obj")
    parser.add_argument("--rand-full", action="store_true", help="Enable rand_full randomization")
    parser.add_argument("--randomize-dynamics", action="store_true")
    parser.add_argument("--action-space", choices=("relative", "absolute"), default="relative")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8848)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exec-horizon", type=int, default=16, help="Actions executed per chunk (<= server horizon)")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional per-episode step cap (for smoke tests)")
    parser.add_argument("--save-videos", type=int, default=5, help="Videos to save per task (-1=all, 0=none, K=first K)")
    parser.add_argument(
        "--tactile-mode",
        choices=("auto", "off", "contact3", "points"),
        default="auto",
        help="Live DJ-TFA-2.0-palmar tactile streaming: auto (enable if server advertises DexJoCoPad), off, contact3, or points",
    )
    parser.add_argument(
        "--tactile-scale",
        type=float,
        default=None,
        help="Optional override for tactile soft force scale in Newtons (default: 2.0 contact3 / 4.0 points)",
    )
    parser.add_argument(
        "--tactile-collector-dir",
        type=str,
        default=os.environ.get("DEXJOCO_TACTILE_COLLECTOR_DIR", "./dexjoco_tactile_replay"),
        help="Directory holding tactile_collector.py and physics.py (isolated from dexjoco repo)",
    )
    parser.add_argument("--output", type=str, required=True, help="Output directory for results and videos")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    os.environ.setdefault("MUJOCO_GL", "egl")

    rand_full = bool(args.rand_full or args.regime == "rand_full")
    task_configs = _resolve_configs(args)
    ws_url = f"ws://{args.host}:{args.port}"
    client = WSPolicyClient(ws_url, timeout=300.0)
    LOG.info("Connecting to TouchWAM policy server at %s ...", ws_url)
    pong = client.ping()
    LOG.info("Policy server ping OK.")

    tactile_cfg = None
    if args.tactile_mode != "off":
        want_rep = None if args.tactile_mode == "auto" else args.tactile_mode
        tactile_cfg = resolve_dexjoco_tactile_contract(
            (pong or {}).get("tactile") or {},
            representation=want_rep,
            auto=(args.tactile_mode == "auto"),
        )
        if args.tactile_mode != "auto" and tactile_cfg is None:
            raise RuntimeError(
                f"--tactile-mode={args.tactile_mode} requested, but server contract does not expose a compatible frontend"
            )
        if tactile_cfg is not None:
            if args.tactile_scale is not None:
                tactile_cfg["scale"] = float(args.tactile_scale)
            LOG.info(
                "Live DJ-TFA-2.0 tactile enabled: rep=%s encoder=%s sensor=%s scale=%.2fN",
                tactile_cfg["representation"],
                tactile_cfg["encoder_name"],
                tactile_cfg["sensor_name"],
                tactile_cfg["scale"],
            )

    out_root = Path(args.output).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    try:
        for task_name, cfg_path in task_configs:
            task_out = out_root if len(task_configs) == 1 else (out_root / task_name)
            res = evaluate_task(
                cfg_path,
                client,
                output_dir=task_out,
                episodes=args.episodes,
                seed=args.seed,
                rand_full=rand_full,
                randomize_dynamics=args.randomize_dynamics,
                action_space=args.action_space,
                exec_horizon=args.exec_horizon,
                max_steps=args.max_steps,
                save_videos=args.save_videos,
                tactile_cfg=tactile_cfg,
                tactile_collector_dir=Path(args.tactile_collector_dir),
            )
            summaries.append({k: res[k] for k in ("task", "dual_arm", "episodes", "successes", "success_rate")})
    finally:
        client.close()

    overall = {
        "regime": "rand_full" if rand_full else "rand_obj",
        "action_space": args.action_space,
        "seed": args.seed,
        "mean_success_rate": round(float(np.mean([s["success_rate"] for s in summaries])), 4) if summaries else 0.0,
        "tasks": summaries,
    }
    (out_root / "summary.json").write_text(json.dumps(overall, indent=2) + "\n")
    LOG.info("Evaluation complete: mean_success_rate=%.2f%% (%s)", 100.0 * overall["mean_success_rate"], out_root / "summary.json")


if __name__ == "__main__":
    main()
