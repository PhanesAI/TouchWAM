#!/usr/bin/env python3
"""Multi-GPU, multi-server parallel closed-loop evaluator for DexJoCo.

Launches ``len(gpus) * servers_per_gpu`` independent TouchWAM policy servers
(``scripts/deploy.py``) with optional ``/dev/shm`` checkpoint staging, splits
each task's ``episodes`` into fine-grained shards scheduled longest-task-first
(LPT) via a dynamic work queue, and merges shard outputs into standard
``<output>/<task>/results.json`` + ``<output>/summary.json`` files.

Works with any TouchWAM repo or frozen release directory for both pure
``video_action`` (``dexjoco_phase2``) and visuotactile
(``dexjoco_tactile_phase2``) checkpoints.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger("dexjoco_eval_parallel")

ALL_TASKS: Tuple[str, ...] = (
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

# Longest-Processing-Time-First ordering from measured 8xA800 closed-loop timings
# (heaviest tasks queued first to eliminate tail stragglers).
DEFAULT_LPT_ORDER: Tuple[str, ...] = (
    "bimanual_assembly",
    "bimanual_hanoi",
    "click_mouse",
    "pinch_tongs",
    "bimanual_microwave_cook",
    "hammer_nail",
    "fold_glasses",
    "pick_bucket",
    "bimanual_unlock_ipad",
    "bimanual_photograph",
    "water_plant",
)

STAGING_LINKS: Tuple[str, ...] = (
    "config.yaml",
    "normalization_stats.json",
    "normalization_stats.npy",
    "action_contract.json",
    "training_data_contract.json",
    "tokenizer",
    "tactile_encoder",
)


@dataclass(frozen=True)
class ShardSpec:
    task: str
    shard_index: int
    episode_start: int
    episodes: int
    seed: int
    save_videos: int

    @property
    def shard_id(self) -> str:
        ep_end = self.episode_start + self.episodes - 1
        return f"shard_{self.shard_index:02d}_ep{self.episode_start:03d}_{ep_end:03d}"


def order_tasks_lpt(tasks: Sequence[str]) -> List[str]:
    """Order tasks longest-first for LPT scheduling while preserving unknown tasks."""
    rank = {name: i for i, name in enumerate(DEFAULT_LPT_ORDER)}
    return sorted(tasks, key=lambda t: (rank.get(t, len(rank)), t))


def build_shard_plan(
    tasks: Sequence[str],
    *,
    episodes_per_task: int,
    shard_size: int,
    base_seed: int = 0,
    seed_stride: int = 1000,
    save_videos: int = 5,
) -> List[ShardSpec]:
    """Build an LPT-ordered list of episode shards across all requested tasks.

    For each task, shard ``s`` uses ``seed = base_seed + s * seed_stride`` so
    shard 0 starts at ``base_seed`` (matching single-process evaluation) and
    all shards draw independent initializations. Video saving is allocated
    starting from shard 0 until ``save_videos`` is satisfied (or ``-1`` for all).
    """
    if episodes_per_task <= 0:
        raise ValueError(f"episodes_per_task must be > 0, got {episodes_per_task}")
    if shard_size <= 0:
        raise ValueError(f"shard_size must be > 0, got {shard_size}")

    ordered = order_tasks_lpt(tasks)
    plan: List[ShardSpec] = []
    for task in ordered:
        ep_start = 0
        shard_idx = 0
        remaining_videos = save_videos
        while ep_start < episodes_per_task:
            n_eps = min(shard_size, episodes_per_task - ep_start)
            if save_videos < 0:
                sv = -1
            elif remaining_videos > 0:
                sv = min(n_eps, remaining_videos)
                remaining_videos -= sv
            else:
                sv = 0
            plan.append(
                ShardSpec(
                    task=task,
                    shard_index=shard_idx,
                    episode_start=ep_start,
                    episodes=n_eps,
                    seed=base_seed + shard_idx * seed_stride,
                    save_videos=sv,
                )
            )
            ep_start += n_eps
            shard_idx += 1
    return plan


def shard_result_valid(results_path: Path, expected_episodes: int) -> bool:
    """Return True if a completed shard results.json exists with the expected episodes."""
    if not results_path.is_file():
        return False
    try:
        data = json.loads(results_path.read_text())
    except Exception:
        return False
    eps = data.get("episode_results")
    return isinstance(eps, list) and len(eps) == expected_episodes and data.get("episodes") == expected_episodes


def merge_task_shards(
    task: str,
    shards: Sequence[ShardSpec],
    shards_root: Path,
    task_out_dir: Path,
) -> Dict[str, Any]:
    """Merge per-shard results.json and videos into standard <task>/results.json."""
    task_out_dir.mkdir(parents=True, exist_ok=True)
    videos_out_dir = task_out_dir / "videos"

    merged_episodes: List[Dict[str, Any]] = []
    template_meta: Dict[str, Any] = {}
    missing_shards: List[str] = []

    for shard in sorted(shards, key=lambda s: s.shard_index):
        shard_dir = shards_root / task / shard.shard_id
        res_path = shard_dir / "results.json"
        if not shard_result_valid(res_path, shard.episodes):
            missing_shards.append(shard.shard_id)
            continue
        data = json.loads(res_path.read_text())
        if not template_meta:
            template_meta = {
                k: data.get(k)
                for k in (
                    "task",
                    "config",
                    "dual_arm",
                    "regime",
                    "randomize_dynamics",
                    "action_space",
                    "tactile_representation",
                    "exec_horizon",
                    "max_steps",
                )
                if k in data
            }
        for local_idx, rec in enumerate(data["episode_results"]):
            global_ep = shard.episode_start + local_idx
            new_rec = dict(rec)
            new_rec["episode"] = global_ep
            new_rec["shard"] = shard.shard_index
            new_rec["shard_seed"] = shard.seed
            src_video = rec.get("video")
            if src_video and Path(src_video).is_file():
                videos_out_dir.mkdir(parents=True, exist_ok=True)
                tag = "succ" if new_rec.get("success") else "fail"
                dst_video = videos_out_dir / f"ep_{global_ep:03d}_{tag}.mp4"
                shutil.copy2(src_video, dst_video)
                new_rec["video"] = str(dst_video)
            merged_episodes.append(new_rec)

    if missing_shards:
        raise RuntimeError(f"Task {task} missing completed shards: {missing_shards}")

    merged_episodes.sort(key=lambda r: int(r["episode"]))
    total_eps = len(merged_episodes)
    successes = sum(1 for r in merged_episodes if r.get("success"))
    mean_steps = round(float(np.mean([r["steps"] for r in merged_episodes])), 1) if total_eps else 0.0
    mean_wall_s = round(float(np.mean([r["wall_s"] for r in merged_episodes])), 2) if total_eps else 0.0
    mean_infer_s = round(float(np.mean([r["mean_infer_s"] for r in merged_episodes])), 4) if total_eps else 0.0

    merged: Dict[str, Any] = {
        **template_meta,
        "task": task,
        "episodes": total_eps,
        "successes": successes,
        "success_rate": round(successes / max(total_eps, 1), 4),
        "mean_steps": mean_steps,
        "mean_wall_s": mean_wall_s,
        "mean_infer_s": mean_infer_s,
        "shards": len(shards),
        "episode_results": merged_episodes,
    }
    (task_out_dir / "results.json").write_text(json.dumps(merged, indent=2) + "\n")
    return merged


def build_overall_summary(
    task_results: Sequence[Dict[str, Any]],
    *,
    checkpoint: str,
    regime: str,
    episodes_per_task: int,
    shard_size: int,
    base_seed: int,
    gpus: Sequence[int],
    servers_per_gpu: int,
    wall_s: float,
) -> Dict[str, Any]:
    rows = []
    for d in sorted(task_results, key=lambda r: r["task"]):
        rows.append(
            {
                "task": d["task"],
                "dual_arm": d.get("dual_arm"),
                "episodes": d["episodes"],
                "successes": d["successes"],
                "success_rate": d["success_rate"],
                "mean_steps": d.get("mean_steps"),
                "mean_wall_s": d.get("mean_wall_s"),
                "mean_infer_s": d.get("mean_infer_s"),
            }
        )
    bimanual = [r["success_rate"] for r in rows if r.get("dual_arm")]
    single = [r["success_rate"] for r in rows if not r.get("dual_arm")]
    return {
        "checkpoint": checkpoint,
        "regime": regime,
        "episodes_per_task": episodes_per_task,
        "shard_size": shard_size,
        "seed": base_seed,
        "gpus": list(gpus),
        "servers_per_gpu": servers_per_gpu,
        "total_workers": len(gpus) * servers_per_gpu,
        "total_wall_s": round(wall_s, 1),
        "completed_tasks": len(rows),
        "mean_success_rate": round(float(np.mean([r["success_rate"] for r in rows])), 4) if rows else 0.0,
        "bimanual_mean_success_rate": round(float(np.mean(bimanual)), 4) if bimanual else 0.0,
        "single_arm_mean_success_rate": round(float(np.mean(single)), 4) if single else 0.0,
        "tasks": rows,
    }


def _wait_for_port(host: str, port: int, proc: subprocess.Popen, timeout_s: float = 420.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server on {host}:{port} exited early with code {proc.returncode}")
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting {timeout_s:.0f}s for server on {host}:{port}")


def _eval_script_supports_tactile_mode(eval_script: Path) -> bool:
    try:
        return "--tactile-mode" in eval_script.read_text()
    except OSError:
        return False


def _resolve_checkpoint_name(ckpt_dir: Path, ckpt_name: Optional[str]) -> str:
    if ckpt_name:
        if not (ckpt_dir / ckpt_name).is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_dir / ckpt_name}")
        return ckpt_name
    candidates = sorted(ckpt_dir.glob("checkpoint_step_*.safetensors"))
    if candidates:
        def _step_num(p: Path) -> int:
            stem = p.stem.replace("checkpoint_step_", "")
            return int(stem) if stem.isdigit() else -1

        candidates.sort(key=_step_num)
        return candidates[-1].name
    if (ckpt_dir / "model.safetensors").is_file():
        return "model.safetensors"
    raise FileNotFoundError(f"No model.safetensors or checkpoint_step_*.safetensors found in {ckpt_dir}")


def _stage_checkpoint(ckpt_dir: Path, ckpt_name: str, stage_root: Path) -> Path:
    stage_dir = stage_root / f"dexjoco_eval_{os.getpid()}_{int(time.time())}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    src = ckpt_dir / ckpt_name
    dst = stage_dir / ckpt_name
    LOG.info("Staging %s (%.2f GiB) -> %s ...", src, src.stat().st_size / (1024**3), dst)
    t0 = time.monotonic()
    shutil.copyfile(src, dst)
    for name in STAGING_LINKS:
        src_item = ckpt_dir / name
        if src_item.exists():
            os.symlink(src_item, stage_dir / name)
    LOG.info("Checkpoint staged in %.1fs.", time.monotonic() - t0)
    return stage_dir


def _kill_proc_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_repo = str(Path(__file__).resolve().parents[2])
    p = argparse.ArgumentParser(
        description="High-concurrency multi-GPU / multi-server DexJoCo closed-loop evaluator"
    )
    p.add_argument("--ckpt-dir", type=str, required=True, help="Checkpoint output directory")
    p.add_argument("--ckpt-name", type=str, default=None, help="Specific .safetensors filename (default: latest)")
    p.add_argument("--output", type=str, required=True, help="Evaluation output directory")

    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--all-tasks", action="store_true", help="Evaluate all 11 DexJoCo tasks (default)")
    grp.add_argument("--task", dest="tasks", nargs="+", help="Specific task name(s)")

    p.add_argument("--regime", choices=("rand_obj", "rand_full"), default="rand_obj")
    p.add_argument("--randomize-dynamics", action="store_true")
    p.add_argument("--action-space", choices=("relative", "absolute"), default="relative")
    p.add_argument("--episodes", type=int, default=50, help="Total episodes per task (default: 50)")
    p.add_argument("--shard-size", type=int, default=5, help="Episodes per dynamic queue work unit (default: 5)")
    p.add_argument("--seed", type=int, default=0, help="Base seed for shard 0 (default: 0)")
    p.add_argument("--seed-stride", type=int, default=1000, help="Seed increment between shards (default: 1000)")
    p.add_argument("--exec-horizon", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--save-videos", type=int, default=5, help="Videos to save per task (-1=all, 0=none, K=first K)")
    p.add_argument("--tactile-mode", choices=("auto", "off", "contact3", "points"), default="auto")
    p.add_argument("--tactile-scale", type=float, default=None)
    p.add_argument("--tactile-collector-dir", type=str, default=os.environ.get("DEXJOCO_TACTILE_COLLECTOR_DIR", "./dexjoco_tactile_replay"))

    p.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs")
    p.add_argument("--servers-per-gpu", type=int, default=2, help="Deploy servers per GPU (default: 2 -> 16 on 8xA800)")
    p.add_argument("--base-port", type=int, default=19200, help="Starting localhost port for policy servers")
    p.add_argument("--server-launch-stagger", type=float, default=1.5, help="Seconds between server launches")
    p.add_argument("--server-ready-timeout", type=float, default=420.0, help="Max seconds to wait for each server")
    p.add_argument("--retries", type=int, default=1, help="Retries per failed shard (default: 1)")

    p.add_argument("--server-repo", type=str, default=default_repo, help="Repo/release dir for scripts/deploy.py")
    p.add_argument("--eval-repo", type=str, default=default_repo, help="Repo/release dir for benchmarks/dexjoco/eval_dexjoco.py")
    p.add_argument("--deploy-config", type=str, default=None, help="Deploy YAML (default: <server-repo>/configs/deploy_dexjoco.yaml)")
    p.add_argument("--dexjoco-root", type=str, default=os.environ.get("DEXJOCO_ROOT", "./dexjoco"))
    p.add_argument("--touchwam-python", type=str, default=os.environ.get("TOUCHWAM_PYTHON", sys.executable))
    p.add_argument("--dexjoco-python", type=str, default=os.environ.get("DEXJOCO_PYTHON", sys.executable))

    p.add_argument("--stage-dir", type=str, default="/dev/shm", help="Staging root for checkpoint copy (empty to disable)")
    p.add_argument("--no-stage", action="store_true", help="Disable /dev/shm checkpoint staging")
    p.add_argument("--resume", action="store_true", help="Skip already-completed shards in --output")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    t_global0 = time.monotonic()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    ckpt_name = _resolve_checkpoint_name(ckpt_dir, args.ckpt_name)
    out_dir = Path(args.output).resolve()
    shards_root = out_dir / "_shards"
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    server_repo = Path(args.server_repo).resolve()
    eval_repo = Path(args.eval_repo).resolve()
    deploy_py = server_repo / "scripts" / "deploy.py"
    deploy_cfg = Path(args.deploy_config).resolve() if args.deploy_config else (server_repo / "configs" / "deploy_dexjoco.yaml")
    eval_py = eval_repo / "benchmarks" / "dexjoco" / "eval_dexjoco.py"
    for req in (deploy_py, deploy_cfg, eval_py):
        if not req.is_file():
            raise FileNotFoundError(f"Required file not found: {req}")

    supports_tactile = _eval_script_supports_tactile_mode(eval_py)
    tasks = list(args.tasks) if args.tasks else list(ALL_TASKS)
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpus or args.servers_per_gpu <= 0:
        raise ValueError("Must specify at least 1 GPU and servers_per_gpu >= 1")

    all_shards = build_shard_plan(
        tasks,
        episodes_per_task=args.episodes,
        shard_size=args.shard_size,
        base_seed=args.seed,
        seed_stride=args.seed_stride,
        save_videos=args.save_videos,
    )

    pending_shards: List[ShardSpec] = []
    skipped = 0
    for sh in all_shards:
        res_path = shards_root / sh.task / sh.shard_id / "results.json"
        if args.resume and shard_result_valid(res_path, sh.episodes):
            skipped += 1
        else:
            pending_shards.append(sh)

    total_workers = len(gpus) * args.servers_per_gpu
    LOG.info(
        "Plan: %d tasks x %d eps = %d total eps (%d shards of <=%d eps; %d skipped, %d pending) across %d workers (%d GPUs x %d/GPU)",
        len(tasks),
        args.episodes,
        len(tasks) * args.episodes,
        len(all_shards),
        args.shard_size,
        skipped,
        len(pending_shards),
        total_workers,
        len(gpus),
        args.servers_per_gpu,
    )

    staged_dir: Optional[Path] = None
    server_procs: List[Tuple[int, int, int, subprocess.Popen, Any]] = []
    stop_event = threading.Event()

    def _cleanup() -> None:
        stop_event.set()
        if server_procs:
            LOG.info("Shutting down %d policy servers ...", len(server_procs))
            for _, _, _, proc, fh in server_procs:
                _kill_proc_group(proc)
                try:
                    fh.close()
                except Exception:
                    pass
            server_procs.clear()
        if staged_dir is not None and staged_dir.exists():
            LOG.info("Removing staging directory %s ...", staged_dir)
            shutil.rmtree(staged_dir, ignore_errors=True)

    def _handle_sig(signum, _frame):
        LOG.warning("Received signal %d; aborting and cleaning up ...", signum)
        _cleanup()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    failures: List[Tuple[ShardSpec, str]] = []
    progress_lock = threading.Lock()
    completed_count = skipped
    task_done_eps: Dict[str, int] = {t: 0 for t in tasks}
    task_done_succ: Dict[str, int] = {t: 0 for t in tasks}
    for sh in all_shards:
        res_path = shards_root / sh.task / sh.shard_id / "results.json"
        if args.resume and shard_result_valid(res_path, sh.episodes):
            d = json.loads(res_path.read_text())
            task_done_eps[sh.task] += int(d["episodes"])
            task_done_succ[sh.task] += int(d["successes"])

    try:
        if pending_shards:
            effective_ckpt_dir = ckpt_dir
            if not args.no_stage and args.stage_dir:
                staged_dir = _stage_checkpoint(ckpt_dir, ckpt_name, Path(args.stage_dir))
                effective_ckpt_dir = staged_dir

            worker_slots: List[Tuple[int, int, int]] = []
            wid = 0
            for _replica in range(args.servers_per_gpu):
                for gpu_id in gpus:
                    port = args.base_port + wid
                    worker_slots.append((wid, gpu_id, port))
                    wid += 1

            active_slots = worker_slots[: min(len(worker_slots), len(pending_shards))]
            for worker_id, gpu_id, port in active_slots:
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
                srv_log = logs_dir / f"server_w{worker_id:02d}_gpu{gpu_id}_p{port}.log"
                fh = open(srv_log, "w")
                cmd = [
                    args.touchwam_python,
                    str(deploy_py),
                    "--config",
                    str(deploy_cfg),
                    "--ckpt-dir",
                    str(effective_ckpt_dir),
                    "--ckpt-name",
                    ckpt_name,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ]
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(server_repo),
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                server_procs.append((worker_id, gpu_id, port, proc, fh))
                if args.server_launch_stagger > 0:
                    time.sleep(args.server_launch_stagger)

            LOG.info("Launched %d policy servers; waiting for readiness ...", len(server_procs))

            work_q: "queue.Queue[ShardSpec]" = queue.Queue()
            for sh in pending_shards:
                work_q.put(sh)

            t_eval0 = time.monotonic()

            def _worker_loop(worker_id: int, gpu_id: int, port: int, srv_proc: subprocess.Popen) -> None:
                nonlocal completed_count
                try:
                    _wait_for_port("127.0.0.1", port, srv_proc, timeout_s=args.server_ready_timeout)
                except Exception as exc:
                    LOG.error("[w%02d/gpu%d/p%d] Server failed to start: %s", worker_id, gpu_id, port, exc)
                    return
                LOG.info("[w%02d/gpu%d/p%d] Ready.", worker_id, gpu_id, port)

                while not stop_event.is_set():
                    try:
                        sh = work_q.get_nowait()
                    except queue.Empty:
                        return

                    shard_dir = shards_root / sh.task / sh.shard_id
                    shard_dir.mkdir(parents=True, exist_ok=True)
                    eval_log = logs_dir / f"eval_{sh.task}_{sh.shard_id}_w{worker_id:02d}.log"

                    cmd = [
                        args.dexjoco_python,
                        str(eval_py),
                        "--task",
                        sh.task,
                        "--dexjoco-root",
                        args.dexjoco_root,
                        "--regime",
                        args.regime,
                        "--action-space",
                        args.action_space,
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        "--episodes",
                        str(sh.episodes),
                        "--seed",
                        str(sh.seed),
                        "--exec-horizon",
                        str(args.exec_horizon),
                        "--save-videos",
                        str(sh.save_videos),
                        "--output",
                        str(shard_dir),
                    ]
                    if args.randomize_dynamics:
                        cmd.append("--randomize-dynamics")
                    if args.max_steps is not None:
                        cmd.extend(["--max-steps", str(args.max_steps)])
                    if supports_tactile:
                        cmd.extend(["--tactile-mode", args.tactile_mode])
                        if args.tactile_scale is not None:
                            cmd.extend(["--tactile-scale", str(args.tactile_scale)])
                        cmd.extend(["--tactile-collector-dir", args.tactile_collector_dir])

                    env = os.environ.copy()
                    env["MUJOCO_GL"] = "egl"
                    env["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
                    env["PYTHONPATH"] = str(eval_repo)

                    ok = False
                    last_err = ""
                    for attempt in range(args.retries + 1):
                        if stop_event.is_set():
                            break
                        if srv_proc.poll() is not None:
                            last_err = f"server exited with code {srv_proc.returncode}"
                            break
                        t_sh = time.monotonic()
                        with open(eval_log, "w") as efh:
                            res = subprocess.run(cmd, env=env, stdout=efh, stderr=subprocess.STDOUT)
                        dt_sh = time.monotonic() - t_sh
                        res_path = shard_dir / "results.json"
                        if res.returncode == 0 and shard_result_valid(res_path, sh.episodes):
                            d = json.loads(res_path.read_text())
                            with progress_lock:
                                completed_count += 1
                                task_done_eps[sh.task] += int(d["episodes"])
                                task_done_succ[sh.task] += int(d["successes"])
                                done_now = completed_count - skipped
                                rem = len(pending_shards) - done_now
                                elapsed = time.monotonic() - t_eval0
                                eta_min = (elapsed / max(done_now, 1)) * rem / 60.0
                                t_eps = task_done_eps[sh.task]
                                t_succ = task_done_succ[sh.task]
                                LOG.info(
                                    "[%d/%d] [w%02d/g%d] %s %s: %d/%d (%.0f%%) in %.0fs | task=%d/%d (%.1f%%) | elapsed=%.1fm ETA=%.1fm",
                                    completed_count,
                                    len(all_shards),
                                    worker_id,
                                    gpu_id,
                                    sh.task,
                                    sh.shard_id,
                                    d["successes"],
                                    d["episodes"],
                                    100.0 * d["success_rate"],
                                    dt_sh,
                                    t_succ,
                                    t_eps,
                                    100.0 * t_succ / max(t_eps, 1),
                                    elapsed / 60.0,
                                    eta_min,
                                )
                            ok = True
                            break
                        last_err = f"rc={res.returncode}, log={eval_log}"
                        LOG.warning(
                            "[w%02d/g%d] %s %s failed (attempt %d/%d): %s",
                            worker_id,
                            gpu_id,
                            sh.task,
                            sh.shard_id,
                            attempt + 1,
                            args.retries + 1,
                            last_err,
                        )
                    if not ok:
                        with progress_lock:
                            failures.append((sh, last_err))
                    work_q.task_done()

            threads = [
                threading.Thread(
                    target=_worker_loop,
                    args=(wid, gpu_id, port, proc),
                    daemon=True,
                )
                for wid, gpu_id, port, proc, _ in server_procs
            ]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            if not work_q.empty():
                LOG.error("Work queue still has %d unfinished shard(s) after all workers exited.", work_q.qsize())
                return 1
            if failures:
                LOG.error("Evaluation finished with %d failed shard(s):", len(failures))
                for sh, err in failures:
                    LOG.error("  - %s %s: %s", sh.task, sh.shard_id, err)
                return 1

        shards_by_task: Dict[str, List[ShardSpec]] = {t: [] for t in tasks}
        for sh in all_shards:
            shards_by_task[sh.task].append(sh)

        merged_results = []
        for task in tasks:
            merged_results.append(merge_task_shards(task, shards_by_task[task], shards_root, out_dir / task))

        overall = build_overall_summary(
            merged_results,
            checkpoint=str(ckpt_dir / ckpt_name),
            regime=args.regime,
            episodes_per_task=args.episodes,
            shard_size=args.shard_size,
            base_seed=args.seed,
            gpus=gpus,
            servers_per_gpu=args.servers_per_gpu,
            wall_s=time.monotonic() - t_global0,
        )
        (out_dir / "summary.json").write_text(json.dumps(overall, indent=2) + "\n")
        LOG.info(
            "ALL DONE in %.1f min: mean=%.2f%% (single=%.2f%%, bimanual=%.2f%%) -> %s",
            overall["total_wall_s"] / 60.0,
            100.0 * overall["mean_success_rate"],
            100.0 * overall["single_arm_mean_success_rate"],
            100.0 * overall["bimanual_mean_success_rate"],
            out_dir / "summary.json",
        )
        print(json.dumps(overall, indent=2))
        return 0
    finally:
        _cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
