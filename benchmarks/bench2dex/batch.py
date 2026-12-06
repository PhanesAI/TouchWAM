#!/usr/bin/env python3
"""Resumable Sharpa evaluation; fresh simulator per rollout, persistent model server."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone

from benchmarks.bench2dex.runtime import TOUCHWAM_VERSION, entry_command, run_child, tactile_gap, tactile_sensors, write_json
from benchmarks.utils.transport import WSPolicyClient


def wait_for_simulator_memory(url, directory):
    """Optional shared-GPU gate for this evaluation deployment."""
    if shutil.disk_usage(directory).free < 2 * 2**30:
        raise RuntimeError("Less than 2 GiB remains for recordings; evaluation can resume after space is available")
    minimum = int(os.environ.get("TOUCHWAM_EVAL_MIN_FREE_GPU_MIB", "0"))
    # No simulator is running here. Drop the completed episode's action buffer
    # and unused CUDA cache before starting another Isaac process.
    with WSPolicyClient(url, timeout=1200) as client:
        client.reset()
    if not minimum:
        return
    server_pid = int(os.environ.get("TOUCHWAM_EVAL_SERVER_PID", "0"))
    idle_seconds = float(os.environ.get("TOUCHWAM_EVAL_GPU_IDLE_SECONDS", "0"))
    idle_since = None
    while True:
        free = int(subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
        pids = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).splitlines()
        others = [int(x.strip()) for x in pids if x.strip().isdigit() and int(x.strip()) != server_pid] if server_pid else []
        if free >= minimum and not others:
            if idle_since is None:
                idle_since = time.monotonic()
        else:
            idle_since = None
        ready = idle_since is not None and time.monotonic() - idle_since >= idle_seconds
        write_json(directory / "gpu_wait.json", dict(free_mib=free, required_mib=minimum,
                                                     other_gpu_pids=others, ready=ready, updated_at=time.time()))
        if ready:
            return
        print(f"Waiting for simulator GPU memory: {free}/{minimum} MiB free; other compute PIDs={others}", flush=True)
        time.sleep(15)


def interval(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def summarize(rows, target, task, profile="none"):
    successes = sum(row.get("stable_success") is True and not row.get("error") for row in rows)
    total = len(rows)
    groups = {}
    for name in sorted({row["eval_anchor"]["training_split"] for row in rows}):
        group = [r for r in rows if r["eval_anchor"]["training_split"] == name]
        wins = sum(r.get("stable_success") is True and not r.get("error") for r in group)
        groups[name] = {"completed": len(group), "successes": wins, "stable_success_rate": wins / len(group)}
    return {
        "target_episodes": target, "completed": total, "successes": successes,
        "stable_success_rate": successes / total if total else None,
        "wilson_95_interval": interval(successes, total),
        "complete": total == target,
        "errors": sum(bool(row.get("error")) for row in rows),
        "termination_counts": dict(Counter(r.get("terminated_reason") for r in rows)),
        "robot_constraint_violation_episodes": sum(bool(r.get("robot_constraint_violation")) for r in rows),
        "ik_failed_arm_targets": sum(r.get("touchwam_adapter", {}).get("ik_failed_arm_targets", 0) for r in rows),
        "ik_projected_arm_targets": sum(r.get("touchwam_adapter", {}).get("ik_projected_arm_targets", 0) for r in rows),
        "by_training_split": groups,
        "task": task, "profile": profile,
        "scope": "One generalization profile with fixed benchmark anchors; not the paper's four-profile macro SR.",
    }


def load_rows(output, plan):
    rows = []
    for ep in plan["episodes"]:
        path = output / "episodes" / f"{ep['episode_index']:04d}" / "result.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["episode_index"] != ep["episode_index"] or row["seed"] != ep["seed"]:
                raise ValueError(f"Result identity mismatch: {path}")
            rows.append(row)
    return rows


def publish(output, rows, plan, state, **extra):
    summary = summarize(rows, len(plan["episodes"]), plan["task"], plan["profile"])
    if state != "complete":
        summary["complete"] = False
    summary.update(state=state, updated_at=datetime.now(timezone.utc).isoformat(), **extra)
    write_json(output / "summary.json", summary)
    tmp = output / "per_episode.jsonl.tmp"
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    tmp.replace(output / "per_episode.jsonl")
    rate = summary["stable_success_rate"]
    print(f"[{state}] {len(rows)}/{len(plan['episodes'])} complete; "
          f"stable success {summary['successes']}/{len(rows)} "
          f"({rate:.1%})" if rate is not None else f"[{state}] 0 completed", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--touchwam-url", default=os.environ.get("TOUCHWAM_URL", "ws://127.0.0.1:8848"))
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--max-new-episodes", type=int, default=0, help="Yield after this many new episodes; keep the full evaluation plan for resume. Zero runs all.")
    parser.add_argument("--task", default=None, help="Task scene name; defaults to the anchor manifest's task")
    parser.add_argument("--episode-steps", type=int, default=None, help="Default: the official 1.5x expert budget from the anchor manifest")
    parser.add_argument("--generalization-profile", choices=["none", "cov_only", "inv_only", "inv_cov"], default="none")
    parser.add_argument("--seed", type=int, default=None, help="Namespace base (none/cov/inv: 100000000; inv_cov: 200000000)")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--max-attempts", type=int, default=2, help="Infrastructure attempts per episode; task failures are never retried.")
    parser.add_argument("--episodes-per-process", type=int, default=int(os.environ.get("TOUCHWAM_EPISODES_PER_PROCESS", "1")),
                        help="Consecutive episodes one simulator process runs before it restarts (saves the simulator "
                             "start per episode). Seeds, anchors and scenes are those of one process per episode. "
                             "Episodes a group does not finish fall back to one process each. Ignored with --record.")
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video-root", type=Path, help="Suite output root for automatic MP4s; defaults to this batch output")
    parser.add_argument("--status", action="store_true", help="Print saved summary without running simulation.")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 200000000 if args.generalization_profile == "inv_cov" else 100000000
    output = args.output_dir.resolve()
    if args.status:
        print((output / "summary.json").read_text())
        return
    anchor_manifest = json.loads((args.anchor_dir / "anchors.json").read_text())
    task = args.task or anchor_manifest.get("task")
    if not task:
        parser.error("--task is required when the anchor manifest names none")
    if not re.fullmatch(r"\d+_[a-z0-9_]+", task):
        parser.error("Task must be a Bench2Dex scene name")
    if anchor_manifest.get("task", task) != task:
        parser.error("Task differs from anchor manifest")
    task_id = int(task.split("_", 1)[0])
    if args.episode_steps is None:
        args.episode_steps = anchor_manifest.get("episode_steps")
        if args.episode_steps is None:
            parser.error("Full tasks need an official episode_steps budget in anchors.json or --episode-steps")
    if min(args.num_episodes, args.episode_steps, args.max_attempts, args.episodes_per_process) < 1 or args.timeout <= 0 or args.max_new_episodes < 0:
        parser.error("Counts, steps and timeout must be positive")
    anchors = anchor_manifest["anchors"]
    if args.num_episodes > len(anchors):
        parser.error("Need one distinct anchor per episode; prepare enough anchors first")
    anchors = anchors[:args.num_episodes]
    weights = sorted(args.ckpt_dir.glob("checkpoint_step_*.safetensors"), key=lambda p: int(p.stem.rsplit('_', 1)[1]))
    if not weights:
        parser.error("No checkpoint in --ckpt-dir")
    metadata = json.loads((args.ckpt_dir / "benchmark_metadata.json").read_text())
    if (metadata.get("checkpoint_filename") != weights[-1].name
            or metadata.get("checkpoint_bytes") != weights[-1].stat().st_size
            or task not in metadata.get("task_prompts", {})):
        parser.error("Checkpoint export identity or task differs from evaluation")
    # Input identities prevent resuming into a different protocol by accident.
    plan = {
        "schema": "touchwam-bench2dex-batch-v1", "profile": args.generalization_profile,
        "checkpoint": str(weights[-1].resolve()), "checkpoint_bytes": weights[-1].stat().st_size,
        "model_url": args.touchwam_url, "episode_steps": args.episode_steps,
        "seed_namespace": args.seed, "record": args.record,
        "control_rate_hz": 20, "dwell_time_s": 0.5, "early_stop": True,
        "policy_name": f"touchwam_task{task_id}_" + weights[-1].stem.removeprefix("checkpoint_"),
        "episodes": [{**anchor, "seed": args.seed + task_id * 100000 + i} for i, anchor in enumerate(anchors)],
        "task": task, "checkpoint_sha256": metadata.get("checkpoint_sha256"),
        "anchors_sha256": hashlib.sha256((args.anchor_dir / "anchors.json").read_bytes()).hexdigest(),
    }
    if "arm_command_limits" in metadata:
        plan["arm_command_limits"] = metadata["arm_command_limits"]
        plan["ik_adapter"] = "reconstruct_train_commands_then_clip_v1"
    if metadata.get("model_version") == TOUCHWAM_VERSION:
        plan["model_version"] = TOUCHWAM_VERSION
        plan["tactile"] = "live_bench2dex_20hz_history4_native240_rgb224_area32_v1"
    for anchor in anchors:
        if not (args.anchor_dir / anchor["file"]).is_file():
            parser.error(f"Missing anchor: {anchor['file']}")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".batch.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Existing output uses a different evaluation plan; use its original arguments or a new directory")
    write_json(plan_path, plan)
    write_json(output / "active_run.json", {"pid": os.getpid(), "output_dir": str(output), "started_at": datetime.now(timezone.utc).isoformat()})
    rows = load_rows(output, plan)
    publish(output, rows, plan, "running")
    started = time.monotonic()
    newly_completed = 0
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)

    def save_video(result_path):
        if args.record:
            from benchmarks.bench2dex.videos import export_episode

            export_episode((args.video_root or output).resolve(), result_path,
                           batch_dir=output, task=task, profile=args.generalization_profile)

    visualization_episodes = int(os.environ.get("TOUCHWAM_VISUALIZE_EPISODES", "0"))

    def rollout_command(first, count, target):
        return entry_command("rollout", "--num-episodes", str(count), "--start-episode", str(first),
                             "--episode-steps", str(args.episode_steps), "--seed", str(args.seed),
                             "--inv-cov-seed", str(args.seed),
                             "--generalization-profile", args.generalization_profile,
                             "--generalization-split", "seen", "--early-stop",
                             "--policy-name", plan["policy_name"], "--output-dir", str(target))

    def run_group(group):
        """Several consecutive episodes in one simulator process; returns how many completed."""
        first, last = group[0]["episode_index"], group[-1]["episode_index"]
        base = output / "groups" / f"{first:04d}-{last:04d}"
        base.mkdir(parents=True, exist_ok=True)
        attempt = len(list(base.glob("attempt_*"))) + 1
        attempt_dir = base / f"attempt_{attempt:02d}"
        attempt_dir.mkdir()
        # The simulator picks each episode's anchor from the directory by episode index,
        # the same file the plan names for it.
        command = rollout_command(first, len(group), attempt_dir) + ["--anchor-dir", str(args.anchor_dir.resolve())]
        env = {**os.environ, "CKPT_DIR": str(args.ckpt_dir.resolve()), "TOUCHWAM_URL": args.touchwam_url,
               "TASK_NAME": task, "TOUCHWAM_RECORD_PREDICTIONS": "0"}
        print(f"Episodes {first}-{last}/{len(anchors)} in one simulator process; attempt={attempt}", flush=True)
        write_json(attempt_dir / "command.json", command)
        wait_for_simulator_memory(args.touchwam_url, attempt_dir)
        try:
            returncode = run_child(command, env, attempt_dir / "sim.log", args.timeout * len(group))
        except subprocess.TimeoutExpired:
            returncode = -signal.SIGTERM
        result_file = attempt_dir / "per_episode.jsonl"
        results = [json.loads(line) for line in result_file.read_text().splitlines() if line.strip()] if result_file.exists() else []
        planned = {e["episode_index"]: e for e in group}
        completed = 0
        for row in results:
            anchor = planned.get(row.get("episode_index"))
            adapter_file = attempt_dir / f"touchwam_episode_{row.get('episode_index', 0):04d}.json"
            if (anchor is None or row.get("error") or row.get("terminated_reason") not in ("max_steps", "stable_success")
                    or not adapter_file.is_file()):
                continue
            if row["seed"] != anchor["seed"]:
                raise ValueError("Simulator seed/index does not match evaluation plan")
            adapter = json.loads(adapter_file.read_text())
            if metadata.get("model_version") == TOUCHWAM_VERSION:
                gap = tactile_gap(adapter.get("tactile", {}), adapter["policy_steps"], sensors=tactile_sensors(metadata))
                if gap:
                    raise RuntimeError(f"Episode {row['episode_index']} did not consume complete live tactile "
                                       f"observations ({gap}): {adapter.get('tactile')}")
            episode_dir = output / "episodes" / f"{row['episode_index']:04d}"
            episode_dir.mkdir(parents=True, exist_ok=True)
            row.update(eval_anchor=anchor, touchwam_adapter=adapter, eval_attempt=attempt,
                       eval_attempt_dir=str(attempt_dir.relative_to(output)), simulator_exit_code=returncode,
                       eval_group=[first, last])
            write_json(episode_dir / "result.json", row)
            completed += 1
        print(f"Episodes {first}-{last}: {completed}/{len(group)} complete; exit={returncode}", flush=True)
        return completed

    try:
        for position, ep in enumerate(plan["episodes"]):
            idx = ep["episode_index"]
            if any(row["episode_index"] == idx for row in rows):
                # A previous interruption may have happened after saving the
                # evaluation result but before publishing its MP4.
                save_video(output / "episodes" / f"{idx:04d}" / "result.json")
                continue
            if args.max_new_episodes and newly_completed >= args.max_new_episodes:
                break
            if args.episodes_per_process > 1 and not args.record and idx > visualization_episodes:
                group = [ep]
                for following in plan["episodes"][position + 1:]:
                    if (len(group) >= args.episodes_per_process
                            or following["episode_index"] != group[-1]["episode_index"] + 1
                            or any(row["episode_index"] == following["episode_index"] for row in rows)
                            or (args.max_new_episodes and newly_completed + len(group) >= args.max_new_episodes)):
                        break
                    group.append(following)
                if len(group) > 1:
                    newly_completed += run_group(group)
                    rows = load_rows(output, plan)
                    publish(output, rows, plan, "running", elapsed_s=round(time.monotonic() - started, 1))
                    if any(row["episode_index"] == idx for row in rows):
                        continue
                    # The group produced nothing for this episode: give it its own process and retries.
            ep_dir = output / "episodes" / f"{idx:04d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            prior_attempts = len(list(ep_dir.glob("attempt_*")))
            for attempt in range(prior_attempts + 1, prior_attempts + 1 + args.max_attempts):
                attempt_dir = ep_dir / f"attempt_{attempt:02d}"
                attempt_dir.mkdir()
                command = rollout_command(idx, 1, attempt_dir) + ["--anchor-hdf5", str((args.anchor_dir / ep["file"]).resolve())]
                if args.record:
                    command += ["--record-all", "--record-dir", str(attempt_dir / "recordings")]
                env = {**os.environ, "CKPT_DIR": str(args.ckpt_dir.resolve()), "TOUCHWAM_URL": args.touchwam_url,
                       "TASK_NAME": task}
                env.update(TOUCHWAM_RECORD_PREDICTIONS="1" if idx <= visualization_episodes else "0",
                           TOUCHWAM_PREDICTION_GROUP="evaluation", TOUCHWAM_PREDICTION_EPISODE=str(idx),
                           TOUCHWAM_PREDICTION_ATTEMPT=f"attempt_{attempt:02d}")
                print(f"Episode {idx}/{len(anchors)}; anchor={ep['file']}; seed={ep['seed']}; attempt={attempt}", flush=True)
                write_json(attempt_dir / "command.json", command)
                wait_for_simulator_memory(args.touchwam_url, attempt_dir)
                try:
                    returncode = run_child(command, env, attempt_dir / "sim.log", args.timeout)
                except subprocess.TimeoutExpired:
                    returncode = -signal.SIGTERM
                result_file = attempt_dir / "per_episode.jsonl"
                results = [json.loads(line) for line in result_file.read_text().splitlines() if line.strip()] if result_file.exists() else []
                if len(results) != 1 or results[0].get("error") or results[0].get("terminated_reason") not in ("max_steps", "stable_success"):
                    print(f"Infrastructure/inference error at episode {idx}: exit={returncode}; see {attempt_dir / 'sim.log'}", flush=True)
                    if attempt == prior_attempts + args.max_attempts:
                        raise RuntimeError(f"Episode {idx} incomplete after {args.max_attempts} attempts; resume after fixing it")
                    continue
                row = results[0]
                if row["episode_index"] != idx or row["seed"] != ep["seed"]:
                    raise ValueError("Simulator seed/index does not match evaluation plan")
                adapter = json.loads((attempt_dir / f"touchwam_episode_{idx:04d}.json").read_text())
                if metadata.get("model_version") == TOUCHWAM_VERSION:
                    touch = adapter.get("tactile", {})
                    gap = tactile_gap(touch, adapter["policy_steps"], sensors=tactile_sensors(metadata))
                    if gap:
                        raise RuntimeError(f"Episode {idx} did not consume complete live tactile observations ({gap}): {touch}")
                row.update(eval_anchor=ep, touchwam_adapter=adapter, eval_attempt=attempt,
                           eval_attempt_dir=str(attempt_dir.relative_to(output)), simulator_exit_code=returncode)
                write_json(ep_dir / "result.json", row)
                rows = load_rows(output, plan)
                save_video(ep_dir / "result.json")
                newly_completed += 1
                rows = load_rows(output, plan)
                publish(output, rows, plan, "running", elapsed_s=round(time.monotonic() - started, 1))
                break
        publish(output, rows, plan, "complete" if len(rows) == len(plan["episodes"]) else "paused_between_tasks",
                elapsed_s=round(time.monotonic() - started, 1))
    except KeyboardInterrupt:
        publish(output, rows, plan, "interrupted")
        raise SystemExit(130)
    except Exception as exc:
        publish(output, rows, plan, "error", error=str(exc))
        raise


if __name__ == "__main__":
    main()
