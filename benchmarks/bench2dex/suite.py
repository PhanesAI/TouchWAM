#!/usr/bin/env python3
"""Run/resume the full tasks of one export (multi-task Sharpa or one per-task model) against a persistent server."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import fcntl
import json
import os
import subprocess
from collections import deque
from datetime import datetime, timezone

from benchmarks.bench2dex.checkpoint import MODEL_VARIANTS, inspect_export
from benchmarks.bench2dex.runtime import ROOT, export_tasks, write_json


def publish(output, plan, state, **extra):
    results = []
    for profile in plan["profiles"]:
        for task in plan["tasks"]:
            path = output / task / profile / "summary.json"
            record = json.loads(path.read_text()) if path.exists() else {}
            results.append(
                dict(task=task, profile=profile, **{k: v for k, v in record.items() if k not in ("task", "profile")})
            )
    complete = (all(r.get("complete") for r in results)
                and state in ("complete", "status") and not extra.get("infrastructure_errors"))
    rows = [r for r in results if r.get("completed", 0)]
    summary = dict(
        checkpoint=plan["checkpoint"],
        checkpoint_sha256=plan["checkpoint_sha256"],
        state=state,
        complete=complete,
        completed=sum(r.get("completed", 0) for r in rows),
        target=plan["episodes_per_task_profile"] * len(plan["tasks"]) * len(plan["profiles"]),
        successes=sum(r.get("successes", 0) for r in rows),
        tasks=results,
        updated_at=datetime.now(timezone.utc).isoformat(),
        **extra,
    )
    if complete:
        summary["macro_stable_success_rate"] = sum(r["stable_success_rate"] for r in rows) / len(rows)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--expect-model", choices=MODEL_VARIANTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--touchwam-url", default="ws://127.0.0.1:8848")
    parser.add_argument("--profiles", nargs="+", choices=["none", "cov_only", "inv_only", "inv_cov"], default=["none"])
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--episodes-per-turn", type=int, default=0, help="Alternate tasks after N episodes without changing the planned total.")
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--episodes-per-task", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.episodes_per_task <= 50:
        parser.error("--episodes-per-task must be between 1 and 50")
    if args.expect_model:
        inspect_export(args.ckpt_dir, expected_model=args.expect_model)
    if args.episodes_per_turn < 0:
        parser.error("--episodes-per-turn must be nonnegative")
    output = args.output_dir.resolve()
    if args.status:
        print(json.dumps(publish(output, json.loads((output / "plan.json").read_text()), "status"), indent=2))
        return
    meta = json.loads((args.ckpt_dir / "benchmark_metadata.json").read_text())
    tasks = export_tasks(meta)
    plan = dict(
        schema="touchwam-bench2dex-suite-v2",
        checkpoint=meta["checkpoint_filename"],
        checkpoint_sha256=meta["checkpoint_sha256"],
        checkpoint_dir=str(args.ckpt_dir.resolve()),
        profiles=args.profiles,
        tasks=list(tasks),
        episodes_per_task_profile=args.episodes_per_task,
        model_url=args.touchwam_url,
        record=args.record,
        budget="official per-task expert physics steps x 1.5; policy 20Hz, physics 60Hz",
        scope="Each task/profile reports its own SR; paper aggregate requires all four profiles.",
    )
    if args.episodes_per_turn:
        plan["episodes_per_turn"] = args.episodes_per_turn
    if "arm_command_limits" in meta:
        plan["arm_command_limits"] = meta["arm_command_limits"]
        plan["ik_adapter"] = "reconstruct_train_commands_then_clip_v1"
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".suite.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan_file = output / "plan.json"
    # model_url only names the local port (8881 + GPU); a job resumed on another GPU keeps its plan.
    if plan_file.exists() and {k: v for k, v in json.loads(plan_file.read_text()).items() if k != "model_url"} != {k: v for k, v in plan.items() if k != "model_url"}:
        raise ValueError("Different suite plan; use a new output directory")
    write_json(plan_file, plan)
    write_json(output / "active_run.json", dict(pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat()))
    publish(output, plan, "running")
    errors = []
    pending = deque((profile, task) for profile in args.profiles for task in tasks)
    while pending:
        profile, task = pending.popleft()
        target = output / task / profile
        target.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(ROOT / "benchmarks/bench2dex/batch.py"),
            "--task",
            task,
            "--anchor-dir",
            str((args.anchor_root / task).resolve()),
            "--ckpt-dir",
            str(args.ckpt_dir.resolve()),
            "--output-dir",
            str(target),
            "--touchwam-url",
            args.touchwam_url,
            "--num-episodes",
            str(args.episodes_per_task),
            "--generalization-profile",
            profile,
            "--timeout",
            str(args.timeout),
            "--record" if args.record else "--no-record",
            "--video-root", str(output),
        ]
        if args.episodes_per_turn:
            command += ["--max-new-episodes", str(args.episodes_per_turn)]
        print(f"Starting {task} / {profile}", flush=True)
        with (target / "batch.log").open("a") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            while True:
                try:
                    code = child.wait(timeout=20)
                    break
                except subprocess.TimeoutExpired:
                    publish(output, plan, "running", active_task=task, active_profile=profile)
        if code:
            errors.append(dict(task=task, profile=profile, returncode=code))
        if not code and not json.loads((target / "summary.json").read_text())["complete"]:
            pending.append((profile, task))
        publish(output, plan, "running", infrastructure_errors=errors)
    if args.record:
        from benchmarks.bench2dex.videos import export_completed

        progress = publish(output, plan, "exporting_videos", infrastructure_errors=errors)
        index, _ = export_completed(output)
        if index["errors"]:
            errors.append(dict(stage="video_export", errors=index["errors"], log=str(output / "videos/index.json")))
        elif index["exported"] != progress["completed"]:
            errors.append(dict(stage="video_export", expected=progress["completed"], exported=index["exported"],
                               log=str(output / "videos/index.json")))
    result = publish(output, plan, "error" if errors else "complete", infrastructure_errors=errors)
    print(json.dumps(result, indent=2), flush=True)
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
