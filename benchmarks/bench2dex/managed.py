#!/usr/bin/env python3
"""Verified model -> one real-model smoke rollout per exported task -> configured task evaluations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import os
import signal
import subprocess
import time

from benchmarks.bench2dex.checkpoint import MODEL_VARIANTS, inspect_export
from benchmarks.bench2dex.runtime import (ROOT, TOUCHWAM_VERSION, entry_command, export_tasks, run_child,
                                          tactile_gap, tactile_sensors, write_json)


def text_options(args, ckpt_dir):
    """Pre-encoded prompts by default; otherwise encode online on the requested device."""
    if args.text_encoder_device:
        return [f"optimization.text_encoder_device={args.text_encoder_device}", "optimization.prompt_embed_file=null"]
    if not (Path(ckpt_dir) / "prompt_embeds.safetensors").is_file():
        raise ValueError("Missing prompt_embeds.safetensors; run scripts/precompute/build_prompt_embeds.py "
                         f"--ckpt-dir {ckpt_dir} or pass --text-encoder-device cpu")
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8848)
    parser.add_argument("--use-existing-server", action="store_true", help="Reuse a service after verifying its checkpoint handshake")
    parser.add_argument("--expect-model", choices=MODEL_VARIANTS, help="Reject an export of a different architecture")
    parser.add_argument("--smoke-only", action="store_true", help="Stop after the real-model 32-step rollout of each task")
    parser.add_argument("--keep-server", action="store_true", help="Leave a newly started model service running after this job")
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--profiles", nargs="+", choices=["none", "cov_only", "inv_only", "inv_cov"], default=["none"],
                        help="Generalization profiles to evaluate with this one model service "
                             "(paper names: None, Equi. = cov_only, Inv. = inv_only, Full = inv_cov)")
    parser.add_argument("--text-encoder-device", help="Encode prompts online on this device (e.g. cpu) instead of prompt_embeds.safetensors")
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true",
                        help="Serve with torch.compile (about 15%% faster inference for touchwam-va after a one-off "
                             "warm-up; tactile models do not support it)")
    args = parser.parse_args()
    if not 1 <= args.episodes_per_task <= 50:
        parser.error("--episodes-per-task must be between 1 and 50")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = dict(
        pid=os.getpid(),
        started_at=time.time(),
        checkpoint_dir=str(args.ckpt_dir.resolve()),
        output_dir=str(out),
        port=args.port,
    )

    def update(status, **extra):
        state.update(status=status, updated_at=time.time(), **extra)
        write_json(out / "supervisor.json", state)
        print(json.dumps(state), flush=True)

    server = None
    try:
        meta = json.loads((args.ckpt_dir / "benchmark_metadata.json").read_text())
        weights = args.ckpt_dir / meta["checkpoint_filename"]
        if weights.stat().st_size != meta["checkpoint_bytes"]:
            raise RuntimeError("Checkpoint incomplete")
        contract = inspect_export(args.ckpt_dir, expected_model=args.expect_model, verify_sha256=True)
        update("checkpoint_verified", checkpoint_sha256=meta["checkpoint_sha256"], model_contract=contract)
        env = {**os.environ, "CKPT_DIR": str(args.ckpt_dir.resolve())}
        if args.use_existing_server:
            update("connecting_existing_model")
        else:
            server_cmd = entry_command("serve", "--port", str(args.port), *text_options(args, args.ckpt_dir.resolve()),
                                       *(["optimization.compile.enabled=true"] if args.compile else []))
            with (out / "server.log").open("a") as log:
                server = subprocess.Popen(server_cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            update("loading_model", server_pid=server.pid, server_command=server_cmd)
        from websockets.exceptions import WebSocketException

        from benchmarks.utils.transport import WSPolicyClient

        url = f"ws://127.0.0.1:{args.port}"
        deadline = time.monotonic() + 900
        while True:
            if server is not None and server.poll() is not None:
                raise RuntimeError(f"Model service exited {server.returncode}; see server.log")
            client = WSPolicyClient(url, timeout=5, open_timeout=3)
            try:
                pong = client.ping()
            except (OSError, TimeoutError, WebSocketException):
                pong = {}
            finally:
                client.close()
            if pong:
                if pong.get("checkpoint", {}).get("sha256") != meta["checkpoint_sha256"]:
                    raise RuntimeError("Model service is serving a different checkpoint")
                if (meta.get("model_version") == TOUCHWAM_VERSION
                        and pong.get("tactile", {}).get("model_version") != TOUCHWAM_VERSION):
                    raise RuntimeError("TouchWAM service does not advertise its tactile input contract")
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Model service not ready")
            time.sleep(5)
        update("model_ready", handshake=pong)
        smoke_results = []
        smoke_root = out / "model_smoke" / str(time.time_ns())
        for task in export_tasks(meta):
            target = smoke_root / task
            target.mkdir(parents=True, exist_ok=True)
            command = entry_command("rollout", "--episode-steps", "32",
                                    "--anchor-hdf5", str((args.anchor_root / task / "episode_000000.hdf5").resolve()),
                                    "--output-dir", str(target))
            update("model_smoke", active_task=task)
            with WSPolicyClient(url, timeout=600) as client:
                client.reset()
            code = run_child(command, {**env, "TASK_NAME": task, "TOUCHWAM_URL": url},
                             target / "sim.log", timeout=1200)
            if code != 0:
                raise RuntimeError(f"Model smoke failed for {task}; inspect its sim.log")
            rows = [
                json.loads(line) for line in (target / "per_episode.jsonl").read_text().splitlines() if line.strip()
            ]
            adapter = json.loads((target / "touchwam_episode_0001.json").read_text())
            if len(rows) != 1 or rows[0].get("error") or adapter["smoke_hold"] or adapter["policy_steps"] != 32:
                raise RuntimeError(f"Incomplete real-model smoke for {task}")
            if meta.get("model_version") == TOUCHWAM_VERSION:
                touch = adapter.get("tactile", {})
                gap = tactile_gap(touch, 32, sensors=tactile_sensors(meta))
                if gap:
                    raise RuntimeError(f"Incomplete live tactile smoke for {task} ({gap}): {touch}")
            smoke_results.append(dict(task=task, adapter=adapter))
        update("smoke_passed", smoke_results=smoke_results)
        if args.smoke_only:
            update("smoke_complete")
            return
        command = [
            sys.executable,
            str(ROOT / "benchmarks/bench2dex/suite.py"),
            "--ckpt-dir",
            str(args.ckpt_dir.resolve()),
            "--anchor-root",
            str(args.anchor_root.resolve()),
            "--output-dir",
            str(out),
            "--touchwam-url",
            url,
            "--episodes-per-task", str(args.episodes_per_task),
            "--profiles", *args.profiles,
            "--record" if args.record else "--no-record",
            "--episodes-per-turn", "10",
        ]
        with (out / "suite.log").open("a") as log:
            suite = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        update("evaluating", suite_pid=suite.pid, suite_command=command)
        code = suite.wait()
        update("complete" if code == 0 else "evaluation_error", suite_returncode=code)
        if code:
            raise SystemExit(code)
    except Exception as exc:
        update("error", error=str(exc))
        raise
    finally:
        # Only our own Popen child; a service reused by --use-existing-server
        # belongs to the caller and must stay running.
        if server is not None and not args.keep_server and server.poll() is None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(server.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                server.wait()
            update(state["status"], server_stopped=True)


if __name__ == "__main__":
    main()
