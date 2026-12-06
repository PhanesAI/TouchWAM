#!/usr/bin/env python3
"""Bench2Dex evaluation entry point: export, check, serve, rollout, eval and videos.

TouchWAM and TouchWAM run the same protocol; the checkpoint selects the model.
Use --dry-run before a subcommand to inspect its command without starting work.
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.bench2dex.checkpoint import MODEL_VARIANTS, complete_checkpoint, inspect_export


def environment():
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def simulator(env):
    """The Bench2Dex checkout and its Isaac Sim interpreter, both outside this repository."""
    root, interpreter = env.get("BENCH2DEX_ROOT"), env.get("BENCH2DEX_PYTHON")
    if not root or not interpreter:
        raise ValueError("rollout requires BENCH2DEX_ROOT and BENCH2DEX_PYTHON; see benchmarks/bench2dex/README.md")
    root = Path(root).resolve()
    entry = root / "run_policy.py"
    if entry.is_file() and "TOUCHWAM_EVAL_ROOT" not in entry.read_text():
        raise ValueError(f"{entry} lacks the evaluation hooks; apply benchmarks/bench2dex/patches/bench2dex-touchwam-eval.patch")
    return root, interpreter


def execute(command, env, dry_run, cwd=None):
    if dry_run:
        print(json.dumps({"command": command, "cwd": str(cwd or Path.cwd()),
                          "environment": {k: env[k] for k in (
                              "CUDA_VISIBLE_DEVICES", "NPROC_PER_NODE", "PYTORCH_CUDA_ALLOC_CONF"
                          ) if k in env}}, ensure_ascii=False))
        return
    if cwd:
        os.chdir(cwd)
    os.execvpe(command[0], command, env)


def serve(args, rest, env):
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")
    if not args.ckpt_dir:
        raise ValueError("serve requires --ckpt-dir or CKPT_DIR")
    ckpt = Path(args.ckpt_dir).resolve()
    name = args.ckpt_name
    if not args.dry_run:
        name = complete_checkpoint(ckpt, name).name
    env.pop("PYTHONPATH", None)
    env.update(PYTHONNOUSERSITE="1", CUDA_HOME=sys.prefix)
    cmd = [sys.executable, str(ROOT / "scripts/deploy.py"), "--config", str(ROOT / "configs/deploy_bench2dex_4090.yaml"),
           "--ckpt-dir", str(ckpt), "--device", "cuda:0", "--host", "127.0.0.1", "--port", "8848"]
    if name:
        cmd += ["--ckpt-name", name]
    execute(cmd + rest, env, args.dry_run, ROOT)


def rollout(args, rest, env):
    if not args.ckpt_dir or not args.task:
        raise ValueError("rollout requires --ckpt-dir and --task (or CKPT_DIR/TASK_NAME)")
    if not re.fullmatch(r"\d+_[a-z0-9_]+", args.task):
        raise ValueError("--task must be a Bench2Dex scene name")
    # Recording is independent of the images sent to the policy. Keep native
    # camera pixels and every 20 Hz control frame for contact-level review.
    env.setdefault("DEX2BENCH_RECORD_RES", "0")
    env.setdefault("DEX2BENCH_RECORD_FORMAT", "mp4")
    env.setdefault("DEX2BENCH_RECORD_CAMS", "cam_stereo_left,cam_wrist_left,cam_wrist_right")
    env.setdefault("DEX2BENCH_RECORD_JPEG", "90")
    env.setdefault("DEX2BENCH_RECORD_STRIDE", "1")
    ckpt = Path(args.ckpt_dir).resolve()
    output = Path(args.output_dir or env.get("RESULT_DIR", ROOT / "outputs" / f"eval_{args.task}_{datetime.now():%Y%m%d_%H%M%S}")).resolve()
    root, interpreter = simulator(env)
    # The simulator imports benchmarks.bench2dex.policy from this checkout and
    # must not inherit the model environment's packages.
    env.pop("PYTHONPATH", None)
    env.update(PATH=f"{Path(interpreter).parent}{os.pathsep}{env.get('PATH', '')}", PYTHONNOUSERSITE="1",
               TOUCHWAM_EVAL_ROOT=str(ROOT), OMNI_KIT_ACCEPT_EULA="YES")
    # The export names its robot; exports made before per-robot metadata are Sharpa.
    robot_key = "multi_iiwa7_with_sharpa"
    if (ckpt / "benchmark_metadata.json").is_file():
        meta = json.loads((ckpt / "benchmark_metadata.json").read_text())
        if args.task not in meta.get("task_prompts", {args.task: None}):
            raise ValueError(f"{args.task} is not a task of this export: {sorted(meta['task_prompts'])}")
        robot_key = meta.get("robot_key", robot_key)
    cmd = [interpreter, "run_policy.py", "--policy-type", "TOUCHWAM", "--policy-name", f"touchwam_{args.task}",
           "--task", f"scenes/{args.task}.yaml", "--robot-key", robot_key, "--active-dof",
           "--ckpt-dir", str(ckpt), "--touchwam-assets-dir", str(ckpt),
           "--touchwam-url", env.get("TOUCHWAM_URL", "ws://127.0.0.1:8848"), "--enable-rgb", "--headless",
           "--num-episodes", env.get("NUM_EPISODES", "1"), "--episode-steps", env.get("EPISODE_STEPS", "32"),
           "--generalization-profile", env.get("GENERALIZATION_PROFILE", "none"),
           "--output-dir", str(output), "--log-level", "INFO"]
    anchor = args.anchor_hdf5 or env.get("ANCHOR_HDF5")
    if anchor:
        cmd += ["--anchor-hdf5", str(Path(anchor).resolve())]
    elif (ckpt / "eval_anchor_val.hdf5").is_file():
        cmd += ["--anchor-hdf5", str(ckpt / "eval_anchor_val.hdf5")]
    execute(cmd + rest, env, args.dry_run, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true", help="Print commands only; put before the subcommand")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("export", help="Publish one trained checkpoint as a self-contained evaluation directory",
                   add_help=False, allow_abbrev=False)
    p = sub.add_parser("check", help="Inspect an exported checkpoint without loading a model", allow_abbrev=False)
    p.add_argument("--ckpt-dir", required=True, type=Path)
    p.add_argument("--expect-model", choices=MODEL_VARIANTS)
    p.add_argument("--sha256", action="store_true", help="Also read the full weight file and verify its SHA256")
    p = sub.add_parser("serve", help="Serve an explicit checkpoint using the 4090 config", add_help=False, allow_abbrev=False)
    p.add_argument("--ckpt-dir", default=os.environ.get("CKPT_DIR"))
    p.add_argument("--ckpt-name")
    p = sub.add_parser("eval", help="Run the export's task suite; --managed also starts the model", add_help=False, allow_abbrev=False)
    p.add_argument("--managed", action="store_true")
    p = sub.add_parser("rollout", help="One short rollout against a running model", add_help=False, allow_abbrev=False)
    p.add_argument("--task", default=os.environ.get("TASK_NAME"))
    p.add_argument("--ckpt-dir", default=os.environ.get("CKPT_DIR"))
    p.add_argument("--anchor-hdf5")
    p.add_argument("--output-dir")
    sub.add_parser("videos", help="Export completed evaluation recordings to MP4", add_help=False, allow_abbrev=False)
    args, rest = parser.parse_known_args(argv)
    if rest[:1] == ["--"]:
        rest = rest[1:]
    env = environment()
    try:
        if args.command == "export":
            execute([sys.executable, str(HERE / "export.py"), *rest], env, args.dry_run, ROOT)
        elif args.command == "check":
            if rest:
                parser.error("unrecognized arguments: " + " ".join(rest))
            if args.dry_run:
                command = [sys.executable, str(Path(__file__).resolve()), "check", "--ckpt-dir", str(args.ckpt_dir.resolve())]
                if args.expect_model:
                    command += ["--expect-model", args.expect_model]
                if args.sha256:
                    command += ["--sha256"]
                execute(command, env, True, ROOT)
            else:
                print(json.dumps(inspect_export(args.ckpt_dir, expected_model=args.expect_model,
                                                verify_sha256=args.sha256), ensure_ascii=False, indent=2))
        elif args.command == "serve":
            if "--help" in rest or "-h" in rest:
                execute([sys.executable, str(ROOT / "scripts/deploy.py"), "--help"], env, args.dry_run, ROOT)
            else:
                serve(args, rest, env)
        elif args.command == "rollout":
            if "--help" in rest or "-h" in rest:
                print("rollout --task SCENE --ckpt-dir DIR [--anchor-hdf5 FILE] [--output-dir DIR] [run_policy.py options]\n"
                      "Default: one 32-step rollout; requires the Bench2Dex simulator environment.")
            else:
                rollout(args, rest, env)
        elif args.command == "eval":
            target = "managed.py" if args.managed else "suite.py"
            execute([sys.executable, str(HERE / target), *rest], env, args.dry_run, ROOT)
        elif args.command == "videos":
            execute([sys.executable, str(HERE / "videos.py"), *rest], env, args.dry_run, ROOT)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
