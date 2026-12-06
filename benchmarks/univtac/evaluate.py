"""Evaluate a fine-tuned TouchWAM in a separate, existing UniVTAC installation.

``--check`` validates local artifacts without loading weights or Isaac Sim.
Normal execution must use the Python environment containing Isaac Lab/TacEx
and TouchWAM's inference dependencies. No external source files are modified.
Run through benchmarks/univtac/eval.sh; see benchmarks/univtac/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback


EVALUATOR_FILES = (Path(__file__), Path(__file__).with_name("policy.py"),
                   Path(__file__).parents[2] / "touchwam/data/utils/franka_kinematics.py")
DEFAULT_NAME = "prompt_embeds.safetensors"


class EvaluationOutOfMemory(RuntimeError):
    """Abort after persisting the failed seed; later seeds remain unattempted."""


def _is_out_of_memory(error):
    import torch
    return isinstance(error, (torch.OutOfMemoryError, MemoryError)) or (
        isinstance(error, RuntimeError) and "cuda out of memory" in str(error).lower())


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", type=Path, required=True, help="Fine-tuned UniVTAC checkpoint directory")
    result.add_argument("--checkpoint-name", help="Specific model.safetensors or checkpoint_step_N.safetensors (default: latest)")
    result.add_argument("--univtac-root", type=Path, required=True, help="Existing UniVTAC simulator directory")
    result.add_argument("--task", default="insert_hole")
    result.add_argument("--task-config", default="clean", help="UniVTAC task-config name or YAML path")
    result.add_argument("--urdf", type=Path, help="Relocated copy of the training URDF")
    result.add_argument("--episodes", type=int, default=100, help="Number of consecutive seeds to attempt")
    result.add_argument("--start-seed", type=int, default=1000000)
    result.add_argument("--max-actions", type=int, help="Override native per-episode action limit")
    result.add_argument("--instruction-type", choices=("seen", "unseen"), default="seen")
    result.add_argument("--expert-check", action="store_true", help="Record and exclude expert-rejected seeds")
    result.add_argument("--output-dir", type=Path, help="New evaluation directory, required to run")
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--prompt-embeds", default=DEFAULT_NAME,
                        help="Precomputed prompts, relative to the checkpoint directory; UMT5 never reaches the GPU")
    result.add_argument("--text-encoder-device", help="Encode online on this device (e.g. cpu) instead of --prompt-embeds")
    result.add_argument("--write-prompts", type=Path,
                        help="Write the task's model prompts for build_prompt_embeds.py --prompts-file, then exit")
    result.add_argument("--headless", action="store_true")
    result.add_argument("--livestream", type=int, choices=(0, 1, 2), default=2)
    result.add_argument("--denoise-steps", type=int, default=10)
    result.add_argument("--inference-horizon", type=int, default=16)
    result.add_argument("--check", action="store_true")
    return result


def task_instructions(args):
    path = args.univtac_root.expanduser().resolve() / "instructions" / f"{args.task}.json"
    return json.loads(path.read_text())[args.instruction_type]


def model_prompts(instructions):
    """The exact strings the model receives; prompt_embeds rows must match them."""
    from touchwam.data.transforms.multiview import format_prompt_for_inference

    return list(dict.fromkeys(format_prompt_for_inference(text) for text in instructions))


def inspect_inputs(args):
    """Resolve the exact weights and check train/deploy representation on CPU."""
    from omegaconf import OmegaConf
    from benchmarks.univtac.policy import UniVTACObservationAdapter
    from touchwam.data.utils.franka_kinematics import FrankaKinematics
    from touchwam.serving.prompt_embeds import load_prompt_embeds, resolve_prompt_embed_path

    if args.episodes < 1 or args.denoise_steps < 1 or args.inference_horizon < 1 or args.start_seed < 0:
        raise ValueError("Episode/denoising/horizon counts must be positive and seed nonnegative")
    if args.max_actions is not None and args.max_actions < 1:
        raise ValueError("Maximum actions must be positive")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.task):
        raise ValueError("Task must be a UniVTAC module name, without paths or dots")
    checkpoint = args.checkpoint.expanduser().resolve()
    cfg = OmegaConf.load(checkpoint / "config.yaml")
    if OmegaConf.select(cfg, "dataloader.type", default="") != "univtac":
        raise ValueError("Simulation evaluation requires a fine-tuned UniVTAC checkpoint, not the pretraining checkpoint")
    if args.inference_horizon > int(cfg.dataloader.num_frames) - 1:
        raise ValueError("Inference horizon exceeds the checkpoint action chunk")
    if args.checkpoint_name:
        if not re.fullmatch(r"(?:model|checkpoint_step_[0-9]+)\.safetensors", args.checkpoint_name):
            raise ValueError("checkpoint-name must be model.safetensors or a checkpoint_step_N.safetensors basename")
        weights = checkpoint / args.checkpoint_name
    else:
        candidates = [(int(match.group(1)), path) for path in checkpoint.glob("checkpoint_step_*.safetensors")
                      if (match := re.fullmatch(r"checkpoint_step_([0-9]+)\.safetensors", path.name))]
        if candidates:
            weights = max(candidates, key=lambda item: item[0])[1]
        elif (checkpoint / "model.safetensors").is_file():
            weights = checkpoint / "model.safetensors"
        else:
            raise FileNotFoundError(f"No checkpoint weights in {checkpoint}")
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError(f"Checkpoint weights are missing or empty: {weights}")
    from safetensors import safe_open
    with safe_open(weights, framework="np") as reader:
        if not reader.keys():
            raise ValueError("Checkpoint contains no tensors")
    from touchwam.data.utils.stats_io import load_stats_dict, resolve_normalization_stats_path

    stats_path = resolve_normalization_stats_path(checkpoint)
    if stats_path is None:
        raise FileNotFoundError(
            f"Checkpoint has no self-contained normalization statistics (normalization_stats.json/.npy): {checkpoint}"
        )
    stats = load_stats_dict(stats_path)
    action_mode = OmegaConf.select(cfg, "dataloader.action_mode", default="eef")
    if action_mode not in stats or action_mode + "_state" not in stats:
        raise ValueError("UniVTAC checkpoint requires both EEF action and proprio statistics")
    if action_mode == "eef_base_delta":
        from touchwam.data.univtac_actions import Phase2ActionTransform

        Phase2ActionTransform(stats)
    urdf = (args.urdf or Path(cfg.dataloader.urdf_path)).expanduser().resolve()
    kinematics = FrankaKinematics(urdf, ee_link=getattr(cfg.dataloader, "ee_link", "panda_hand"),
                                 gripper_open=float(getattr(cfg.dataloader, "gripper_open", 0.039)),
                                 gripper_closed=float(getattr(cfg.dataloader, "gripper_closed", 0)))
    # Relocation changes the path, never the coordinate frame or URDF bytes.
    metadata = stats.get("univtac_metadata", {})
    recorded_kinematics = metadata.get("kinematics", {})
    if not recorded_kinematics.get("urdf_sha256"):
        raise ValueError("Normalization artifact is missing its UniVTAC kinematic provenance")
    if recorded_kinematics["urdf_sha256"] != kinematics.urdf_sha256:
        raise ValueError("Evaluation URDF differs from the training normalization artifact")
    for name in ("ee_link", "gripper_open", "gripper_closed"):
        if recorded_kinematics.get(name) != getattr(kinematics, name):
            raise ValueError(f"Evaluation {name} differs from training normalization")
    source_fps = metadata.get("source_fps")
    if source_fps is None:
        raise ValueError("Normalization artifact is missing the source dataset FPS")
    UniVTACObservationAdapter(cfg, kinematics, source_fps=source_fps)
    root = args.univtac_root.expanduser().resolve()
    config = Path(args.task_config).expanduser()
    if config.suffix not in (".yml", ".yaml"):
        config = root / "task_config" / f"{args.task_config}.yml"
    config = config.resolve()
    required = (root / "envs" / f"{args.task}.py", root / "instructions" / f"{args.task}.json", config)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    instructions = json.loads(required[1].read_text())
    if not instructions.get(args.instruction_type):
        raise ValueError(f"No {args.instruction_type} instructions for {args.task}")
    import yaml
    settings = yaml.safe_load(config.read_text())
    observation_settings = settings.get("observations", {})
    if "rgb" not in observation_settings.get("camera", []) or "joint" not in observation_settings.get("embodiment", []):
        raise ValueError("Task config must provide camera RGB and embodiment joint observations")
    if "rgb_marker" not in observation_settings.get("tactile", []):
        raise ValueError("Task config must provide tactile rgb_marker observations")
    if settings.get("sensor_type", "gsmini") != "gsmini":
        raise ValueError("This checkpoint's UniVTAC optical source requires gsmini sensors")
    prompt_embed_file = None
    if not args.text_encoder_device:
        prompt_embed_file = str(resolve_prompt_embed_path(args.prompt_embeds, checkpoint))
        rows = load_prompt_embeds(prompt_embed_file).rows
        missing = [prompt for prompt in model_prompts(instructions[args.instruction_type]) if prompt not in rows]
        if missing:
            raise ValueError(f"{prompt_embed_file} lacks {len(missing)} task prompts, e.g. {missing[0]!r}")
    return dict(checkpoint=str(checkpoint), checkpoint_name=weights.name, checkpoint_bytes=weights.stat().st_size,
                training_config_sha256=hashlib.sha256((checkpoint / "config.yaml").read_bytes()).hexdigest(),
                initialization_checkpoint=OmegaConf.select(cfg, "training.finetune_ckpt_path", default=None),
                training_dataset=OmegaConf.select(cfg, "dataloader.dataset_dir", default=None),
                training_data_sha256=metadata.get("source_sha256"),
                normalization_stats=str(stats_path), urdf=str(urdf), urdf_sha256=kinematics.urdf_sha256,
                normalization_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
                univtac_root=str(root), task=args.task, task_config=str(config),
                requested_episodes=args.episodes, start_seed=args.start_seed,
                seeds=list(range(args.start_seed, args.start_seed + args.episodes)),
                instruction_type=args.instruction_type, instructions=instructions[args.instruction_type],
                task_config_contents=settings, max_actions=args.max_actions,
                expert_check=args.expert_check, device=args.device, denoise_steps=args.denoise_steps,
                text_encoder_device=args.text_encoder_device, prompt_embed_file=prompt_embed_file,
                inference_horizon=args.inference_horizon, modality="video_action_tactile",
                evaluation_protocol="touchwam_univtac_aligned_v1", policy_seed=42, action_mode=action_mode,
                ik=dict(position_tolerance_m=0.002, orientation_tolerance_rad=0.02,
                        max_joint_step_rad=0.35, max_evaluations=100, warm_start="previous_accepted_solution"),
                headless_requested=args.headless, livestream=args.livestream,
                evaluator_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in EVALUATOR_FILES},
                control="bounded_ik_to_qpos", action_time_basis="dataset_index",
                dataset_fps=float(source_fps),
                simulator_runtime_checked=False)


def summarize(episodes, requested_episodes=None):
    """Match the old run's fixed requested denominator, also report progress."""
    evaluated = [episode for episode in episodes if episode["status"] != "expert_rejected"]
    succeeded = sum(episode["status"] == "success" for episode in evaluated)
    requested = len(episodes) if requested_episodes is None else int(requested_episodes)
    if requested < len(episodes):
        raise ValueError("Requested episode count is smaller than recorded attempts")
    rejected = len(episodes) - len(evaluated)
    denominator = requested - rejected
    return dict(requested_episodes=requested, attempted_episodes=len(episodes),
                evaluated_episodes=len(evaluated), pending_episodes=requested - len(episodes),
                successful_episodes=succeeded, failed_episodes=sum(e["status"] == "failed" for e in evaluated),
                setup_error_episodes=sum(e["status"] == "setup_error" for e in evaluated),
                error_episodes=sum(e["status"] in ("setup_error", "error", "interrupted") for e in evaluated),
                expert_rejected_episodes=rejected, success_rate_denominator=denominator,
                success_rate=succeeded / denominator if denominator else None,
                completed_success_rate=succeeded / len(evaluated) if evaluated else None)


def _seed_episode(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clean_episode(task, status):
    """Use the historical video/error checks, including failed setup cleanup."""
    frequency = getattr(task.cfg, "video_frequency", 0)
    process = getattr(getattr(task, "video_handler", None), "ffmpeg", None)
    if frequency > 0 and process is None:
        task.cfg.video_frequency = 0
    try:
        task.clean_cache(result=status)
    finally:
        if frequency > 0:
            task.cfg.video_frequency = frequency
    if process is not None and process.returncode != 0:
        raise RuntimeError(f"Episode video encoder exited with status {process.returncode}")
    path = getattr(task, "save_video_path", None)
    if process is not None and path is not None:
        path = Path(path)
        path = path.with_name(f"{path.stem}_{status}.mp4")
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Episode video is missing or empty: {path}")
        return str(path)
    return None


def run_episodes(task, policy, *, episodes, start_seed, instructions, expert_check=False, on_episode=None,
                 is_running=lambda: True):
    """Finite rollout loop shared with CPU fakes; writes only measured outcomes."""
    records = []
    for seed in range(start_seed, start_seed + episodes):
        begin = time.monotonic()
        record = {"seed": seed, "setup_attempts": 1}
        phase = "setup"
        interrupted = False
        out_of_memory = False
        try:
            if not is_running():
                raise RuntimeError("SimulationApp stopped before episode setup")
            _seed_episode(seed)
            if expert_check:
                task.mode = "eval_test"
                task.reset(seed=seed)
                task.play_once()
                expert_ok = bool(task.check_success() and task.plan_success)
                if expert_ok:
                    _clean_episode(task, "expert_success")
                if not expert_ok:
                    record["status"] = "expert_rejected"
            if "status" not in record:
                task.mode = "eval"
                task.reset(seed=seed, instructions=instructions)
                if not task.plan_success:
                    raise RuntimeError("UniVTAC pre_move motion planning failed")
                task.mean_steps = task.cfg.step_lim
                phase = "policy"
                policy.reset()
                record.update(instruction=str(task.instruction), stop_reason="max_actions")
                success = False
                while task.take_action_cnt < task.cfg.step_lim:
                    if not is_running():
                        raise RuntimeError("SimulationApp stopped during episode")
                    before = task.take_action_cnt
                    policy.eval(task, task._get_observations())
                    if task.eval_success:
                        success = True
                        record["stop_reason"] = "success"
                        break
                    if task.check_early_stop():
                        record["stop_reason"] = "early_stop"
                        break
                    if not task.plan_success:
                        raise RuntimeError("UniVTAC reported a failed motion during policy execution")
                    if task.take_action_cnt <= before:
                        raise RuntimeError("Policy did not advance UniVTAC's action counter")
                record["status"] = "success" if success else "failed"
        except KeyboardInterrupt:
            record.update(status="interrupted", stop_reason="interrupted", error_phase=phase)
            interrupted = True
        except Exception as error:
            out_of_memory = _is_out_of_memory(error)
            record.update(status="setup_error" if phase == "setup" else "error",
                          stop_reason="exception", error_phase=phase,
                          error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
            if out_of_memory:
                record["stop_reason"] = "out_of_memory"
        finally:
            record.update(actions=int(getattr(task, "take_action_cnt", 0)),
                          simulator_steps=int(getattr(task, "step_count", 0)),
                          elapsed_seconds=time.monotonic() - begin)
            try:
                video = _clean_episode(task, record["status"])
                if video is not None:
                    record["video"] = video
            except Exception as cleanup_error:
                out_of_memory = out_of_memory or _is_out_of_memory(cleanup_error)
                record.update(status_before_cleanup=record["status"], status="error",
                              cleanup_error=f"{type(cleanup_error).__name__}: {cleanup_error}")
            record["task_metadata"] = dict(getattr(task, "metadata", {}))
            try:
                release = getattr(policy, "release_episode_memory", None)
                if release is not None:
                    release()
            except Exception as cleanup_error:
                out_of_memory = out_of_memory or _is_out_of_memory(cleanup_error)
                record.update(status_before_memory_cleanup=record["status"], status="error",
                              memory_cleanup_error=f"{type(cleanup_error).__name__}: {cleanup_error}")
        records.append(record)
        if on_episode:
            on_episode(records)
        if interrupted:
            raise KeyboardInterrupt
        if out_of_memory:
            raise EvaluationOutOfMemory(f"Seed {seed}: memory exhausted; saved results and stopped before the next seed")
    return records


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _save(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False, default=_json_value) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.write_prompts:
        args.write_prompts.write_text("\n".join(model_prompts(task_instructions(args))) + "\n", encoding="utf-8")
        return 0
    manifest = inspect_inputs(args)
    if args.check:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0
    if args.output_dir is None:
        raise SystemExit("--output-dir is required to run an evaluation")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "results.json"
    if result_path.exists():
        raise FileExistsError(f"Use a new evaluation output directory; results already exist: {result_path}")
    manifest.update(status="initializing", output_dir=str(output))
    _save(result_path, dict(manifest, episodes=[], summary=summarize([], args.episodes)))
    app = task = policy = None
    original_cwd = Path.cwd()
    try:
        root = Path(manifest["univtac_root"])
        sys.path.insert(0, str(root))
        # UniVTAC's task assets use its repository as their working directory;
        # the explicit absolute save_dir keeps evaluation output in this run.
        os.chdir(root)
        os.environ["HEADLESS"] = "1" if args.headless else "0"
        os.environ["LIVESTREAM"] = str(args.livestream)
        from isaaclab.app import AppLauncher
        launcher = AppLauncher({"headless": args.headless, "livestream": args.livestream,
                                "enable_cameras": True, "device": args.device, "fast_shutdown": True})
        app = launcher.app
        import yaml
        from benchmarks.univtac.policy import Policy

        _seed_episode(args.start_seed)
        module = importlib.import_module(f"envs.{args.task}")
        task_settings = yaml.safe_load(Path(manifest["task_config"]).read_text())
        cfg = module.TaskCfg()
        cfg.seed = args.start_seed
        cfg.save_dir = output / "simulator"
        if args.max_actions is not None:
            cfg.step_lim = args.max_actions
        for name in ("decimation", "save_frequency", "video_frequency", "render_frequency", "random_texture"):
            if name in task_settings:
                setattr(cfg, name, task_settings[name])
        cfg.obs_data_type = task_settings.get("observations", {})
        if "rgb" not in cfg.obs_data_type.get("camera", []) or "joint" not in cfg.obs_data_type.get("embodiment", []):
            raise ValueError("Task config must provide camera RGB and embodiment joint observations")
        if "rgb_marker" not in cfg.obs_data_type.get("tactile", []):
            raise ValueError("Task config must provide tactile rgb_marker observations")
        # Same simulator observations as the historical TouchWAM runner. The
        # policy now consumes the two rgb_marker streams in addition to RGB.
        cfg.obs_data_type = {"camera": ["rgb"], "embodiment": ["joint", "ee"],
                             "tactile": ["rgb_marker"], "actor": True}
        cfg.tactile_sensor_type = task_settings.get("sensor_type", cfg.tactile_sensor_type)
        if cfg.tactile_sensor_type != "gsmini":
            raise ValueError("This checkpoint's UniVTAC optical source requires gsmini sensors")
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        manifest.update(simulator_runtime_checked=True, simulation_dt_seconds=float(cfg.sim.dt),
                        simulation_decimation=int(cfg.decimation),
                        physical_seconds_per_action=float(cfg.sim.dt) * int(cfg.decimation),
                        max_actions=int(cfg.step_lim), simulator_observations=cfg.obs_data_type)
        policy = Policy(manifest)
        manifest["model_placement"] = policy.placement
        task = module.Task(cfg, mode="eval")
        instructions = json.loads((root / "instructions" / f"{args.task}.json").read_text())[args.instruction_type]
        manifest["status"] = "running"
        _save(result_path, dict(manifest, episodes=[], summary=summarize([], args.episodes)))

        def save_progress(records):
            _save(result_path, dict(manifest, episodes=records, summary=summarize(records, args.episodes)))
            last = records[-1]
            print(f"Seed {last['seed']}: {last['status']} | {summarize(records, args.episodes)}", flush=True)

        records = run_episodes(task, policy, episodes=args.episodes, start_seed=args.start_seed,
                               instructions=instructions, expert_check=args.expert_check, on_episode=save_progress,
                               is_running=app.is_running)
        summary = summarize(records, args.episodes)
        manifest["status"] = "completed_with_errors" if summary["error_episodes"] else "completed"
        _save(result_path, dict(manifest, episodes=records, summary=summary))
        print(f"Results: {result_path}")
        return 1 if summary["error_episodes"] else 0
    except BaseException as error:
        previous = json.loads(result_path.read_text())
        previous.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        fatal_error=f"{type(error).__name__}: {error}")
        _save(result_path, previous)
        raise
    finally:
        try:
            if task is not None:
                task.close()
        finally:
            try:
                if policy is not None:
                    policy.close()
            finally:
                if app is not None:
                    app.close(wait_for_replicator=False)
                os.chdir(original_cwd)


if __name__ == "__main__":
    raise SystemExit(main())
