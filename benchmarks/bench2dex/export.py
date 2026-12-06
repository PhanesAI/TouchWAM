#!/usr/bin/env python3
"""Publish one saved training checkpoint as a self-contained evaluation directory.

Never changes training. The export hard-links the weights, so it must stay on
the training run's filesystem; only small deployment assets are copied.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import struct
import time

import yaml

from benchmarks.bench2dex.checkpoint import inspect_export
from benchmarks.bench2dex.runtime import ALL_TASKS, TOUCHWAM_VERSION, write_json

UNIFY_MAP = ["0-8", "10-12", "14-26", "28-31", "34-42", "44-46", "48-60", "62-65"]
LEGACY_ROBOT = "multi_iiwa7_with_sharpa"
MODELS = {
    "touchwam_regions": dict(schema="touchwam-bench2dex-export-v1", model_version=TOUCHWAM_VERSION),
    "joint_self_attn": dict(schema="touchwam-bench2dex-export-v1", model_version="touchwam_joint_self_attn"),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_header(path):
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Incomplete safetensors prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size < 100_000_000:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(stream.read(size))
    end = 0
    for start, stop in sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__"):
        if start != end or stop < start:
            raise ValueError("Invalid safetensors offsets")
        end = stop
    if not end or path.stat().st_size != 8 + size + end:
        raise ValueError(f"Checkpoint is not fully written: {path}")
    return header


def task_prompts(prepared, task_name=None):
    """The exact training prompt of each trained task; a task with two prompts is an error."""
    manifest = json.loads((prepared / "manifest.json").read_text())
    prompts = {}
    for episode in manifest["episodes"]:
        prompts.setdefault(episode["task_name"], set()).add(episode["prompt"])
    if task_name is not None:
        prompts = {task_name: prompts.get(task_name, set())}
    if not prompts or not set(prompts) <= set(ALL_TASKS) or any(len(values) != 1 for values in prompts.values()):
        raise ValueError(f"Expected one training prompt per Bench2Dex task, got {prompts}")
    return {task: prompts[task].pop() for task in ALL_TASKS if task in prompts}


def data_layout(dataset_manifest, data, cfg):
    """Robot, slot map and fingertip layout of the training data; the run config must agree."""
    layout = dict(robot_key=data.get("robot_key", LEGACY_ROBOT), unify_action_map=data.get("unify_action_map", UNIFY_MAP))
    if data.get("embodiment"):
        layout["embodiment"] = data["embodiment"]
        if data["embodiment"]["unify_action_map"] != layout["unify_action_map"]:
            raise ValueError("Dataset embodiment and slot map disagree")
    dl = cfg.get("dataloader", {})
    if dl.get("type") == "bench2dex_touchwam_phase2" and (dl.get("hand_slots") or "release") != "release":
        # Named hand slots: the model's slot map and the sign of every raw hand joint (the client
        # multiplies the proprio it sends and the actions it receives by it).
        from touchwam.data.bench2dex_phase2 import Layout
        hands = Layout(data, dl["hand_slots"])
        layout["unify_action_map"] = list(hands.unify_map)
        layout["raw_joint_sign"] = hands.sign.astype(int).tolist()
        layout["hand_slots"] = hands.hand_slots
        if data.get("embodiment"):
            layout["embodiment"] = dict(data["embodiment"], unify_action_map=list(hands.unify_map),
                                        hand_slot_semantics=hands.semantics)
    for key in ("unify_action_map", "unify_state_map"):
        if dl.get(key) is not None and list(dl[key]) != layout["unify_action_map"]:
            raise ValueError(f"Run config {key} differs from the dataset: {dl[key]} vs {layout['unify_action_map']}")
    normalization_file = dataset_manifest.parent / data.get("normalization_file", "normalization.json")
    if "site_names" in data and normalization_file.is_file():
        normalization = json.loads(normalization_file.read_text())
        layout.update(tactile_sites=data["site_names"], tactile_regions=data["region_names"],
                      tactile_normalization=normalization["model_normalization"])
    return layout


def check_update(run, step):
    """The checkpoint must identify one optimizer update with finite metrics."""
    rows = [json.loads(line) for line in (run / "training_metrics.jsonl").read_text().splitlines() if line.strip()]
    matching = [row for row in rows if row.get("step") == step]
    if len(matching) != 1 or matching[0].get("opt_step") != step:
        raise ValueError(f"Step {step} does not identify an optimizer update in training_metrics.jsonl")
    if not all(math.isfinite(value) for key, value in matching[0].items()
               if key.startswith("loss") and isinstance(value, float)):
        raise ValueError(f"Step {step} has non-finite losses")


def metadata(run, step, header, digest, size, dataset_manifest, cfg, job_id):
    arch = cfg["model"]["architecture"]
    if arch.get("variant") not in MODELS:
        raise ValueError(f"Unsupported architecture variant: {arch.get('variant')}")
    identity = MODELS[arch["variant"]]
    saved = header.get("__metadata__", {})
    extra = {}
    if arch["variant"] == "touchwam_regions":
        if saved.get("model_version") != TOUCHWAM_VERSION or saved.get("tactile_schema") != "tactile_regions_v1":
            raise ValueError("Checkpoint does not carry the regional tactile contract")
        extra["tactile_spec"] = json.loads(saved["tactile_spec"])
    elif any("tactile" in key for key in header) or saved.get("tactile_spec"):
        raise ValueError("A tactile checkpoint cannot be evaluated as TouchWAM")
    data = json.loads(dataset_manifest.read_text())
    layout = data_layout(dataset_manifest, data, cfg)
    dl = cfg.get("dataloader", {})
    if dl.get("type") == "bench2dex_touchwam_phase2":
        extra["action_space"] = dl["action_space"]
    if arch.get("proprio_history"):
        ph = dict(arch["proprio_history"])
        dl_ph = dl.get("proprio_history")
        # config.yaml keeps the recipe's interpolation unresolved
        same = (isinstance(dl_ph, str) and dl_ph.replace(" ", "") == "${model.architecture.proprio_history}") or (
            isinstance(dl_ph, dict) and dict(dl_ph) == ph)
        if not same:
            raise ValueError("model.architecture.proprio_history and dataloader.proprio_history differ")
        extra["proprio_history"] = dict(lags=int(ph["lags"]), stride_rows=int(ph["stride_rows"]))
    unified = (extra.get("tactile_spec") or {}).get("observation_encoder", {}).get("kind") == "unified_tactile_v1"
    if unified:
        layout.pop("tactile_normalization", None)   # the unified encoder reads raw [0,1] maps
    if "tactile_spec" in extra and "tactile_normalization" in layout:
        trained = extra["tactile_spec"]["observation_encoder"]["normalizations"]["bench2dex_sim"]["SharpaWave"]
        if trained != layout["tactile_normalization"]:
            raise ValueError("Checkpoint tactile normalization differs from the dataset release")
    from touchwam.data.utils.stats_io import resolve_normalization_stats_path

    norm_stats = resolve_normalization_stats_path(run)
    if norm_stats is None:
        raise FileNotFoundError(f"Missing normalization_stats.json (or .npy) in {run}")
    task_name = cfg.get("dataloader", {}).get("task_name")
    # Run directory name only: the absolute path of the user's run must not travel with an export.
    return dict(identity, training_source=run.name, cluster_job_id=job_id, training_step=step,
                optimizer_updates=step, checkpoint_filename=f"checkpoint_step_{step}.safetensors",
                checkpoint_bytes=size, checkpoint_sha256=digest,
                source_manifest_sha256=data["source_manifest_sha256"],
                dataset_manifest_sha256=sha256(dataset_manifest),
                normalization_sha256=sha256(norm_stats),
                action_label_processing=data["action_label_processing"],
                task_prompts=task_prompts(dataset_manifest.parent / "prepared", task_name), **extra,
                **layout, unify_state_map=layout["unify_action_map"],
                ik_adapter="bounded_physical_urdf_v2", exported_at=time.time())


def export(run, step, dataset_manifest, output, job_id=None):
    run, dataset_manifest, output = Path(run).resolve(), Path(dataset_manifest).resolve(), Path(output).resolve()
    weight = run / f"checkpoint_step_{step}.safetensors"
    if output.exists():
        raise FileExistsError(f"Export already exists: {output}")
    check_update(run, step)
    header = checkpoint_header(weight)
    prepared = dataset_manifest.parent / "prepared"
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = output.with_name(output.name + ".partial")
        stage.mkdir(exist_ok=True)
        linked = stage / weight.name
        if not linked.exists():
            os.link(weight, linked)
        if not os.path.samefile(weight, linked):
            raise ValueError("Staged export points to a different checkpoint")
        before = weight.stat()
        digest = sha256(weight)
        after = weight.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("Checkpoint changed while hashing")
        for name in ("config.yaml", "normalization_stats.json", "normalization_stats.npy",
                     "training_data_contract.json", "initialization.json"):
            if (run / name).is_file():
                shutil.copy2(run / name, stage / name)
        shutil.copytree(run / "tokenizer", stage / "tokenizer", dirs_exist_ok=True)
        for name in ("robot.urdf", "active_dof_maps.yml"):
            shutil.copy2(prepared / name, stage / name)
        write_json(stage / "benchmark_metadata.json",
                   metadata(run, step, header, digest, after.st_size, dataset_manifest, cfg, job_id))
        files = {str(path.relative_to(stage)): dict(bytes=path.stat().st_size,
                                                    sha256=digest if path == linked else sha256(path))
                 for path in sorted(stage.rglob("*")) if path.is_file() and path.name != "export_files.json"}
        write_json(stage / "export_files.json", files)
        inspect_export(stage)
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Training output with config.yaml and the checkpoint")
    parser.add_argument("--step", type=int, required=True, help="Optimizer update of checkpoint_step_N.safetensors")
    parser.add_argument("--dataset-manifest", type=Path, required=True, help="<dataset>/manifest.json of the training data")
    parser.add_argument("--output", type=Path, required=True, help="New export directory on the run's filesystem")
    parser.add_argument("--job-id", help="Optional job ID recorded in benchmark_metadata.json")
    args = parser.parse_args()
    print(export(args.run_dir, args.step, args.dataset_manifest, args.output, args.job_id))


if __name__ == "__main__":
    main()
