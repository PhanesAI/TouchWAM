#!/usr/bin/env python3
"""Export the official 50 raw scene anchors per Bench2Dex task, with training exposure labels.

Works on multi-task Sharpa manifests and on per-task releases (build_pertask.py);
several releases can write their tasks into one shared anchor root.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import sys

import h5py
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.bench2dex.runtime import ALL_TASKS  # noqa: E402


def prepare(manifest_path, output, bench_root):
    manifest_path, output, bench_root = Path(manifest_path), Path(output), Path(bench_root)
    manifest = json.loads(manifest_path.read_text())
    tasks = list(manifest["task_names"])
    if not tasks or not set(tasks) <= set(ALL_TASKS):
        raise ValueError(f"Unknown Bench2Dex tasks in manifest: {tasks}")
    if any((output / task).exists() for task in tasks):
        raise FileExistsError(f"Anchors already exist under {output} for one of {tasks}")
    exposure = {ep["group"]: ep["split"] for ep in manifest["episodes"]}
    included = {ep["source"] for ep in manifest["episodes"] if ep["split"] == "train"}
    prepared = {}
    for task in tasks:
        scene = bench_root / "scenes" / f"{task}.yaml"
        config = yaml.safe_load(scene.read_text())
        expert_steps = config["metrics"]["expert_time_step"]
        entries, samples = [], []
        for i in range(50):
            filename = f"episode_{i:06d}{'' if i < 25 else '_1'}.hdf5"
            source = f"{task}/replay-generalization/{filename}"
            with h5py.File(Path(manifest["source_root"]) / source) as h5:
                raw = h5["meta/scene_generalization_sample"][()]
                sample = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            data = json.dumps(sample, sort_keys=True)
            group = f"{task}/{i:06d}"
            entries.append(
                dict(
                    episode_index=i + 1,
                    file=filename,
                    source_group=group,
                    training_split=exposure.get(group, "not_used_for_training"),
                    source_used_for_training=source in included,
                    sample_sha256=hashlib.sha256(data.encode()).hexdigest(),
                    background=sample.get("appearance", {}).get("background", {}).get("asset_id"),
                )
            )
            samples.append(data)
        if len({e["sample_sha256"] for e in entries}) != 50:
            raise ValueError(f"Expected 50 distinct scene samples for {task}")
        prepared[task] = dict(
            schema="bench2dex-eval-anchors-v2",
            task=task,
            episode_steps=math.ceil(expert_steps * 1.5 / 3),
            budget_source=f"expert_time_step={expert_steps} * 1.5 / policy_stride=3",
            scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
            selection="official raw main 0..24 + _1 25..49, regardless of training eligibility",
            source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            anchors=entries,
        )
        prepared[task]["_samples"] = samples
    # All inputs checked before publishing anything.
    output.mkdir(parents=True, exist_ok=True)
    for task, record in prepared.items():
        task_dir = output / task
        task_dir.mkdir()
        for ep, sample in zip(record["anchors"], record.pop("_samples")):
            with h5py.File(task_dir / ep["file"], "w") as h5:
                h5.create_dataset("meta/scene_generalization_sample", data=sample)
        (task_dir / "anchors.json").write_text(json.dumps(record, indent=2) + "\n")
    return prepared


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="prepared/manifest.json of the training data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bench-root", required=True, help="Bench2Dex simulator checkout")
    args = parser.parse_args()
    results = prepare(args.manifest, args.output_dir, args.bench_root)
    for name, value in results.items():
        print(name, "anchors", len(value["anchors"]), "policy steps", value["episode_steps"])
