"""A trained run becomes one verified evaluation directory; a bad run never does."""
import json
import os

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from benchmarks.bench2dex.checkpoint import inspect_export
from benchmarks.bench2dex.export import UNIFY_MAP, export, task_prompts
from benchmarks.bench2dex.runtime import TASKS


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    save_file({"action_backbone.weight": np.zeros(4, np.float32)}, str(root / "checkpoint_step_8000.safetensors"))
    config = dict(model=dict(architecture=dict(framework="dual_system", variant="joint_self_attn",
                                               action_dim=80, state_dim=80)))
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    (root / "normalization_stats.npy").write_bytes(b"stats")
    (root / "training_metrics.jsonl").write_text(
        json.dumps(dict(step=8000, opt_step=8000, loss_total=0.1, loss_video=0.1)) + "\n")
    (root / "tokenizer").mkdir()
    (root / "tokenizer/tokenizer_config.json").write_text("{}")
    return root


@pytest.fixture
def manifest(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "prepared").mkdir(parents=True)
    (dataset / "manifest.json").write_text(json.dumps(dict(
        source_manifest_sha256="a" * 64, action_label_processing="clip_commanded_to_urdf_limits_then_fk")))
    episodes = [dict(task_name=task, prompt=f"do {task}") for task in TASKS for _ in range(2)]
    (dataset / "prepared/manifest.json").write_text(json.dumps(dict(episodes=episodes)))
    for name in ("robot.urdf", "active_dof_maps.yml"):
        (dataset / "prepared" / name).write_bytes(b"fixture")
    return dataset / "manifest.json"


def test_export_hard_links_weights_and_passes_inspection(run, manifest, tmp_path):
    output = export(run, 8000, manifest, tmp_path / "export", job_id="job-1")
    assert os.path.samefile(run / "checkpoint_step_8000.safetensors", output / "checkpoint_step_8000.safetensors")
    meta = json.loads((output / "benchmark_metadata.json").read_text())
    assert meta["model_version"] == "touchwam_joint_self_attn" and meta["optimizer_updates"] == 8000
    assert meta["task_prompts"] == {task: f"do {task}" for task in TASKS} and meta["cluster_job_id"] == "job-1"
    assert meta["unify_action_map"] == UNIFY_MAP and "tactile_spec" not in meta
    assert inspect_export(output, expected_model="touchwam-va", verify_sha256=True)["sha256_verified"]
    files = json.loads((output / "export_files.json").read_text())
    assert files["checkpoint_step_8000.safetensors"]["sha256"] == meta["checkpoint_sha256"]
    with pytest.raises(FileExistsError):
        export(run, 8000, manifest, output)


@pytest.mark.parametrize("problem", ["unsaved_step", "microstep", "truncated", "unknown_model", "tactile_weights"])
def test_export_refuses_a_checkpoint_it_cannot_identify(run, manifest, tmp_path, problem):
    weight = run / "checkpoint_step_8000.safetensors"
    step = 8000
    if problem == "unsaved_step":
        step = 9000
    elif problem == "microstep":
        (run / "training_metrics.jsonl").write_text(json.dumps(dict(step=8000, opt_step=4000)) + "\n")
    elif problem == "truncated":
        weight.write_bytes(weight.read_bytes()[:-2])
    elif problem == "unknown_model":
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        cfg["model"]["architecture"]["variant"] = "compact_action"
        (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    elif problem == "tactile_weights":
        save_file({"tactile_decoder.weight": np.zeros(4, np.float32)}, str(weight))
    with pytest.raises((ValueError, FileNotFoundError)):
        export(run, step, manifest, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_a_task_with_two_prompts_is_rejected(manifest):
    prepared = manifest.parent / "prepared"
    data = json.loads((prepared / "manifest.json").read_text())
    data["episodes"][0]["prompt"] = "something else"
    (prepared / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="one training prompt"):
        task_prompts(prepared)
