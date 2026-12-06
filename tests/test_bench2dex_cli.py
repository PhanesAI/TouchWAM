"""CLI routing, supervision and export identity checks without starting GPU processes."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from benchmarks.bench2dex import __main__ as cli
from benchmarks.bench2dex.checkpoint import inspect_export
from benchmarks.bench2dex.runtime import TASKS

SIM = "/isaac/bin/python"


def plans(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.fixture
def touchwam_export(tmp_path):
    directory = tmp_path / "export"
    directory.mkdir()
    weight = directory / "checkpoint_step_10000.safetensors"
    save_file({"action_backbone.action_encoder.weight": np.zeros((4, 80), np.float32)}, str(weight))
    config = dict(model=dict(architecture=dict(framework="dual_system", variant="joint_self_attn",
                                               action_dim=80, state_dim=80)))
    (directory / "config.yaml").write_text(yaml.safe_dump(config))
    for name in ("normalization_stats.npy", "robot.urdf", "active_dof_maps.yml", "prompt_embeds.safetensors"):
        (directory / name).write_bytes(b"fixture")
    (directory / "tokenizer").mkdir()
    (directory / "tokenizer/tokenizer_config.json").write_text("{}")
    metadata = dict(checkpoint_filename=weight.name, checkpoint_bytes=weight.stat().st_size,
                    checkpoint_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
                    task_prompts=dict.fromkeys(TASKS, "test prompt"))
    (directory / "benchmark_metadata.json").write_text(json.dumps(metadata))
    return directory


def test_export_identity_and_full_checksum(touchwam_export, capsys):
    cli.main(["check", "--ckpt-dir", str(touchwam_export), "--expect-model", "touchwam-va", "--sha256"])
    result = json.loads(capsys.readouterr().out)
    assert result["sha256_verified"] and result["variant"] == "joint_self_attn"
    with pytest.raises(ValueError, match="Expected touchwam-regions"):
        inspect_export(touchwam_export, expected_model="touchwam-regions")


@pytest.mark.parametrize("corruption", ["hash", "identity", "asset", "newer", "prompts"])
def test_export_rejects_incompatible_or_incomplete_package(touchwam_export, corruption):
    metadata_path = touchwam_export / "benchmark_metadata.json"
    meta = json.loads(metadata_path.read_text())
    if corruption == "hash":
        meta["checkpoint_sha256"] = "0" * 64
    elif corruption == "identity":
        meta["checkpoint_bytes"] += 1
    elif corruption == "asset":
        (touchwam_export / "robot.urdf").unlink()
    elif corruption == "newer":
        make_checkpoint(touchwam_export / "checkpoint_step_30000.safetensors")
    elif corruption == "prompts":
        meta["task_prompts"]["99_not_a_bench2dex_task"] = "prompt"
    metadata_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        inspect_export(touchwam_export, expected_model="touchwam-va", verify_sha256=True)


def test_managed_short_check_routes_without_starting_models(tmp_path, capsys):
    cli.main(["--dry-run", "eval", "--managed", "--smoke-only", "--expect-model", "touchwam-regions",
              "--ckpt-dir", str(tmp_path / "future-export"), "--output-dir", str(tmp_path / "smoke")])
    plan, = plans(capsys)
    assert plan["command"][1].endswith("benchmarks/bench2dex/managed.py")
    assert "--smoke-only" in plan["command"] and "touchwam-regions" in plan["command"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["owned", "reuse", "keep", "failure", "suite_failure"])
def test_managed_smoke_lifecycle_preserves_external_server(touchwam_export, tmp_path, monkeypatch, mode):
    from benchmarks.bench2dex import managed as run
    from benchmarks.utils import transport

    meta = json.loads((touchwam_export / "benchmark_metadata.json").read_text())
    output = tmp_path / "evaluation"
    commands, signals = [], []

    class Client:
        def __init__(self, *a, **kw):
            pass

        def ping(self):
            return {"checkpoint": {"sha256": meta["checkpoint_sha256"]}}

        def reset(self):
            pass

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    class Child:
        pid = 99999999

        def __init__(self, command, **kwargs):
            self.command = command
            commands.append(command)

        def poll(self):
            return None

        def wait(self, timeout=None):
            if mode == "suite_failure" and any(c.endswith("bench2dex/suite.py") for c in self.command):
                return 7
            if "rollout" in self.command:
                if mode == "failure":
                    return 1
                target = Path(self.command[self.command.index("--output-dir") + 1])
                (target / "per_episode.jsonl").write_text('{"error": null}\n')
                (target / "touchwam_episode_0001.json").write_text('{"policy_steps": 32, "smoke_hold": false}')
            return 0

    monkeypatch.setattr(transport, "WSPolicyClient", Client)
    monkeypatch.setattr(run.subprocess, "Popen", Child)
    monkeypatch.setattr(run.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    anchors = tmp_path / "anchors"
    args = ["run", "--ckpt-dir", str(touchwam_export), "--anchor-root", str(anchors), "--output-dir", str(output),
            "--expect-model", "touchwam-va", "--smoke-only"]
    if mode == "reuse":
        args.append("--use-existing-server")
    elif mode == "keep":
        args.append("--keep-server")
    elif mode == "suite_failure":
        args.remove("--smoke-only")
    monkeypatch.setattr(sys, "argv", args)
    if mode == "failure":
        with pytest.raises(RuntimeError, match="smoke failed"):
            run.main()
    elif mode == "suite_failure":
        with pytest.raises(SystemExit) as exc:
            run.main()
        assert exc.value.code == 7
    else:
        run.main()
    result = json.loads((output / "supervisor.json").read_text())
    assert result["status"] == {"failure": "error", "suite_failure": "evaluation_error"}.get(mode, "smoke_complete")
    assert bool(signals) == (mode in ("owned", "failure", "suite_failure"))
    assert len([c for c in commands if "rollout" in c]) == (1 if mode == "failure" else 3)
    assert any("suite.py" in " ".join(c) for c in commands) == (mode == "suite_failure")

def make_checkpoint(path, complete=True):
    header = json.dumps({"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * (8 if complete else 4))


def test_serving_checks_selected_weight_and_rejects_partial_transfer(tmp_path):
    old = tmp_path / "checkpoint_step_10.safetensors"
    latest = tmp_path / "checkpoint_step_20.safetensors"
    make_checkpoint(old)
    make_checkpoint(latest, complete=False)
    assert cli.complete_checkpoint(tmp_path, old.name) == old
    with pytest.raises(ValueError, match="incomplete"):
        cli.complete_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="filename"):
        cli.complete_checkpoint(tmp_path, "../weights.safetensors")


def test_managed_needs_prompts_or_an_online_encoder(touchwam_export, tmp_path):
    from argparse import Namespace

    from benchmarks.bench2dex.managed import text_options

    assert text_options(Namespace(text_encoder_device=None), touchwam_export) == []
    (touchwam_export / "prompt_embeds.safetensors").unlink()
    with pytest.raises(ValueError, match="build_prompt_embeds"):
        text_options(Namespace(text_encoder_device=None), touchwam_export)
    assert text_options(Namespace(text_encoder_device="cpu"), touchwam_export) == [
        "optimization.text_encoder_device=cpu", "optimization.prompt_embed_file=null"]


def test_serve_uses_generic_entrypoint_and_keeps_explicit_options(tmp_path, capsys):
    cli.main(["--dry-run", "serve", "--ckpt-dir", str(tmp_path), "--ckpt-name", "checkpoint_step_10.safetensors", "--port", "9001"])
    plan, = plans(capsys)
    assert plan["command"][1].endswith("scripts/deploy.py")
    assert plan["command"][-2:] == ["--port", "9001"]


@pytest.fixture
def simulator(tmp_path, monkeypatch):
    root = tmp_path / "Bench2Dex"
    root.mkdir()
    (root / "run_policy.py").write_text('os.environ.get("TOUCHWAM_EVAL_ROOT")\n')
    monkeypatch.setenv("BENCH2DEX_ROOT", str(root))
    monkeypatch.setenv("BENCH2DEX_PYTHON", SIM)
    return root


def test_rollout_preserves_simulator_python_task_and_budget(tmp_path, simulator, capsys):
    cli.main(["--dry-run", "rollout", "--task", "32_baking_tray_prep_with_tools", "--ckpt-dir", str(tmp_path),
              "--episode-steps", "852", "--seed", "103200000"])
    plan, = plans(capsys)
    assert plan["command"][:2] == [SIM, "run_policy.py"]
    assert plan["command"][-4:] == ["--episode-steps", "852", "--seed", "103200000"]
    assert plan["command"][plan["command"].index("--task")+1] == "scenes/32_baking_tray_prep_with_tools.yaml"
    assert plan["cwd"] == str(simulator.resolve())


def test_rollout_runs_in_the_simulator_environment(tmp_path, simulator, monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "execute", lambda command, env, *args: observed.append(env))
    monkeypatch.setenv("PYTHONPATH", "/model/packages")
    cli.main(["rollout", "--task", "32_baking_tray_prep_with_tools", "--ckpt-dir", str(tmp_path)])
    env = observed[-1]
    assert "PYTHONPATH" not in env and env["PYTHONNOUSERSITE"] == "1"
    assert env["TOUCHWAM_EVAL_ROOT"] == str(cli.ROOT) and env["PATH"].startswith("/isaac/bin:")


@pytest.mark.parametrize("problem", ["unset", "unpatched"])
def test_rollout_refuses_a_simulator_it_cannot_drive(tmp_path, simulator, monkeypatch, problem):
    if problem == "unset":
        monkeypatch.delenv("BENCH2DEX_ROOT")
    else:
        (simulator / "run_policy.py").write_text("upstream\n")
    with pytest.raises(SystemExit):
        cli.main(["rollout", "--task", "32_baking_tray_prep_with_tools", "--ckpt-dir", str(tmp_path)])


def test_rollout_records_native_frames_without_overriding_user_options(tmp_path, simulator, monkeypatch):
    observed = []
    monkeypatch.setattr(cli, "execute", lambda command, env, *args: observed.append(env))
    for key in ("DEX2BENCH_RECORD_RES", "DEX2BENCH_RECORD_JPEG", "DEX2BENCH_RECORD_STRIDE",
                "DEX2BENCH_RECORD_FORMAT", "DEX2BENCH_RECORD_CAMS"):
        monkeypatch.delenv(key, raising=False)
    argv = ["rollout", "--task", "32_baking_tray_prep_with_tools", "--ckpt-dir", str(tmp_path)]
    cli.main(argv)
    assert {key: observed[-1][key] for key in (
        "DEX2BENCH_RECORD_RES", "DEX2BENCH_RECORD_JPEG", "DEX2BENCH_RECORD_STRIDE"
    )} == {"DEX2BENCH_RECORD_RES": "0", "DEX2BENCH_RECORD_JPEG": "90", "DEX2BENCH_RECORD_STRIDE": "1"}
    assert observed[-1]["DEX2BENCH_RECORD_FORMAT"] == "mp4"
    assert observed[-1]["DEX2BENCH_RECORD_CAMS"] == "cam_stereo_left,cam_wrist_left,cam_wrist_right"
    monkeypatch.setenv("DEX2BENCH_RECORD_RES", "240")
    monkeypatch.setenv("DEX2BENCH_RECORD_STRIDE", "3")
    cli.main(argv)
    assert observed[-1]["DEX2BENCH_RECORD_RES"] == "240"
    assert observed[-1]["DEX2BENCH_RECORD_STRIDE"] == "3"


def test_entrypoint_works_outside_repository_and_does_not_launch(tmp_path):
    output = subprocess.check_output([sys.executable, str(cli.ROOT / "benchmarks/bench2dex/__main__.py"),
                                      "--dry-run", "eval", "--managed", "--output-dir", str(tmp_path)], cwd=tmp_path, text=True)
    plan = json.loads(output)
    assert plan["command"][1] == str(cli.ROOT / "benchmarks/bench2dex/managed.py")
    assert not list(tmp_path.iterdir())
