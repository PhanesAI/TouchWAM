"""Fresh-process batching must preserve coverage and incomplete/error outcomes."""

import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.univtac import run_batches as eval_batches


def child_result(command, records, *, status="completed", fatal_error=None):
    output = Path(command[command.index("--output-dir") + 1])
    output.mkdir(parents=True)
    (output / "results.json").write_text(json.dumps(dict(
        status=status, episodes=records, fatal_error=fatal_error)))


def test_exact_coverage_and_short_final_batch(tmp_path, monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        start = int(command[command.index("--start-seed") + 1])
        count = int(command[command.index("--episodes") + 1])
        child_result(command, [dict(seed=seed, status="success") for seed in range(start, start + count)])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_batches.subprocess, "run", run)
    output = tmp_path / "new"
    assert eval_batches.main(["--output-dir", str(output), "--episodes", "23", "--device", "cuda:1"]) == 0
    result = json.loads((output / "results.json").read_text())
    assert [batch["episodes"] for batch in result["batches"]] == [10, 10, 3]
    assert [row["seed"] for row in result["episodes"]] == list(range(1000000, 1000023))
    assert len(calls) == 3 and all("cuda:1" in call for call in calls)
    assert result["status"] == "completed" and result["pending_seeds"] == []
    assert result["summary"]["success_rate"] == 1


def test_error_stops_without_retry_and_retains_partial_results(tmp_path, monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        child_result(command, [dict(seed=1000000, status="success"), dict(seed=1000001, status="error")],
                     status="failed", fatal_error="CUDA out of memory")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(eval_batches.subprocess, "run", run)
    output = tmp_path / "new"
    assert eval_batches.main(["--output-dir", str(output)]) == 1
    result = json.loads((output / "results.json").read_text())
    assert len(calls) == 1 and result["status"] == "failed"
    assert "CUDA out of memory" in result["fatal_error"]
    assert result["summary"]["success_rate"] == .01
    assert result["summary"]["completed_success_rate"] == .5
    assert result["summary"]["error_episodes"] == 1
    assert result["pending_seeds"] == list(range(1000002, 1000100))


@pytest.mark.parametrize("seeds", [[1000000, 1000000], [999999], [1000000]])
def test_invalid_or_missing_coverage_never_completes(tmp_path, monkeypatch, seeds):
    def run(command, **kwargs):
        child_result(command, [dict(seed=seed, status="success") for seed in seeds])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_batches.subprocess, "run", run)
    output = tmp_path / "new"
    assert eval_batches.main(["--output-dir", str(output), "--episodes", "2"]) == 1
    result = json.loads((output / "results.json").read_text())
    assert result["status"] == "failed"
    assert result["summary"]["success_rate"] < 1


def test_check_runs_one_cpu_preflight_and_writes_nothing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(eval_batches.subprocess, "run", lambda command, **kwargs:
                        calls.append(command) or SimpleNamespace(returncode=0))
    output = tmp_path / "new"
    assert eval_batches.main(["--check", "--output-dir", str(output)]) == 0
    assert len(calls) == 1 and calls[0][-1] == "--check"
    assert not output.exists()


def test_existing_output_is_never_overwritten(tmp_path, monkeypatch):
    marker = tmp_path / "results.json"
    marker.write_text("original")
    monkeypatch.setattr(eval_batches.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not launch"))
    with pytest.raises(FileExistsError):
        eval_batches.main(["--output-dir", str(tmp_path)])
    assert marker.read_text() == "original"


def test_keyboard_interrupt_retains_child_progress(tmp_path, monkeypatch):
    def run(command, **kwargs):
        child_result(command, [dict(seed=1000000, status="success")], status="interrupted")
        raise KeyboardInterrupt

    monkeypatch.setattr(eval_batches.subprocess, "run", run)
    output = tmp_path / "new"
    assert eval_batches.main(["--output-dir", str(output)]) == 130
    result = json.loads((output / "results.json").read_text())
    assert result["status"] == "interrupted" and result["summary"]["attempted_episodes"] == 1


def test_abbreviated_controls_cannot_escape_batching():
    with pytest.raises(SystemExit):
        eval_batches.main(["--epis", "999", "--check"])


def test_resume_preserves_success_and_failure_retries_only_errors_and_unseen(tmp_path, monkeypatch):
    source = tmp_path / "old.json"
    source.write_text(json.dumps(dict(status="running", checkpoint_name="historical.safetensors", episodes=[
        *[dict(seed=seed, status="success" if seed < 1000039 else "failed")
          for seed in range(1000000, 1000045)],
        *[dict(seed=seed, status="error", error="original CUDA OOM") for seed in range(1000045, 1000057)]])))
    original = source.read_bytes()
    calls = []

    def run(command, **kwargs):
        start = int(command[command.index("--start-seed") + 1])
        count = int(command[command.index("--episodes") + 1])
        calls.append((start, count))
        child_result(command, [dict(seed=seed, status="success") for seed in range(start, start + count)])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_batches.subprocess, "run", run)
    output = tmp_path / "new"
    assert eval_batches.main(["--output-dir", str(output), "--resume-results", str(source)]) == 0
    result = json.loads((output / "results.json").read_text())
    assert calls == [(1000045, 10), (1000055, 10), (1000065, 10), (1000075, 10), (1000085, 10), (1000095, 5)]
    assert source.read_bytes() == original
    assert result["resume_source"]["sha256"] == hashlib.sha256(original).hexdigest()
    assert result["resume_source"]["metadata"]["checkpoint_name"] == "historical.safetensors"
    assert result["resume_source"]["evaluation_protocol"] is None
    assert result["resume_source"]["evaluator_sha256"] is None
    assert len(result["resume_source"]["original_error_attempts"]) == 12
    assert result["summary"]["original_error_attempts"] == 12
    assert result["summary"]["successful_episodes"] == 94
    assert result["summary"]["failed_episodes"] == 6
    assert result["protocol_consistency"] == "mixed_or_unverified"
    assert result["episodes"][0]["result_origin"] == "retained_source"
    assert result["episodes"][45]["result_origin"] == "retried_source_error"
    assert result["episodes"][57]["result_origin"] == "new_rollout"
    assert result["batches"][0]["metadata"]["status"] == "completed"


def test_resume_chunks_do_not_repeat_retained_gaps(tmp_path, monkeypatch):
    source = tmp_path / "old.json"
    source.write_text(json.dumps(dict(episodes=[dict(seed=1000001, status="failed"),
                                              dict(seed=1000003, status="success")])))
    calls = []

    def run(command, **kwargs):
        start = int(command[command.index("--start-seed") + 1])
        count = int(command[command.index("--episodes") + 1])
        calls.append((start, count))
        child_result(command, [dict(seed=seed, status="success") for seed in range(start, start + count)])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_batches.subprocess, "run", run)
    assert eval_batches.main(["--output-dir", str(tmp_path / "new"), "--resume-results", str(source),
                              "--episodes", "6"]) == 0
    assert calls == [(1000000, 1), (1000002, 1), (1000004, 2)]


def test_resume_check_writes_nothing_and_checks_first_remaining_seed(tmp_path, monkeypatch):
    source = tmp_path / "old.json"
    source.write_text(json.dumps(dict(episodes=[dict(seed=1000000, status="success")])))
    calls = []
    monkeypatch.setattr(eval_batches.subprocess, "run", lambda command, **kwargs:
                        calls.append(command) or SimpleNamespace(returncode=0))
    output = tmp_path / "new"
    assert eval_batches.main(["--check", "--output-dir", str(output), "--resume-results", str(source)]) == 0
    assert calls[0][calls[0].index("--start-seed") + 1] == "1000001"
    assert not output.exists()


def test_resume_rejects_duplicate_source_seed(tmp_path, monkeypatch):
    source = tmp_path / "old.json"
    source.write_text(json.dumps(dict(episodes=[dict(seed=1000000, status="success"),
                                              dict(seed=1000000, status="error")])))
    monkeypatch.setattr(eval_batches.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="Invalid source"):
        eval_batches.main(["--check", "--output-dir", str(tmp_path / "out"), "--resume-results", str(source)])
