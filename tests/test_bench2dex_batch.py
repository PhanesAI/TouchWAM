"""Episode bookkeeping, resume and task alternation without a simulator."""
import json
import sys
from pathlib import Path

import pytest

from benchmarks.bench2dex import batch, suite, videos
from benchmarks.bench2dex.runtime import TASKS

TASK = "26_canned_food_tray_line_arrangement"


def test_stable_success_and_split_summary():
    rows = [
        {"success": True, "stable_success": False, "eval_anchor": {"training_split": "train"}},
        {"stable_success": True, "eval_anchor": {"training_split": "val"}, "robot_constraint_violation": True},
        {"stable_success": True, "error": "disconnected", "eval_anchor": {"training_split": "train"}},
    ]
    result = batch.summarize(rows, 50, TASK)
    assert result["successes"] == 1
    assert result["stable_success_rate"] == pytest.approx(1 / 3)
    assert result["errors"] == 1 and result["complete"] is False
    assert result["by_training_split"]["val"]["stable_success_rate"] == 1
    assert result["robot_constraint_violation_episodes"] == 1
    assert result["wilson_95_interval"][0] < 1 / 3 < result["wilson_95_interval"][1]


@pytest.mark.parametrize("quota", [0, 1])
def test_batch_retries_infrastructure_only_and_resumes(tmp_path, monkeypatch, quota):
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    (anchors / "anchors.json").write_text(json.dumps({"task": TASK, "episode_steps": 871, "anchors": [
        {"episode_index": i, "file": f"{i}.hdf5", "training_split": "val"}
        for i in (1, 2)
    ]}))
    for i in (1, 2):
        (anchors / f"{i}.hdf5").touch()
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_step_6000.safetensors").write_bytes(b"test")
    (checkpoint / "benchmark_metadata.json").write_text(json.dumps({
        "checkpoint_filename": "checkpoint_step_6000.safetensors", "checkpoint_bytes": 4,
        "checkpoint_sha256": "digest", "task_prompts": {TASK: "place"}}))
    output = tmp_path / "output"
    args = ["batch", "--anchor-dir", str(anchors), "--ckpt-dir", str(checkpoint),
            "--output-dir", str(output), "--num-episodes", "2", "--no-record", "--max-new-episodes", str(quota)]
    monkeypatch.setattr("sys.argv", args)
    calls = []

    def fake_child(command, env, log_path, timeout):
        idx = int(command[command.index("--start-episode") + 1])
        calls.append(idx)
        if len(calls) == 1:
            return 1  # No result: infrastructure failure, retry same episode/seed.
        result = {"episode_index": idx, "seed": 102600000 + idx - 1,
                  "stable_success": idx == 2, "terminated_reason": "stable_success" if idx == 2 else "max_steps", "error": None}
        (log_path.parent / "per_episode.jsonl").write_text(json.dumps(result) + "\n")
        (log_path.parent / f"touchwam_episode_{idx:04d}.json").write_text('{"ik_failed_arm_targets": 0}')
        return 0

    monkeypatch.setattr(batch, "run_child", fake_child)
    monkeypatch.setattr(batch, "wait_for_simulator_memory", lambda url, directory: None)
    batch.main()
    if quota:
        assert calls == [1, 1]
        partial = json.loads((output / "summary.json").read_text())
        assert partial["state"] == "paused_between_tasks" and not partial["complete"]
        assert partial["completed"] == 1 and partial["target_episodes"] == 2
        batch.main()
    assert calls == [1, 1, 2]  # Episode 1 task failure is accepted, never retried.
    summary = json.loads((output / "summary.json").read_text())
    assert summary["complete"] and summary["stable_success_rate"] == 0.5
    batch.main()  # Same output resumes without rerunning completed episodes.
    assert calls == [1, 1, 2]
    assert len((output / "per_episode.jsonl").read_text().splitlines()) == 2
    monkeypatch.setattr("sys.argv", args + ["--episode-steps", "300"])
    with pytest.raises(ValueError, match="different evaluation plan"):
        batch.main()


def test_full_task_uses_its_own_seed_budget_and_prompt_contract(tmp_path, monkeypatch):
    task = "32_baking_tray_prep_with_tools"
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    (anchors / "one.hdf5").touch()
    (anchors / "anchors.json").write_text(json.dumps({"task": task, "episode_steps": 852, "anchors": [
        {"episode_index": 1, "file": "one.hdf5", "training_split": "not_used_for_training"}]}))
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_step_11000.safetensors").write_bytes(b"test")
    (checkpoint / "benchmark_metadata.json").write_text(json.dumps({
        "checkpoint_filename": "checkpoint_step_11000.safetensors", "checkpoint_bytes": 4,
        "checkpoint_sha256": "digest", "task_prompts": {task: "tools"}}))
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["batch", "--anchor-dir", str(anchors), "--ckpt-dir", str(checkpoint),
                                    "--output-dir", str(output), "--num-episodes", "1", "--no-record"])
    def fake_child(command, env, log_path, timeout):
        assert env["TASK_NAME"] == task
        assert command[command.index("--episode-steps")+1] == "852"
        row = dict(episode_index=1, seed=103200000, stable_success=False, terminated_reason="max_steps", error=None)
        (log_path.parent / "per_episode.jsonl").write_text(json.dumps(row)+"\n")
        (log_path.parent / "touchwam_episode_0001.json").write_text('{}')
        return 0
    monkeypatch.setattr(batch, "run_child", fake_child)
    monkeypatch.setattr(batch, "wait_for_simulator_memory", lambda url, directory: None)
    batch.main()
    summary = json.loads((output / "summary.json").read_text())
    plan = json.loads((output / "plan.json").read_text())
    assert summary["task"] == task and summary["complete"] and summary["successes"] == 0
    assert plan["checkpoint_sha256"] == "digest" and plan["episodes"][0]["seed"] == 103200000


def test_load_rows_rejects_wrong_seed(tmp_path):
    path = tmp_path / "episodes/0001"
    path.mkdir(parents=True)
    (path / "result.json").write_text('{"episode_index": 1, "seed": 0}')
    with pytest.raises(ValueError, match="identity mismatch"):
        batch.load_rows(tmp_path, {"episodes": [{"episode_index": 1, "seed": 102600000}]})


@pytest.mark.parametrize("video_error", [False, True])
def test_suite_alternates_tasks_without_reducing_fifty_episode_targets(tmp_path, monkeypatch, video_error):
    ckpt = tmp_path / 'ckpt'
    ckpt.mkdir()
    (ckpt / 'benchmark_metadata.json').write_text(json.dumps(dict(
        task_prompts=dict.fromkeys(TASKS, 'prompt'), checkpoint_filename='weights', checkpoint_sha256='digest'
    )))
    output = tmp_path / 'results'
    monkeypatch.setattr(sys, 'argv', ['suite', '--ckpt-dir', str(ckpt), '--anchor-root', str(tmp_path),
                                    '--output-dir', str(output), '--episodes-per-turn', '10'])
    order, counts = [], dict.fromkeys(TASKS, 0)

    class Child:
        def __init__(self, command, **kwargs):
            task = command[command.index('--task') + 1]
            assert command[command.index('--num-episodes') + 1] == '50'
            assert command[command.index('--max-new-episodes') + 1] == '10'
            order.append(task)
            counts[task] += 10
            target = Path(command[command.index('--output-dir') + 1])
            (target / 'summary.json').write_text(json.dumps(dict(
                complete=counts[task] == 50, completed=counts[task], successes=0, stable_success_rate=0.0
            )))

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(suite.subprocess, 'Popen', Child)
    def fake_export(root):
        assert root == output and all(count == 50 for count in counts.values())
        pending = json.loads((output / 'summary.json').read_text())
        assert pending['state'] == 'exporting_videos' and not pending['complete']
        return dict(exported=150, errors=[dict(error='encoder failed')] if video_error else []), False
    monkeypatch.setattr(videos, 'export_completed', fake_export)
    with pytest.raises(SystemExit) as exc:
        suite.main()
    assert exc.value.code == (1 if video_error else 0)
    assert order == list(TASKS) * 5
    result = json.loads((output / 'summary.json').read_text())
    assert result['complete'] is (not video_error)
    assert result['completed'] == result['target'] == 150


def test_grouped_episodes_share_a_simulator_process_and_fall_back_one_by_one(tmp_path, monkeypatch):
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    (anchors / "anchors.json").write_text(json.dumps({"task": TASK, "episode_steps": 871, "anchors": [
        {"episode_index": i, "file": f"{i}.hdf5", "training_split": "train"} for i in range(1, 8)]}))
    for i in range(1, 8):
        (anchors / f"{i}.hdf5").touch()
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_step_6000.safetensors").write_bytes(b"test")
    (checkpoint / "benchmark_metadata.json").write_text(json.dumps({
        "checkpoint_filename": "checkpoint_step_6000.safetensors", "checkpoint_bytes": 4,
        "checkpoint_sha256": "digest", "task_prompts": {TASK: "place"}}))
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["batch", "--anchor-dir", str(anchors), "--ckpt-dir", str(checkpoint),
                                     "--output-dir", str(output), "--num-episodes", "7", "--no-record",
                                     "--episodes-per-process", "3"])
    calls = []

    def fake_child(command, env, log_path, timeout):
        first = int(command[command.index("--start-episode") + 1])
        count = int(command[command.index("--num-episodes") + 1])
        calls.append((first, count, "--anchor-dir" in command, timeout))
        # The first group dies after its second episode; everything else completes.
        finished = range(first, first + (2 if (first, count) == (1, 3) else count))
        with (log_path.parent / "per_episode.jsonl").open("a") as stream:
            for idx in finished:
                stream.write(json.dumps({"episode_index": idx, "seed": 102600000 + idx - 1, "stable_success": True,
                                         "terminated_reason": "stable_success", "error": None}) + "\n")
                (log_path.parent / f"touchwam_episode_{idx:04d}.json").write_text('{"policy_steps": 10}')
        return 0 if len(finished) == count else 1

    monkeypatch.setattr(batch, "run_child", fake_child)
    monkeypatch.setattr(batch, "wait_for_simulator_memory", lambda url, directory: None)
    batch.main()
    # 1-3 as a group (episode 3 lost), then 3-5 and 6-7 as groups; group timeouts scale with their size.
    assert calls == [(1, 3, True, 2700), (3, 3, True, 2700), (6, 2, True, 1800)]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["complete"] and summary["completed"] == 7 and summary["successes"] == 7
    rows = [json.loads(line) for line in (output / "per_episode.jsonl").read_text().splitlines()]
    assert [r["episode_index"] for r in rows] == list(range(1, 8))
    assert rows[2]["eval_group"] == [3, 5] and rows[2]["eval_attempt_dir"] == "groups/0003-0005/attempt_01"
    batch.main()  # resume: nothing left to run
    assert len(calls) == 3


def test_group_that_produces_nothing_gets_single_episode_attempts(tmp_path, monkeypatch):
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    (anchors / "anchors.json").write_text(json.dumps({"task": TASK, "episode_steps": 871, "anchors": [
        {"episode_index": i, "file": f"{i}.hdf5", "training_split": "train"} for i in (1, 2)]}))
    for i in (1, 2):
        (anchors / f"{i}.hdf5").touch()
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_step_6000.safetensors").write_bytes(b"test")
    (checkpoint / "benchmark_metadata.json").write_text(json.dumps({
        "checkpoint_filename": "checkpoint_step_6000.safetensors", "checkpoint_bytes": 4,
        "checkpoint_sha256": "digest", "task_prompts": {TASK: "place"}}))
    output = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["batch", "--anchor-dir", str(anchors), "--ckpt-dir", str(checkpoint),
                                     "--output-dir", str(output), "--num-episodes", "2", "--no-record",
                                     "--episodes-per-process", "2"])
    calls = []

    def fake_child(command, env, log_path, timeout):
        first = int(command[command.index("--start-episode") + 1])
        count = int(command[command.index("--num-episodes") + 1])
        calls.append((first, count, "--anchor-hdf5" in command))
        if count > 1:
            return 1  # the grouped process never gets anywhere
        (log_path.parent / "per_episode.jsonl").write_text(json.dumps(
            {"episode_index": first, "seed": 102600000 + first - 1, "stable_success": False,
             "terminated_reason": "max_steps", "error": None}) + "\n")
        (log_path.parent / f"touchwam_episode_{first:04d}.json").write_text('{"policy_steps": 10}')
        return 0

    monkeypatch.setattr(batch, "run_child", fake_child)
    monkeypatch.setattr(batch, "wait_for_simulator_memory", lambda url, directory: None)
    batch.main()
    # The failed group is not retried as a group for its first episode: episode 1 runs alone,
    # then episode 2 is the only one left and also runs alone.
    assert calls == [(1, 2, False), (1, 1, True), (2, 1, True)]
    assert json.loads((output / "summary.json").read_text())["completed"] == 2
