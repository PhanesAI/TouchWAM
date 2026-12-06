import json
from pathlib import Path

from benchmarks.dexjoco.eval_dexjoco_parallel import (
    ALL_TASKS,
    build_overall_summary,
    build_shard_plan,
    merge_task_shards,
    order_tasks_lpt,
    shard_result_valid,
)


def test_lpt_ordering_and_shard_plan():
    ordered = order_tasks_lpt(ALL_TASKS)
    assert len(ordered) == 11
    assert ordered[0] == "bimanual_assembly"
    assert ordered[-1] == "water_plant"

    plan = build_shard_plan(
        ALL_TASKS,
        episodes_per_task=50,
        shard_size=5,
        base_seed=0,
        seed_stride=1000,
        save_videos=5,
    )
    assert len(plan) == 110
    # Each task has 10 shards of 5 episodes, distinct seeds, and exactly 5 saved videos on shard 0
    for task in ALL_TASKS:
        ts = [s for s in plan if s.task == task]
        assert len(ts) == 10
        assert sum(s.episodes for s in ts) == 50
        assert [s.episode_start for s in ts] == list(range(0, 50, 5))
        assert [s.seed for s in ts] == [i * 1000 for i in range(10)]
        assert [s.save_videos for s in ts] == [5] + [0] * 9


def test_shard_plan_spreads_video_budget_across_shards():
    plan = build_shard_plan(
        ["water_plant"],
        episodes_per_task=12,
        shard_size=5,
        base_seed=7,
        seed_stride=100,
        save_videos=8,
    )
    assert [(s.episodes, s.seed, s.save_videos) for s in plan] == [
        (5, 7, 5),
        (5, 107, 3),
        (2, 207, 0),
    ]


def test_merge_task_shards_and_summary(tmp_path: Path):
    shards = build_shard_plan(
        ["bimanual_assembly", "water_plant"],
        episodes_per_task=6,
        shard_size=3,
        base_seed=0,
        seed_stride=1000,
        save_videos=2,
    )
    shards_root = tmp_path / "_shards"
    for sh in shards:
        sdir = shards_root / sh.task / sh.shard_id
        vdir = sdir / "videos"
        vdir.mkdir(parents=True, exist_ok=True)
        recs = []
        for i in range(sh.episodes):
            succ = (sh.task == "water_plant") or ((sh.episode_start + i) % 2 == 0)
            vpath = None
            if i < sh.save_videos:
                vp = vdir / f"ep_{i:03d}_{'succ' if succ else 'fail'}.mp4"
                vp.write_bytes(b"fake-mp4")
                vpath = str(vp)
            recs.append(
                {
                    "episode": i,
                    "success": succ,
                    "done": not succ,
                    "steps": 100 + sh.episode_start + i,
                    "infer_calls": 7,
                    "mean_infer_s": 1.05,
                    "wall_s": 12.0,
                    "video": vpath,
                }
            )
        payload = {
            "task": sh.task,
            "config": f"/fake/{sh.task}.yaml",
            "dual_arm": sh.task.startswith("bimanual_"),
            "regime": "rand_obj",
            "randomize_dynamics": False,
            "action_space": "relative",
            "exec_horizon": 16,
            "max_steps": None,
            "seed": sh.seed,
            "episodes": sh.episodes,
            "successes": sum(1 for r in recs if r["success"]),
            "success_rate": round(sum(1 for r in recs if r["success"]) / sh.episodes, 4),
            "episode_results": recs,
        }
        (sdir / "results.json").write_text(json.dumps(payload))
        assert shard_result_valid(sdir / "results.json", sh.episodes)

    merged = []
    for task in ("bimanual_assembly", "water_plant"):
        ts = [s for s in shards if s.task == task]
        m = merge_task_shards(task, ts, shards_root, tmp_path / task)
        merged.append(m)
        assert m["episodes"] == 6
        assert [r["episode"] for r in m["episode_results"]] == [0, 1, 2, 3, 4, 5]
        # Videos copied with global episode indices
        vids = sorted(p.name for p in (tmp_path / task / "videos").glob("*.mp4"))
        assert len(vids) == 2

    overall = build_overall_summary(
        merged,
        checkpoint="/fake/checkpoint_step_15000.safetensors",
        regime="rand_obj",
        episodes_per_task=6,
        shard_size=3,
        base_seed=0,
        gpus=[0, 1],
        servers_per_gpu=2,
        wall_s=123.4,
    )
    assert overall["completed_tasks"] == 2
    assert overall["bimanual_mean_success_rate"] == 0.5
    assert overall["single_arm_mean_success_rate"] == 1.0
    assert overall["mean_success_rate"] == 0.75
    assert overall["total_workers"] == 4


def test_click_mouse_warmup_matches_official():
    import numpy as np
    from benchmarks.dexjoco.eval_dexjoco import CLICK_MOUSE_WARMUP_ACTION, CLICK_MOUSE_WARMUP_STEPS

    assert CLICK_MOUSE_WARMUP_STEPS == 30
    assert CLICK_MOUSE_WARMUP_ACTION.shape == (22,)
    assert np.isclose(CLICK_MOUSE_WARMUP_ACTION[0], -4.4294e-01)
    assert np.isclose(CLICK_MOUSE_WARMUP_ACTION[2], 1.5170e00)
    assert np.isclose(CLICK_MOUSE_WARMUP_ACTION[3], -3.14156462e00)
    assert np.isclose(CLICK_MOUSE_WARMUP_ACTION[18], 0.263)


def test_resolve_checkpoint_name_falls_back_to_model_safetensors(tmp_path):
    from benchmarks.dexjoco.eval_dexjoco_parallel import _resolve_checkpoint_name

    (tmp_path / "model.safetensors").write_bytes(b"stub")
    assert _resolve_checkpoint_name(tmp_path, None) == "model.safetensors"
    assert _resolve_checkpoint_name(tmp_path, "model.safetensors") == "model.safetensors"
    (tmp_path / "checkpoint_step_500.safetensors").write_bytes(b"stub")
    assert _resolve_checkpoint_name(tmp_path, None) == "checkpoint_step_500.safetensors"
