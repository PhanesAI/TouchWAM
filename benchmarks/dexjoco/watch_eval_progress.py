#!/usr/bin/env python3
"""Live progress and success-rate monitor for eval_dexjoco_parallel.py."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

ALL_TASKS = (
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
    "bimanual_photograph",
    "bimanual_unlock_ipad",
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
)

EP_RE = re.compile(
    r"\[([a-z0-9_]+)\]\s+ep\s+(\d+)/(\d+)\s+success=(True|False)\s+steps=(\d+)\s+infer_calls=(\d+)\s+mean_infer=([0-9.]+)s\s+wall=([0-9.]+)s"
)
SHARD_RE = re.compile(r"eval_(.+)_(shard_\d+_ep\d+_\d+)_w(\d+)\.log$")


def collect_progress(out_dir: Path, target_eps: int) -> str:
    shards_root = out_dir / "_shards"
    logs_dir = out_dir / "logs"

    task_eps: dict[str, dict[tuple[str, int], dict]] = {t: {} for t in ALL_TASKS}
    active_shards: dict[str, int] = {t: 0 for t in ALL_TASKS}

    if logs_dir.is_dir():
        for lp in sorted(logs_dir.glob("eval_*.log")):
            m = SHARD_RE.match(lp.name)
            if not m:
                continue
            task, shard_id, _wid = m.groups()
            task_eps.setdefault(task, {})
            active_shards.setdefault(task, 0)
            res_path = shards_root / task / shard_id / "results.json"
            if res_path.is_file():
                try:
                    d = json.loads(res_path.read_text())
                    for rec in d.get("episode_results", []):
                        task_eps[task][(shard_id, int(rec["episode"]))] = {
                            "success": bool(rec["success"]),
                            "steps": int(rec["steps"]),
                            "wall_s": float(rec["wall_s"]),
                            "infer_s": float(rec.get("mean_infer_s", 0.0)),
                        }
                    continue
                except Exception:
                    pass
            active_shards[task] += 1
            try:
                text = lp.read_text(errors="ignore")
            except OSError:
                continue
            for em in EP_RE.finditer(text):
                ep_num = int(em.group(2)) - 1
                task_eps[task][(shard_id, ep_num)] = {
                    "success": em.group(4) == "True",
                    "steps": int(em.group(5)),
                    "infer_s": float(em.group(7)),
                    "wall_s": float(em.group(8)),
                }

    if shards_root.is_dir():
        for res_path in sorted(shards_root.glob("*/*/results.json")):
            task = res_path.parent.parent.name
            shard_id = res_path.parent.name
            task_eps.setdefault(task, {})
            try:
                d = json.loads(res_path.read_text())
                for rec in d.get("episode_results", []):
                    key = (shard_id, int(rec["episode"]))
                    if key not in task_eps[task]:
                        task_eps[task][key] = {
                            "success": bool(rec["success"]),
                            "steps": int(rec["steps"]),
                            "wall_s": float(rec["wall_s"]),
                            "infer_s": float(rec.get("mean_infer_s", 0.0)),
                        }
            except Exception:
                pass

    lines = []
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    total_done = sum(len(v) for v in task_eps.values())
    total_succ = sum(sum(1 for r in v.values() if r["success"]) for v in task_eps.values())
    total_target = len(task_eps) * target_eps
    pct_done = 100.0 * total_done / max(total_target, 1)
    overall_sr = 100.0 * total_succ / total_done if total_done else 0.0

    driver_log = out_dir / "driver.log"
    elapsed_str = ""
    if driver_log.is_file():
        dt = time.time() - driver_log.stat().st_ctime
        elapsed_str = f" | running ~{dt/60.0:.1f}m"

    lines.append(f"[{now}] DexJoCo Parallel Eval: {out_dir.name}{elapsed_str}")
    lines.append(
        f"Total: {total_done}/{total_target} eps ({pct_done:.1f}%) | Live pooled SR: {total_succ}/{total_done} ({overall_sr:.1f}%)"
    )
    lines.append("")
    lines.append(f"{'Task':<25} {'Type':<6} {'Done':>7} {'Succ':>6} {'SR':>7} {'AvgStep':>8} {'AvgWall':>8} {'Active':>6}")
    lines.append("-" * 82)

    b_srs, s_srs = [], []
    for task in sorted(task_eps.keys()):
        recs = list(task_eps[task].values())
        n = len(recs)
        succ = sum(1 for r in recs if r["success"])
        dual = task.startswith("bimanual_")
        tag = "dual" if dual else "single"
        act = active_shards.get(task, 0)
        if n > 0:
            sr = 100.0 * succ / n
            avg_st = sum(r["steps"] for r in recs) / n
            avg_wl = sum(r["wall_s"] for r in recs) / n
            (b_srs if dual else s_srs).append(sr)
            lines.append(
                f"{task:<25} {tag:<6} {n:>3}/{target_eps:<3} {succ:>6} {sr:>6.1f}% {avg_st:>8.1f} {avg_wl:>7.1f}s {act:>6}"
            )
        else:
            lines.append(
                f"{task:<25} {tag:<6} {0:>3}/{target_eps:<3} {'-':>6} {'-':>7} {'-':>8} {'-':>8} {act:>6}"
            )

    lines.append("-" * 82)
    all_srs = b_srs + s_srs
    mean_sr = f"{sum(all_srs)/len(all_srs):.2f}%" if all_srs else "-"
    b_mean = f"{sum(b_srs)/len(b_srs):.2f}%" if b_srs else "-"
    s_mean = f"{sum(s_srs)/len(s_srs):.2f}%" if s_srs else "-"
    lines.append(
        f"Task-mean SR (started={len(all_srs)}/11): overall={mean_sr} | bimanual={b_mean} ({len(b_srs)}/5) | single={s_mean} ({len(s_srs)}/6)"
    )
    if (out_dir / "summary.json").is_file():
        lines.append(f"FINISHED -> {out_dir / 'summary.json'}")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Live monitor for eval_dexjoco_parallel.py")
    p.add_argument("output_dir", type=str, help="Evaluation output directory")
    p.add_argument("--episodes", type=int, default=50, help="Target episodes per task (default: 50)")
    p.add_argument("--watch", type=float, default=0.0, help="Refresh interval in seconds (0 = print once)")
    args = p.parse_args()

    out_dir = Path(args.output_dir).resolve()
    if args.watch <= 0:
        print(collect_progress(out_dir, args.episodes))
        return 0

    try:
        while True:
            os.system("clear")
            print(collect_progress(out_dir, args.episodes))
            if (out_dir / "summary.json").is_file():
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
