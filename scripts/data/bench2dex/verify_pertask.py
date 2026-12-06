#!/usr/bin/env python3
"""Check per-task releases end to end without a GPU: reader windows and evaluation IK.

For each release: the training reader builds train and val windows, and recorded
label rows are inverted by the evaluation adapter (``DexKinematics``) seeded from the
previous measured qpos, the way the simulator loop calls it. Results go to
``<output-root>/_verification/<task>.json``; the release itself is not modified.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.bench2dex.policy import DexKinematics  # noqa: E402
from touchwam.data.bench2dex_touchwam import Bench2DexTouchWAMMixture  # noqa: E402


def verify(release: Path, episodes: int, rows: int) -> dict:
    meta = json.loads((release / "manifest.json").read_text())
    task, embodiment = meta["task_name"], meta["embodiment"]
    result = dict(task=task, robot_key=meta["robot_key"])
    for split in ("train", "val"):
        data = Bench2DexTouchWAMMixture.from_config(dict(manifest_path=str(release / "manifest.json"), task_name=task), split)
        sample = data[len(data) // 2]
        n = len(meta["region_names"])
        if (sample["action"].shape != (32, 80) or sample["tactile_maps"].shape != (4, n, 1, 32, 32)
                or int(sample["action_mask"][0].sum()) != embodiment["raw_dim"] or not np.isfinite(sample["action"]).all()):
            raise ValueError(f"{task}/{split}: unexpected sample")
        result[f"{split}_windows"] = len(data)
    prepared = release / "prepared"
    kin = DexKinematics(prepared / "robot.urdf", prepared / "active_dof_maps.yml", embodiment=embodiment)
    position, rotation, accepted, hand = [], [], 0, 0.0
    source_root = Path(meta["source_root"])
    for source, ep in list(meta["episodes"].items())[:episodes]:
        with np.load(prepared / ep["numeric"]) as z, h5py.File(source_root / source) as h5:
            names = [v.decode() if isinstance(v, bytes) else str(v) for v in h5["robot/joint_names"][:]]
            qpos = h5["robot/qpos"][:]
            active = kin.active
            index = [names.index(name) for name in active]
            a, b = ep["segments"][0]
            for t in np.linspace(a + 1, b - 1, rows, dtype=int):
                kin.reset()
                target = kin.joint_action(z["action"][t].astype(np.float64), qpos[t - 1, index], active)
                d = kin.last_diagnostics
                accepted += all(x["accepted"] for x in d)
                position.append(max(x["position_error_m"] for x in d))
                rotation.append(max(x["rotation_error_rad"] for x in d))
                hand_names = kin.hands[0] + kin.hands[1]
                labels = np.r_[z["action"][t][9:9 + len(kin.hands[0])], z["action"][t][kin.offsets[1] + 9:]]
                hand = max(hand, float(np.abs(target[[active.index(n) for n in hand_names]] - labels).max()))
    total = len(position)
    result.update(ik_rows=total, ik_accepted_rate=accepted / total,
                  ik_position_error_m=dict(median=float(np.median(position)), max=float(np.max(position))),
                  ik_rotation_error_rad=dict(median=float(np.median(rotation)), max=float(np.max(rotation))),
                  hand_label_max_abs_delta=hand)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--task", nargs="*", help="Default: every built release under --output-root")
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--rows", type=int, default=25)
    args = parser.parse_args()
    tasks = args.task or sorted(p.name for p in args.output_root.iterdir() if (p / "READY.json").is_file())
    (args.output_root / "_verification").mkdir(exist_ok=True)
    for task in tasks:
        result = verify(args.output_root / task, args.episodes, args.rows)
        (args.output_root / "_verification" / f"{task}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    write_index(args.output_root)


def write_index(root: Path):
    """INDEX.json / INDEX.md over every release that has a verification record."""
    rows = []
    for path in sorted((root / "_verification").glob("*.json")):
        check = json.loads(path.read_text())
        meta = json.loads((root / check["task"] / "manifest.json").read_text())
        audit = json.loads((root / check["task"] / "action_audit.json").read_text())
        rows.append(dict(
            task=check["task"], robot_key=meta["robot_key"], raw_dim=meta["embodiment"]["raw_dim"],
            hand_dofs=meta["embodiment"]["hand_dofs"], unify_action_map=meta["unify_action_map"],
            fingertips=len(meta["region_names"]), train_windows=check["train_windows"], val_windows=check["val_windows"],
            prompt=next(iter(meta["episodes"].values()))["prompt"], ik_accepted_rate=check["ik_accepted_rate"],
            ik_position_error_max_m=check["ik_position_error_m"]["max"],
            label_clip_changed_values=audit["changed_values"], reference=audit.get("reference_comparison"),
            builder_sha256=meta["builder_sha256"], manifest=str(root / check["task"] / "manifest.json"),
            train_overrides=str(root / check["task"] / "train_overrides.json")))
    (root / "INDEX.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    lines = ["| task | robot | raw | hand | tips | train win | val win | IK ok | IK max err (m) | Sharpa ref |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        ref = "equal" if r["reference"] else ""
        lines.append(f"| {r['task']} | {r['robot_key']} | {r['raw_dim']} | {r['hand_dofs'][0]}+{r['hand_dofs'][1]} | "
                     f"{r['fingertips']} | {r['train_windows']} | {r['val_windows']} | {r['ik_accepted_rate']:.2f} | "
                     f"{r['ik_position_error_max_m']:.1e} | {ref} |")
    (root / "INDEX.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
