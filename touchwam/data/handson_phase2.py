"""HandsOn adaptation of the phase-2 chunk-start-relative pose contract.

Raw actions remain controller commands (not substituted next measured poses).
The stationary simulation-world frame is retained as the common pose frame.
Hand joints remain absolute, in the published Wuji20 control order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from touchwam.data.handson import HandsOnDataset, HandsOnMixture, HandsOnStore, DST, UNIFY_MAP, eef52_to_unified58
from touchwam.data.eef_base_delta import WIDTH, finish_group, relative, apply_table, _anchored

SCHEMA = "handson_phase2_relative_stats_v1"
JOINT_PROVENANCE = "provenance/joint_order_4c9d1ded8cc931bddc8489e8817e6b2ec94ee543d4586fd4a581a5c59f4cd511.json"


def validate_joint_order(root):
    path = Path(root) / JOINT_PROVENANCE
    raw = json.loads(path.read_text())
    expected = {side: [f"{side}_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)]
                for side in ("left", "right")}
    if (raw.get("target_order_schema") != "dexomni.wuji.hand20.control.v1"
            or raw.get("conversion_applied") is not True or raw.get("target_hand_joint_names") != expected):
        raise ValueError("HandsOn needs the published finger-major Wuji20 control order")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slots(raw58):
    out = np.full((len(raw58), WIDTH), np.nan, np.float64)
    out[:, DST] = raw58
    return out


class HandsOnPhase2Dataset(HandsOnDataset):
    def _load_normalization(self, path):
        raw = json.loads(Path(path).read_text())
        meta = raw.get("handson_phase2", {})
        if (meta.get("schema") != SCHEMA or meta.get("manifest_sha256") != self.store.manifest_sha256
                or meta.get("steps") != 32 or meta.get("action_mode") != "eef_base_delta"
                or meta.get("joint_provenance_sha256") != validate_joint_order(self.store.root)
                or meta.get("unify_map") != list(DST)):
            raise ValueError("HandsOn phase-2 statistics differ from data, horizon, joints or relative action contract")
        self._phase2_meta = meta
        a, s = raw["eef"], raw["eef_state"]
        self._action_table = tuple(np.asarray(a[k], np.float64) for k in ("q01", "q99", "clip"))
        self._state_table = tuple(np.asarray(s[k], np.float64) for k in ("q01", "q99", "clip"))
        if (any(x.shape != (32, 58) for x in self._action_table[:2])
                or any(x.shape != (58,) for x in self._state_table[:2])
                or self._action_table[2].shape != (58,) or self._state_table[2].shape != (58,)
                or any(not np.isfinite(x).all() for x in (*self._action_table, *self._state_table))
                or np.any(self._action_table[1] <= self._action_table[0])
                or np.any(self._state_table[1] <= self._state_table[0])):
            raise ValueError("Invalid phase-2 normalization tables")
        return a, s

    def _normalize_chunk(self, action, state):
        rel = relative(slots(action), slots(state)[0])[:, DST]
        return apply_table(rel, *self._action_table), apply_table(state, *self._state_table)

    @classmethod
    def from_config(cls, config, split="train"):
        cfg = dict(config)
        if cfg.get("action_mode") != "eef_base_delta" or cfg.get("normalize_mode") != "quantile":
            raise ValueError("HandsOn phase 2 requires chunk-relative actions and step-wise quantiles")
        # The parent validates the shared raw-data/slot contract; normalization is dispatched above.
        cfg["action_mode"] = "eef"
        ds = super().from_config(cfg, split)
        ds.training_data_contract.update(
            dataset_type="handson_phase2", action_representation="chunk_start_relative_pose_absolute_wuji20",
            action_semantics="controller_command_relative_to_measured_chunk_start",
            anchor="chunk_start", rotation="base_left_mul", hand_slot_layout="hand_slots_v1_wuji20",
            joint_provenance_sha256=ds._phase2_meta["joint_provenance_sha256"],
            pose_frame="simulation_world", normalization="stepwise_quantile",
            raw_action_semantics="absolute_controller_command")
        return ds

    @property
    def normalization_sources(self):
        return {"handson": {"training_modality": "video_action",
                "config": {"action_mode": "eef_base_delta", "normalize_mode": "quantile",
                           "normalization_layout": "raw_58_stepwise", "unify_action": True,
                           "unify_action_map": UNIFY_MAP, "unify_state_map": UNIFY_MAP,
                           "anchor": "chunk_start", "rotation": "base_left_mul", "pose_frame": "simulation_world"},
                "stats_payload": {"eef": self.action_stats, "eef_state": self.state_stats}}}


class HandsOnPhase2Mixture(HandsOnMixture):
    dataset_class = HandsOnPhase2Dataset


def write_stats(root, output, max_windows=60000, seed=42):
    store = HandsOnStore(root)
    joint_sha = validate_joint_order(store.root)
    episodes = [r for r in store.rows if r["split"] == "train" and int(r["frames"]) >= 33]
    counts = np.asarray([int(r["frames"]) - 32 for r in episodes])
    offsets = np.r_[0, np.cumsum(counts)]
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(int(offsets[-1]), min(max_windows, int(offsets[-1])), replace=False))
    chunks, states, absolute = [], [], []
    for i, row in enumerate(episodes):
        ix = chosen[(chosen >= offsets[i]) & (chosen < offsets[i+1])] - offsets[i]
        if not len(ix):
            continue
        state52, action52, _, _ = HandsOnDataset._numeric(str(store.root / row["data_path"]))
        s, a = slots(eef52_to_unified58(state52)), slots(eef52_to_unified58(action52))
        dp, dev = _anchored(s, a, ix, np.full(len(ix), len(a)-1), 32)
        chunks.append((dp, dev))
        states.append(s[ix])
        absolute.append(a[ix[:, None] + np.arange(32)])
        if i % 1000 == 0:
            print(f"numeric episodes {i}/{len(episodes)}", flush=True)
    group = finish_group(np.concatenate([p[0] for p in chunks]), np.concatenate([p[1] for p in chunks]),
                         np.concatenate(states), np.concatenate(absolute).reshape(-1, WIDTH), 32)
    payload = {}
    for key, stream in (("eef", "action"), ("eef_state", "state")):
        payload[key] = {f: np.asarray(group[stream][f])[..., DST].tolist() for f in ("q01", "q99", "clip")}
    payload["handson_phase2"] = {
        "schema": SCHEMA, "manifest_sha256": store.manifest_sha256, "joint_provenance_sha256": joint_sha,
        "steps": 32, "action_mode": "eef_base_delta", "unify_map": [int(i) for i in DST],
        "seed": seed, "windows": len(chosen), "population": "uniform train-split complete 33-row windows",
        "anchor": "chunk_start", "rotation": "base_left_mul", "pose_frame": "simulation_world",
        "raw_action_semantics": "absolute_controller_command",
        "clipped_over_threshold": group["clipped_over_threshold"]}
    out = Path(output).resolve()
    if out.is_relative_to(store.root):
        raise ValueError("Statistics output must be outside the immutable data publication")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(out)
    print(f"wrote {out}: {len(chosen)} train windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-windows", type=int, default=60000)
    args = parser.parse_args()
    write_stats(args.data_root, args.output, args.max_windows)

