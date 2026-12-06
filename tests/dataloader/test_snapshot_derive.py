"""scripts/data/derive_snapshot.py: episode-list subsets of a snapshot, with copied stats and text cache."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from touchwam.data.snapshot.sidecar import sha256_file
from touchwam.data.utils import encode_cache as ec
from tests.dataloader.test_snapshot import _builder, _source_cfg, _write_bucket, _write_sidecar, fake_decode  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
DIM = 8


def _derive_module():
    from touchwam.data.snapshot import derive

    return derive


def _parent_cache(cache: Path, snapshot, seed=0):
    """Packed synthetic cache whose signature matches ``snapshot``; row i is a random block for text i."""
    rng = np.random.default_rng(seed)
    n = len(snapshot)
    lens = rng.integers(2, 9, n).astype(np.int32)
    rows = [rng.integers(-3000, 3000, (int(k), DIM)).astype(np.int16) for k in lens]
    cache.mkdir()
    path = cache / ec.shard_name(0, 1)
    path.write_bytes(b"".join(r.tobytes() for r in rows))
    sig = snapshot.text_signature()
    ec.write_shard_record(cache, 0, 1, 0, n, path, extra={
        "signature_sha256": ec.digest(sig), "encoder_fingerprint": "enc", "tokenizer_sha256": "tok",
        "row_shape": [int(lens.max()), DIM], "num_rows": n, "encode_batch": 48, "vae_encode_options": {},
        "layout": ec.LAYOUT_PACKED})
    (cache / "prompts.json").write_text(json.dumps(snapshot.text_list))
    np.save(cache / "seq_lens.npy", lens)
    ec.finalize_meta(cache, kind="text", signature=sig, num_rows=n, row_shape=[int(lens.max()), DIM], count=1,
                     side_files={k: ec.sha256_file(cache / k) for k in ("prompts.json", "seq_lens.npy")},
                     layout=ec.LAYOUT_PACKED, row_tokens=lens, extra={"batch": 48, "padding": "per_row_valid_tokens"})
    ec.verify_cache(cache)
    return {t: r for t, r in zip(snapshot.text_list, rows)}


@pytest.fixture
def parent(tmp_path, fake_decode):  # noqa: F811
    from touchwam.data.snapshot.store import Snapshot

    lengths = [120, 90, 60]
    raw = tmp_path / "raw"
    _write_bucket(raw, "sub_a", lengths)
    labels = [(0, 10, 60, "pick"), (0, 60, 110, "place"), (1, 10, 80, "push")]
    side = tmp_path / "sidecar"
    _write_sidecar(side, "sub_a", lengths, ["ok", "ok", "ok"], labels)
    meta = json.loads((side / "SIDECAR.json").read_text())
    meta.update(dataset="RW-RL", raw={"buckets": {"sub_a": {"fps": 15.0}}})
    (side / "SIDECAR.json").write_text(json.dumps(meta))
    b = _builder()
    snap = tmp_path / "parent"
    b.write_snapshot(snap, {"rwrl": b.build_source("rwrl", _source_cfg(raw, side), seed=0)}, {"experiment": "test"})
    rows = _parent_cache(snap / "text_cache", Snapshot(snap))
    return dict(raw=raw, side=side, snap=snap, rows=rows)


def _write_list(path: Path, ids, dataset="RW-RL"):
    path.write_text("".join(json.dumps({"dataset": dataset, "source_id": i}) + "\n" for i in ids))
    return path


def test_derive_filters_episodes_and_copies_stats_and_cache(tmp_path, parent):
    from touchwam.data.registry import build_dataset
    from touchwam.data.snapshot.store import Snapshot, SnapshotTextCache

    d = _derive_module()
    lst = _write_list(tmp_path / "list.jsonl", ["r0", "r0", "r2", "nope"])
    out = tmp_path / "derived"
    body = d.derive(parent["snap"], lst, out, log=lambda m: None)
    rep = json.loads((out / "DERIVE.json").read_text())["sources"]["rwrl"]
    assert rep["unique_ids"] == 3 and rep["episodes"] == 2
    assert rep["skipped"] == {"not_in_sidecar": 1}
    # episode 0 legal [10, 110) -> 99 starts (min window 2); episode 2 [10, 50) -> 39
    assert rep["windows"] == 99 + 39 and body["sources"]["rwrl"]["windows"] == 138
    assert body["texts"] == 3  # the whole task + pick + place ("push" belonged to episode 1)
    assert body["derived_from"]["snapshot_id"] == Snapshot(parent["snap"]).snapshot_id
    for f in ("stats.json", "normalization_stats.json"):
        assert sha256_file(out / "sources/rwrl" / f) == sha256_file(parent["snap"] / "sources/rwrl" / f)

    derived = Snapshot(out)
    cache = SnapshotTextCache(str(out / "text_cache"), derived)  # unchanged training-side checks
    for t in derived.text_list:
        got, n = cache.get(t)
        assert n == len(parent["rows"][t])
        assert torch.equal(got.view(torch.int16), torch.from_numpy(parent["rows"][t]))
    meta = ec.load_verified_meta(out / "text_cache", "text")
    assert meta["encoder_fingerprint"] == "enc" and meta["tokenizer_sha256"] == "tok"

    cfg = _source_cfg(parent["raw"], parent["side"], snapshot_dir=str(out), text_cache_dir=str(out / "text_cache"))
    ds = build_dataset(cfg)
    assert len(ds) == 138 and [list(b._eps_df.episode_index) for b in ds.buckets] == [[0, 2]]
    prompts = {ds[i]["prompt"] for i in range(0, len(ds), 7)}
    assert prompts <= {"the whole task", "pick", "place"}
    over = (out / "TRAIN_OVERRIDES.txt").read_text()
    assert f"dataloader.snapshot_dir={out}" in over and "dataloader.datasets.rwrl.weight=" in over


def test_derive_rules(tmp_path, parent):
    d = _derive_module()
    with pytest.raises(SystemExit, match="require-all"):
        d.derive(parent["snap"], _write_list(tmp_path / "a.jsonl", ["r0", "nope"]), tmp_path / "a",
                 require_all=True, log=lambda m: None)
    with pytest.raises(SystemExit, match="not in parent"):
        d.derive(parent["snap"], _write_list(tmp_path / "b.jsonl", ["r0"], dataset="DROID"), tmp_path / "b",
                 log=lambda m: None)
    with pytest.raises(SystemExit, match="nothing selected"):
        d.derive(parent["snap"], _write_list(tmp_path / "c.jsonl", ["nope"]), tmp_path / "c", log=lambda m: None)
    for name in ("a", "b", "c"):
        assert not (tmp_path / name).exists() and not (tmp_path / f"{name}.partial").exists()


def _rules(path: Path, **change):
    rule = dict(name="r", source="rwrl", bucket_regex="^sub_a$", must_not_remain=[r"\bpick\b"],
                substitutions=[[r"\bpick\b", "grab"], [r"\bplace\b", "push"]])
    rule.update(change)
    path.write_text(json.dumps({"schema": "touchwam_text_rules_v1", "name": "t", "rules": [rule]}))
    return path


def test_text_rules_rewrite_the_named_buckets_and_leave_the_cache_to_be_built(tmp_path, parent):
    import pyarrow.parquet as pq

    from touchwam.data.registry import build_dataset
    from touchwam.data.snapshot.store import Snapshot

    d = _derive_module()
    lst = _write_list(tmp_path / "list.jsonl", ["r0", "r1", "r2"])
    rules = _rules(tmp_path / "rules.json")
    out = tmp_path / "derived"
    body = d.derive(parent["snap"], lst, out, log=lambda m: None, text_rules=rules)
    derived = Snapshot(out)
    # "pick" -> "grab" is a new text; "place" -> "push" lands on a text the parent already holds.
    assert derived.text_list == ["grab", "push", "the whole task"] and body["texts"] == 3
    assert [derived.index_of(t) for t in derived.text_list] == [0, 1, 2]
    lab = pq.read_table(out / "sources/rwrl/labels.parquet").to_pylist()
    segments = {r["episode_index"]: [derived.text(i) for i in r["seg_text"]] for r in lab}
    assert segments == {0: ["grab", "push"], 1: ["push"], 2: []}
    assert {derived.text(r["task_text_id"]) for r in lab} == {"the whole task"}

    meta = json.loads((out / "DERIVE.json").read_text())
    record = meta["text_rules"]
    assert record["sha256"] == sha256_file(rules) and record["new_texts"] == 1
    assert record["spec"]["rules"][0]["substitutions"][0] == [r"\bpick\b", "grab"]
    report = record["report"][0]
    assert (report["episodes"], report["texts"], report["changed"], report["buckets"]) == (3, 4, 2, ["sub_a"])
    assert ["pick", "grab"] in report["examples"]
    assert "build_text_cache.py --reuse" in meta["rules"]["text_cache"]
    # The parent cache has no row for the new text: nothing is copied, the overrides name the cache to build.
    assert not (out / "text_cache").exists()
    assert f"dataloader.text_cache_dir={out / 'text_cache'}" in (out / "TRAIN_OVERRIDES.txt").read_text()

    _parent_cache(out / "text_cache", derived, seed=1)  # stands in for build_text_cache.py --reuse
    cfg = _source_cfg(parent["raw"], parent["side"], snapshot_dir=str(out), text_cache_dir=str(out / "text_cache"))
    ds = build_dataset(cfg)
    prompts = {ds[i]["prompt"] for i in range(0, len(ds), 5)}
    assert prompts <= {"the whole task", "grab", "push"} and "grab" in prompts


def test_text_rules_leave_other_buckets_alone_and_refuse_what_they_cannot_clean(tmp_path, parent):
    from touchwam.data.snapshot.store import Snapshot

    d = _derive_module()
    lst = _write_list(tmp_path / "list.jsonl", ["r0", "r1", "r2"])
    plain = d.derive(parent["snap"], lst, tmp_path / "plain", log=lambda m: None)
    other = d.derive(parent["snap"], lst, tmp_path / "other", log=lambda m: None,
                     text_rules=_rules(tmp_path / "other.json", bucket_regex="^another$"))
    assert Snapshot(tmp_path / "other").text_list == Snapshot(tmp_path / "plain").text_list
    assert other["texts_digest"] == plain["texts_digest"] and (tmp_path / "other/text_cache/meta.json").is_file()
    assert json.loads((tmp_path / "other/DERIVE.json").read_text())["text_rules"]["new_texts"] == 0
    absent = d.derive(parent["snap"], lst, tmp_path / "absent", log=lambda m: None,
                      text_rules=_rules(tmp_path / "absent.json", source="droid"))
    assert absent["texts_digest"] == plain["texts_digest"]
    with pytest.raises(SystemExit, match="must remove"):
        d.derive(parent["snap"], lst, tmp_path / "left", log=lambda m: None,
                 text_rules=_rules(tmp_path / "left.json", substitutions=[[r"\bplace\b", "push"]]))
    with pytest.raises(SystemExit, match="empties the text"):
        d.derive(parent["snap"], lst, tmp_path / "empty", log=lambda m: None,
                 text_rules=_rules(tmp_path / "empty.json", substitutions=[["pick", ""]]))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "other", "rules": []}))
    with pytest.raises(SystemExit, match="touchwam_text_rules_v1"):
        d.derive(parent["snap"], lst, tmp_path / "bad", log=lambda m: None, text_rules=bad)
    with pytest.raises(SystemExit, match="not valid"):
        d.derive(parent["snap"], lst, tmp_path / "regex", log=lambda m: None,
                 text_rules=_rules(tmp_path / "regex.json", substitutions=[["(", "x"]]))
    for name in ("left", "empty", "bad", "regex"):
        assert not (tmp_path / name).exists() and not (tmp_path / f"{name}.partial").exists()


def test_single_arm_gripper_rules_replace_the_arm_side_only():
    import re

    spec = _derive_module().load_text_rules(ROOT / "scripts/data/text_rules/single_arm_gripper_v1.json")
    rule = next(r for r in spec["rules"] if r["name"] == "interndata_franka")
    assert re.search(rule["bucket_regex"], "long_horizon_tasks/franka/sweep_the_trash")
    assert not re.search(rule["bucket_regex"], "basic_tasks/lift2/select_a_drink")

    def rewrite(text):
        for pattern, replacement in rule["substitutions"]:
            text = re.sub(pattern, replacement, text)
        assert not any(re.search(p, text) for p in rule["must_not_remain"])
        return text

    cases = {
        "push the left door of the container to close with the right gripper":
            "push the left door of the container to close with the gripper",
        "Fold the right side of the paper with the right gripper while holding the paper with the left gripper.":
            "Fold the right side of the paper with the gripper while holding the paper with the gripper.",
        "Close the rice cooker lid with both grippers.": "Close the rice cooker lid with the gripper.",
        "grasp the kettle on the table with the gripper in the right arm": "grasp the kettle on the table with the gripper",
        "place the carrot in the microwave with the tongs in the left arm": "place the carrot in the microwave with the tongs",
        "grasp the paintbrush using the two fingers of the right gripper": "grasp the paintbrush using the two fingers of the gripper",
        "Pick up the small hand brush with the gripper.": "Pick up the small hand brush with the gripper.",
    }
    for text, want in cases.items():
        assert rewrite(text) == want


def test_concat_crossing_full_then_subset(tmp_path, parent):
    from touchwam.data.registry import build_dataset
    from touchwam.data.snapshot.store import Snapshot
    from touchwam.data.utils.lerobotv3 import DataContractError

    d = _derive_module()
    full = tmp_path / "full"
    body = d.derive(parent["snap"], None, full, log=lambda m: None, concat_crossing=4, workers=2,
                    text_rules=_rules(tmp_path / "r.json"))
    assert body["sources"]["rwrl"]["selection"]["type"] == "all"
    assert body["sources"]["rwrl"]["prompt_concat"]["max_min_overlap_frames"] == 4
    snap = Snapshot(full)
    assert "Grab. Push." in snap.text_list and "pick" not in snap.text_list
    lab = snap.source("rwrl").bucket_labels("sub_a").get(0)
    assert len(lab.cat_keys) == 1 and snap.text(int(lab.cat_texts[0])) == "Grab. Push."
    assert len(snap.source("rwrl").bucket_labels("sub_a").get(1).cat_keys) == 0
    assert json.loads((full / "DERIVE.json").read_text())["list"] is None
    _parent_cache(full / "text_cache", snap, seed=2)  # stands in for build_text_cache.py --reuse

    sub = tmp_path / "sub"
    d.derive(full, _write_list(tmp_path / "l.jsonl", ["r0"]), sub, log=lambda m: None)
    derived = Snapshot(sub)
    assert (sub / "text_cache/meta.json").is_file() and "Grab. Push." in derived.text_list
    concat = {"type": "hierarchical_v1", "crossing_mode": "concat", "crossing": {"task": 0.0, "concat": 1.0},
              "inside": {"task": 0.0, "subtask": 1.0}}
    cfg = _source_cfg(parent["raw"], parent["side"], snapshot_dir=str(sub), text_cache_dir=str(sub / "text_cache"),
                      prompt_policy=concat)
    ds = build_dataset(cfg)
    prompts = [ds[i]["prompt"] for i in range(len(ds))]
    # windows [s, s+33) of episode 0 (legal [10, 110)) cross frame 60 for s in 28..59
    assert prompts.count("Grab. Push.") == 32 and set(prompts) == {"grab", "push", "Grab. Push."}
    cfg["prompt_policy"] = dict(concat, min_overlap_frames=5)
    with pytest.raises(DataContractError, match="min_overlap_frames=5"):
        build_dataset(cfg)
    with pytest.raises(SystemExit, match="concat-crossing"):
        d.derive(full, None, tmp_path / "again", log=lambda m: None, text_rules=_rules(tmp_path / "r2.json"))
