"""Derive a snapshot from a parent snapshot and an episode list (see scripts/data/derive_snapshot.py)."""
from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import time
from pathlib import Path

from touchwam.data.snapshot.sidecar import sha256_file


# --------------------------------------------------------------------------- list


def read_list(path: Path):
    by_ds = collections.defaultdict(list)
    rows = 0
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not isinstance(r, dict) or not r.get("dataset") or not r.get("source_id"):
                raise SystemExit(f"{path}:{n}: expected {{\"dataset\", \"source_id\"}}, got {line[:200]}")
            by_ds[str(r["dataset"])].append(str(r["source_id"]))
            rows += 1
    return by_ds, rows


def sidecar_index(source_meta: dict):
    """(dataset name, fps per bucket, DataFrame record_id -> bucket, episode_index, status) of a source's sidecar."""
    import pandas as pd

    side = Path(source_meta["sidecar"]["path"])
    if sha256_file(side / "SIDECAR.json") != source_meta["sidecar"]["sidecar_sha256"]:
        raise SystemExit(f"{side}/SIDECAR.json changed since the parent snapshot was built")
    meta = json.loads((side / "SIDECAR.json").read_text())
    if sha256_file(side / "episodes.parquet") != meta["tables"]["episodes.parquet"]:
        raise SystemExit(f"{side}/episodes.parquet sha256 differs from its SIDECAR.json")
    eps = pd.read_parquet(side / "episodes.parquet", columns=["bucket", "episode_index", "record_id", "status"])
    eps = eps[eps.record_id.notna()]
    if eps.record_id.duplicated().any():
        raise SystemExit(f"{side}: record_id is not unique; a list cannot address episodes by it")
    fps = {b: float(v["fps"]) for b, v in meta["raw"]["buckets"].items()}
    return meta["dataset"], fps, eps.set_index("record_id")


# --------------------------------------------------------------------------- per source


def derive_source(parent: Path, name: str, meta: dict, ids, fps: dict, side, keep_all: bool):
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = parent / "sources" / name
    eps = pq.read_table(d / "episodes.parquet")
    lab = pq.read_table(d / "labels.parquet")
    e_b = eps.column("bucket").to_numpy(zero_copy_only=False)
    e_i = eps.column("episode_index").to_numpy()
    present = set(zip(e_b.tolist(), e_i.tolist()))
    report = {"list_ids": len(ids), "unique_ids": len(set(ids)), "skipped": {}, "skipped_examples": {}}
    if keep_all:
        wanted = present
        report["kept_whole"] = True
    else:
        uniq = sorted(set(ids))
        known = side.index.intersection(pd.Index(uniq))
        missing = sorted(set(uniq) - set(known))
        if missing:
            report["skipped"]["not_in_sidecar"] = len(missing)
            report["skipped_examples"]["not_in_sidecar"] = missing[:5]
        sel = side.loc[known]
        keys = list(zip(sel.bucket.astype(str).tolist(), sel.episode_index.astype(int).tolist()))
        in_snap = np.asarray([k in present for k in keys], dtype=bool)
        buckets = set(meta["buckets"])
        for rid, (b, _), ok, status in zip(sel.index, keys, in_snap, sel.status):
            if ok:
                continue
            reason = (f"status_{status}" if status != "ok" else
                      "bucket_not_in_parent" if b not in buckets else "no_legal_window")
            report["skipped"][reason] = report["skipped"].get(reason, 0) + 1
            report["skipped_examples"].setdefault(reason, [])
            if len(report["skipped_examples"][reason]) < 5:
                report["skipped_examples"][reason].append(rid)
        wanted = {k for k, ok in zip(keys, in_snap) if ok}
    keep_e = np.asarray([(b, int(i)) in wanted for b, i in zip(e_b, e_i)], dtype=bool)
    eps = eps.filter(pa.array(keep_e))
    l_b = lab.column("bucket").to_numpy(zero_copy_only=False)
    l_i = lab.column("episode_index").to_numpy()
    keep_l = np.asarray([(b, int(i)) in wanted for b, i in zip(l_b, l_i)], dtype=bool)
    lab = lab.filter(pa.array(keep_l))
    report["episodes"] = int(len(wanted))
    report["spans"] = int(eps.num_rows)

    # windows / legal hours per bucket, from the stored spans and the bucket's reader config
    b = eps.column("bucket").to_numpy(zero_copy_only=False)
    span = eps.column("_valid_end").to_numpy() - eps.column("_valid_start").to_numpy()
    kept_buckets = [x for x in meta["buckets"] if x in set(b.tolist())]
    cfgs = meta.get("bucket_reader_config") or {}
    windows, frames_h = 0, 0.0
    for bucket in kept_buckets:
        cfg = cfgs.get(bucket, meta["reader_config"])
        m = b == bucket
        n = span[m]
        min_len, stride = int(cfg["min_window_len"]), int(cfg["window_stride"])
        windows += int(np.where(n >= min_len, (n - min_len) // stride + 1, 0).sum())
        frames_h += float(n.sum()) / fps[bucket] / 3600
    report["windows"] = windows
    report["legal_hours"] = round(frames_h, 4)

    new_meta = dict(meta)
    new_meta["buckets"] = kept_buckets
    for key in ("bucket_info_sha256", "bucket_excluded_episodes_sha256", "bucket_reader_config"):
        if key in meta:
            new_meta[key] = {k: v for k, v in meta[key].items() if k in set(kept_buckets)}
    new_meta.update(episodes=report["episodes"], spans=report["spans"], legal_hours=report["legal_hours"],
                    windows=windows, parent_selection=meta.get("selection"),
                    parent_counts={k: meta.get(k) for k in ("episodes", "spans", "legal_hours", "windows")})
    return dict(meta=new_meta, episodes=eps, labels=lab, report=report)


def remap_labels(lab, remap):
    """Rewrite task_text_id / seg_text from parent text ids to derived text ids."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    task = lab.column("task_text_id").to_numpy()
    task = np.where(task >= 0, remap[np.maximum(task, 0)], -1)
    seg = lab.column("seg_text").combine_chunks()
    lengths = pc.list_value_length(seg).to_numpy(zero_copy_only=False).astype(np.int64)
    flat = pc.list_flatten(seg).to_numpy(zero_copy_only=False).astype(np.int64)
    if (remap[flat] < 0).any() or (task[lab.column("task_text_id").to_numpy() >= 0] < 0).any():
        raise RuntimeError("a kept label references a text missing from the derived table")
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    seg_new = pa.ListArray.from_arrays(pa.array(offsets), pa.array(remap[flat], pa.int64()))
    lab = lab.set_column(lab.schema.get_field_index("task_text_id"), "task_text_id", pa.array(task, pa.int64()))
    lab = lab.set_column(lab.schema.get_field_index("seg_text"), "seg_text", seg_new)
    if "cat_text" in lab.column_names:
        cat = lab.column("cat_text").combine_chunks()
        cflat = pc.list_flatten(cat).to_numpy(zero_copy_only=False).astype(np.int64)
        if (remap[cflat] < 0).any():
            raise RuntimeError("a concatenated text is missing from the derived table")
        clen = pc.list_value_length(cat).to_numpy(zero_copy_only=False).astype(np.int64)
        coff = np.concatenate([[0], np.cumsum(clen)]).astype(np.int32)
        lab = lab.set_column(lab.schema.get_field_index("cat_text"), "cat_text",
                             pa.ListArray.from_arrays(pa.array(coff), pa.array(remap[cflat], pa.int64())))
    return lab


def used_text_ids(lab):
    import numpy as np
    import pyarrow.compute as pc

    task = lab.column("task_text_id").to_numpy()
    flat = pc.list_flatten(lab.column("seg_text").combine_chunks()).to_numpy(zero_copy_only=False)
    parts = [task[task >= 0], flat]
    if "cat_text" in lab.column_names:
        parts.append(pc.list_flatten(lab.column("cat_text").combine_chunks()).to_numpy(zero_copy_only=False))
    return np.unique(np.concatenate(parts).astype(np.int64))


# --------------------------------------------------------------------------- text rules

TEXT_RULES_SCHEMA = "touchwam_text_rules_v1"
_RULE_KEYS = {"name", "source", "bucket_regex", "substitutions", "must_not_remain"}


def load_text_rules(path: Path) -> dict:
    """Rules that rewrite the label texts of some buckets (regular-expression substitutions, in order)."""
    spec = json.loads(Path(path).read_text())
    if spec.get("schema") != TEXT_RULES_SCHEMA or not spec.get("rules"):
        raise SystemExit(f"{path}: expected a {TEXT_RULES_SCHEMA} file with rules")
    for rule in spec["rules"]:
        if set(rule) - _RULE_KEYS or not {"name", "source", "bucket_regex", "substitutions"} <= set(rule):
            raise SystemExit(f"{path}: rule keys must be within {sorted(_RULE_KEYS)}, got {sorted(rule)}")
        try:
            re.compile(rule["bucket_regex"])
            for pattern, replacement in rule["substitutions"]:
                re.compile(pattern).sub(replacement, "")
            for pattern in rule.get("must_not_remain", []):
                re.compile(pattern)
        except (re.error, ValueError, TypeError) as e:
            raise SystemExit(f"{path}: rule {rule['name']!r} is not valid: {e}") from None
    return dict(spec, sha256=sha256_file(path), path=str(path))


class TextPool:
    """Parent texts plus new ones: id ``< len(parent)`` is a parent text, others ``len(parent) + k``."""

    def __init__(self, parent):
        self.parent, self.extra, self._extra_id = parent, [], {}

    def text(self, i: int) -> str:
        return self.parent.text(i) if i < len(self.parent) else self.extra[i - len(self.parent)]

    def id_of(self, text: str) -> int:
        try:
            return self.parent.index_of(text)
        except KeyError:
            if text not in self._extra_id:
                self._extra_id[text] = len(self.parent) + len(self.extra)
                self.extra.append(text)
            return self._extra_id[text]


def apply_text_rules(parent, sources: dict, spec: dict, log=print, pool: "TextPool | None" = None):
    """Rewrite the texts of the buckets each rule names; labels keep parent ids where a text is unchanged.

    A rewritten text that the parent table already holds reuses that row; any other becomes a new
    text with id ``len(parent) + k``.  Texts are shared between buckets, so the change is made per
    label row, never in the table: a bucket no rule names keeps its texts.  Returns the new texts and
    a report per rule.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    pool = pool or TextPool(parent)
    reports = []
    text_of, target = pool.text, pool.id_of

    known = set(sources)
    for rule in spec["rules"]:
        name = rule["source"]
        report = dict(rule=rule["name"], source=name, episodes=0, texts=0, changed=0, examples=[])
        reports.append(report)
        if name not in known:
            report["note"] = "source not in the derived snapshot"
            continue
        lab = sources[name]["labels"]
        bucket = re.compile(rule["bucket_regex"])
        subs = [(re.compile(p), r) for p, r in rule["substitutions"]]
        forbid = [re.compile(p) for p in rule.get("must_not_remain", [])]
        names = lab.column("bucket").to_pylist()
        hit = {b: bool(bucket.search(b)) for b in set(names)}
        rows = np.fromiter((hit[b] for b in names), dtype=bool, count=len(names))
        report["buckets"] = sorted(b for b, v in hit.items() if v)
        if not rows.any():
            continue
        task = lab.column("task_text_id").to_numpy(zero_copy_only=False).astype(np.int64).copy()
        seg = lab.column("seg_text").combine_chunks()
        lengths = pc.list_value_length(seg).to_numpy(zero_copy_only=False).astype(np.int64)
        flat = pc.list_flatten(seg).to_numpy(zero_copy_only=False).astype(np.int64).copy()
        flat_rows = np.repeat(rows, lengths)
        task_rows = rows & (task >= 0)
        ids = np.unique(np.concatenate([task[task_rows], flat[flat_rows]]))
        local = np.arange(int(ids.max()) + 1, dtype=np.int64) if len(ids) else np.zeros(0, dtype=np.int64)
        left = []
        for i in ids:
            old = text_of(int(i))
            new = old
            for pattern, replacement in subs:
                new = pattern.sub(replacement, new)
            new = re.sub(r" {2,}", " ", new).strip()
            if not new:
                raise SystemExit(f"text rule {rule['name']!r} empties the text {old!r}")
            if any(p.search(new) for p in forbid):
                left.append(new)
            if new != old:
                local[i] = target(new)
                report["changed"] += 1
                if len(report["examples"]) < 5:
                    report["examples"].append([old, new])
        if left:
            raise SystemExit(f"text rule {rule['name']!r} leaves {len(left)} text(s) with wording it must remove, "
                             f"e.g. {left[:3]}")
        task[task_rows] = local[task[task_rows]]
        flat[flat_rows] = local[flat[flat_rows]]
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        lab = lab.set_column(lab.schema.get_field_index("task_text_id"), "task_text_id", pa.array(task, pa.int64()))
        lab = lab.set_column(lab.schema.get_field_index("seg_text"), "seg_text",
                             pa.ListArray.from_arrays(pa.array(offsets), pa.array(flat, pa.int64())))
        sources[name]["labels"] = lab
        report.update(episodes=int(rows.sum()), texts=int(len(ids)))
        log(f"text rule {rule['name']}: {report['episodes']} episodes in {len(report['buckets'])} bucket(s), "
            f"{report['changed']} of {report['texts']} texts rewritten")
    return pool.extra, reports


# --------------------------------------------------------------------------- crossing concatenations

_CAT: dict = {}


def _concat_rows(bounds):
    """Concat keys and segment sets of label rows [a, b): every crossing window, every threshold."""
    import numpy as np

    from touchwam.data.snapshot.prompt_policy import _KEY_BITS

    st = _CAT
    a, b = bounds
    out = []
    max_m = st["max_m"]
    for r in range(a, b):
        o0, o1 = st["seg_off"][r], st["seg_off"][r + 1]
        if o1 - o0 < 2:
            out.append(None)
            continue
        s, e = st["seg_start"][o0:o1], st["seg_end"][o0:o1]
        nf, ml, ws = st["cfg"][st["bucket"][r]]
        starts, ends = [], []
        for vs, ve in st["spans"].get((st["bucket"][r], int(st["episode"][r])), ()):
            n = (ve - vs - ml) // ws + 1 if ve - vs >= ml else 0
            if n > 0:
                x = vs + ws * np.arange(n, dtype=np.int64)
                starts.append(x)
                ends.append(np.minimum(x + nf, ve))
        if not starts:
            out.append(None)
            continue
        starts, ends = np.concatenate(starts), np.concatenate(ends)
        ov = np.minimum(e[None, :], ends[:, None]) - np.maximum(s[None, :], starts[:, None])
        multi = (ov > 0).sum(1) >= 2
        if not multi.any():
            out.append(None)
            continue
        ov = ov[multi]
        thin = ov[(ov > 0) & (ov < max_m)]
        keys = set()
        idx = np.arange(ov.shape[1], dtype=np.int64)
        for m in sorted({1} | {int(v) + 1 for v in np.unique(thin)} - {max_m + 1} if max_m > 1 else {1}):
            k = ov >= m
            k = k[k.sum(1) >= 2]
            if not len(k):
                continue
            first = np.argmax(k, axis=1)
            shift = idx[None, :] - first[:, None]
            if (k & (shift >= _KEY_BITS)).any():
                raise ValueError("a window overlaps more segments than a concat key can hold")
            mask = np.where(k, np.left_shift(1, np.clip(shift, 0, _KEY_BITS - 1)), 0).sum(1)
            keys.update(((first.astype(np.int64) << _KEY_BITS) | mask).tolist())
        keys = sorted(keys)
        sets = []
        for key in keys:
            first, mask = key >> _KEY_BITS, key & ((1 << _KEY_BITS) - 1)
            sets.append(tuple(int(st["seg_text"][o0 + first + j]) for j in range(_KEY_BITS) if mask >> j & 1))
        out.append((keys, sets))
    return a, out


def add_concat_texts(name: str, src: dict, pool: "TextPool", max_m: int, workers: int = 32, log=print):
    """labels.parquet gains cat_key / cat_text: the concatenation of every segment set a crossing window
    counts under ``min_overlap_frames`` 0 .. ``max_m`` (see prompt_policy crossing_mode concat)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    from touchwam.data.snapshot.prompt_policy import CONCAT_JOIN, join_texts

    t0 = time.time()
    lab, eps, meta = src["labels"], src["episodes"], src["meta"]
    for col in ("cat_key", "cat_text"):
        if col in lab.column_names:
            lab = lab.drop_columns([col])
    spans = collections.defaultdict(list)
    for b, e, vs, ve in zip(eps.column("bucket").to_pylist(), eps.column("episode_index").to_pylist(),
                            eps.column("_valid_start").to_pylist(), eps.column("_valid_end").to_pylist()):
        spans[(b, int(e))].append((int(vs), int(ve)))
    cfgs = meta.get("bucket_reader_config") or {}
    buckets = lab.column("bucket").to_pylist()
    cfg = {}
    for b in set(buckets):
        c = cfgs.get(b, meta["reader_config"])
        cfg[b] = (int(c["num_frames"]), int(c["min_window_len"]), int(c["window_stride"]))
    seg = lab.column("seg_start").combine_chunks()
    order_ok = True
    seg_start = seg.values.to_numpy().astype(np.int64)
    seg_end = lab.column("seg_end").combine_chunks().values.to_numpy().astype(np.int64)
    seg_off = seg.offsets.to_numpy().astype(np.int64)
    for r in range(len(buckets)):  # segments sorted by start (the policy and the keys rely on it)
        x = seg_start[seg_off[r]:seg_off[r + 1]]
        if len(x) > 1 and (np.diff(x) < 0).any():
            order_ok = False
            break
    if not order_ok:
        raise SystemExit(f"{name}: label segments are not sorted by start frame")
    _CAT.update(max_m=int(max_m), seg_off=seg_off, seg_start=seg_start, seg_end=seg_end,
                seg_text=lab.column("seg_text").combine_chunks().values.to_numpy().astype(np.int64),
                bucket=buckets, episode=lab.column("episode_index").to_numpy(), spans=spans, cfg=cfg)
    n = len(buckets)
    step = max(1, n // (workers * 8) + 1)
    chunks = [(a, min(n, a + step)) for a in range(0, n, step)]
    results = [None] * n
    try:
        with mp.get_context("fork").Pool(min(workers, os.cpu_count() or 1)) as worker_pool:
            for a, out in worker_pool.imap_unordered(_concat_rows, chunks):
                results[a:a + len(out)] = out
    finally:
        _CAT.clear()
    joined, keys_col, texts_col = {}, [], []
    episodes = 0
    for res in results:
        if res is None:
            keys_col.append([])
            texts_col.append([])
            continue
        episodes += 1
        ks, sets = res
        ids = []
        for t in sets:
            if t not in joined:
                joined[t] = pool.id_of(join_texts([pool.text(i) for i in t]))
            ids.append(joined[t])
        keys_col.append(ks)
        texts_col.append(ids)
    lab = lab.append_column("cat_key", pa.array(keys_col, pa.list_(pa.int64())))
    lab = lab.append_column("cat_text", pa.array(texts_col, pa.list_(pa.int64())))
    src["labels"] = lab
    entries = int(pc.sum(pc.list_value_length(lab.column("cat_key"))).as_py() or 0)
    report = {"join": CONCAT_JOIN, "max_min_overlap_frames": int(max_m), "episodes": episodes,
              "entries": entries, "segment_sets": len(joined), "seconds": round(time.time() - t0, 1)}
    src["meta"] = dict(meta, prompt_concat=report)
    log(f"{name}: concatenations for {episodes} episodes, {len(joined)} segment sets, {entries} entries "
        f"({report['seconds']}s)")
    return report


# --------------------------------------------------------------------------- text cache copy

_COPY: dict = {}


def _copy_shard(args):
    import numpy as np
    import torch  # noqa: F401  (bf16 view of cache rows)

    from touchwam.data.utils import encode_cache as ec

    shard, count, start, end = args
    st = _COPY
    out = Path(st["out"])
    name = ec.shard_name(shard, count)
    part = out / (name + ".partial")
    with part.open("wb") as sink:
        for k in range(start, end):
            p, n = int(st["pidx"][k]), int(st["lens"][k])
            if int(st["parent_lens"][p]) != n:
                raise ValueError(f"parent cache row {p} has {st['parent_lens'][p]} tokens, expected {n}")
            sink.write(np.ascontiguousarray(st["rows"].row(p, prefix=n).view(torch.int16).numpy()).tobytes())
    part.replace(out / name)
    ec.write_shard_record(out, shard, count, start, end, out / name, extra=st["record_extra"])
    return shard


def copy_text_cache(parent_snapshot, parent_cache: Path, derived_snapshot, out: Path, shards: int, log=print,
                    parent_ids=None):
    import numpy as np

    from touchwam.data.utils import encode_cache as ec

    pmeta = ec.load_verified_meta(parent_cache, "text")
    ec.check_signature(pmeta, parent_snapshot.text_signature(), "text")
    if pmeta.get("layout") != ec.LAYOUT_PACKED:
        raise SystemExit(f"{parent_cache}: copy needs a packed cache, got layout {pmeta.get('layout')!r}")
    parent_lens = np.load(parent_cache / "seq_lens.npy")
    if len(parent_lens) != len(parent_snapshot):
        raise SystemExit(f"{parent_cache}: {len(parent_lens)} rows for {len(parent_snapshot)} parent texts")
    texts = derived_snapshot.text_list
    if parent_ids is None:
        pidx = np.asarray([parent_snapshot.index_of(t) for t in texts], dtype=np.int64)
    else:  # derived text i is parent text parent_ids[i] (derive() builds the table that way)
        pidx = np.asarray(parent_ids, dtype=np.int64)
        probe = np.unique(np.linspace(0, len(texts) - 1, min(len(texts), 1000)).astype(np.int64)) if len(texts) else []
        if len(pidx) != len(texts) or any(parent_snapshot.text(pidx[i]) != texts[i] for i in probe):
            raise RuntimeError("parent_ids do not map the derived text table onto the parent table")
    lens = parent_lens[pidx].astype(np.int32)
    sig = derived_snapshot.text_signature()
    tmp = Path(str(out) + ".partial")
    if out.exists() or tmp.exists():
        raise SystemExit(f"{out} (or .partial) exists")
    tmp.mkdir(parents=True)
    max_tokens = int(lens.max()) if len(lens) else 0
    dim = int(pmeta["row_shape"][-1])
    _COPY.update(out=str(tmp), pidx=pidx, lens=lens, parent_lens=parent_lens,
                 rows=ec._ShardedRows(parent_cache, pmeta, row_tokens=parent_lens),
                 record_extra={"signature_sha256": ec.digest(sig), "encoder_fingerprint": pmeta["encoder_fingerprint"],
                               "tokenizer_sha256": pmeta.get("tokenizer_sha256"), "row_shape": [max_tokens, dim],
                               "num_rows": len(texts), "layout": ec.LAYOUT_PACKED,
                               "encode_batch": pmeta.get("batch"), "vae_encode_options": {},
                               "reused_rows": None, "reused_from": pmeta["manifest_sha256"]})
    jobs = [(i, shards, *ec.shard_bounds(len(texts), i, shards)) for i in range(shards)]
    t0 = time.time()
    try:
        with mp.get_context("fork").Pool(min(shards, os.cpu_count() or 1)) as pool:
            for s in pool.imap_unordered(_copy_shard, jobs):
                log(f"text cache shard {s} copied ({time.time() - t0:.0f}s)")
    finally:
        _COPY.clear()
    (tmp / "prompts.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2) + "\n")
    np.save(tmp / "seq_lens.npy", lens)
    meta = ec.finalize_meta(
        tmp, kind="text", signature=sig, num_rows=len(texts), row_shape=[max_tokens, dim], count=shards,
        side_files={n: ec.sha256_file(tmp / n) for n in ("prompts.json", "seq_lens.npy")},
        layout=ec.LAYOUT_PACKED, row_tokens=lens,
        extra={"built_by": "scripts/data/derive_snapshot.py (rows copied from the parent cache, no encoding)",
               "batch": pmeta.get("batch"), "padding": pmeta.get("padding"),
               "copied_from": {"cache": str(parent_cache), "manifest_sha256": pmeta["manifest_sha256"],
                               "snapshot_id": parent_snapshot.snapshot_id},
               "reused_rows": len(texts), "reused_from": [pmeta["manifest_sha256"]]})
    os.replace(tmp, out)
    stamp = ec.verify_cache(out)
    log(f"text cache: {len(texts)} rows copied, manifest {meta['manifest_sha256'][:16]}, verified on {stamp['host']}")
    return meta


# --------------------------------------------------------------------------- main


def derive(parent_dir: Path, list_path: Path, out: Path, *, keep_unlisted=False, require_all=False,
           parent_cache: Path | None = None, cache_shards: int = 8, log=print, code: dict | None = None,
           copy_cache: bool = True, text_rules: Path | None = None, concat_crossing: int | None = None,
           workers: int = 32):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from touchwam.data.snapshot.store import SCHEMA, Snapshot
    from touchwam.data.utils.encode_cache import digest

    if out.exists() or Path(str(out) + ".partial").exists():
        raise SystemExit(f"{out} (or .partial) exists; snapshots are immutable, choose a new name")
    rules_spec = load_text_rules(text_rules) if text_rules else None
    parent = Snapshot(parent_dir)
    pm = parent.meta
    if list_path is None:  # every episode of every parent source
        by_ds, rows, list_sha, keep_unlisted = {}, 0, None, True
        log("no list: every parent episode is kept")
    else:
        by_ds, rows = read_list(list_path)
        list_sha = sha256_file(list_path)
        log(f"list {list_path}: {rows} rows, datasets {dict((k, len(v)) for k, v in by_ds.items())}")

    sources = {}
    dataset_of = {}
    for name, smeta in pm["sources"].items():
        ds, fps, side = sidecar_index(smeta)
        dataset_of[name] = ds
        listed = ds in by_ds
        if not listed and not keep_unlisted:
            log(f"{name} ({ds}): not in the list, dropped")
            continue
        r = derive_source(parent_dir, name, smeta, by_ds.get(ds, []), fps, side, keep_all=not listed)
        log(f"{name} ({ds}): {r['report']['episodes']} episodes, {r['report']['legal_hours']} h, "
            f"{r['report']['windows']} windows, skipped {r['report']['skipped']}")
        sources[name] = r
    unknown = sorted(set(by_ds) - set(dataset_of.values()))
    if unknown:
        raise SystemExit(f"list datasets {unknown} are not in parent {parent.snapshot_id} "
                         f"(has {sorted(dataset_of.values())})")
    skipped = {n: r["report"]["skipped"] for n, r in sources.items() if r["report"]["skipped"]}
    if require_all and skipped:
        raise SystemExit(f"--require-all: list ids without a legal episode in the parent: {skipped}")
    empty = [n for n, r in sources.items() if r["report"]["episodes"] == 0]
    for n in empty:
        log(f"{n}: no selected episode in the parent, dropped")
        del sources[n]
    if not sources:
        raise SystemExit("nothing selected")

    # derived text table = texts the kept labels reference (after the text rules, if any)
    pool = TextPool(parent)
    rules_report = apply_text_rules(parent, sources, rules_spec, log, pool)[1] if rules_spec else None
    concat_report = None
    if concat_crossing is not None:
        concat_report = {n: add_concat_texts(n, r, pool, concat_crossing, workers, log) for n, r in sources.items()}
    elif rules_spec and any("cat_key" in r["labels"].column_names for r in sources.values()):
        raise SystemExit("the parent holds crossing concatenations; with --text-rules rebuild them (--concat-crossing)")
    extra = pool.extra
    used = np.unique(np.concatenate([used_text_ids(r["labels"]) for r in sources.values()]))
    texts = [parent.text(i) if i < len(parent) else extra[i - len(parent)] for i in used]
    new_texts = int((used >= len(parent)).sum())
    if new_texts:
        # Readers find a text by binary search: keep the table sorted with the new texts merged in.
        order = sorted(range(len(texts)), key=texts.__getitem__)
        used, texts = used[order], [texts[k] for k in order]
    if any(a >= b for a, b in zip(texts, texts[1:])):
        raise RuntimeError("derived text table is not strictly sorted")
    remap = np.full(len(parent) + len(extra), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))

    tmp = Path(str(out) + ".partial")
    tmp.mkdir(parents=True)
    with pa.OSFile(str(tmp / "texts.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, pa.schema([("text", pa.string())])) as writer:
            writer.write_table(pa.table({"text": pa.array(texts, pa.string())}))
    metas, reports = {}, {}
    for name, r in sources.items():
        d = tmp / "sources" / name
        d.mkdir(parents=True)
        pq.write_table(r["episodes"], d / "episodes.parquet", compression="zstd")
        pq.write_table(remap_labels(r["labels"], remap), d / "labels.parquet", compression="zstd")
        src = parent_dir / "sources" / name
        for f in ("stats.json", "normalization_stats.json", "normalization_stats.npy"):
            if (src / f).is_file():
                shutil.copy2(src / f, d / f)
        parent_report = json.loads((src / "REPORT.json").read_text()) if (src / "REPORT.json").is_file() else None
        reports[name] = {"dataset": dataset_of[name], **r["report"]}
        (d / "REPORT.json").write_text(json.dumps({"derived": reports[name], "parent": parent_report},
                                                  indent=1, ensure_ascii=False) + "\n")
        selection = ({"type": "episode_list", "list": str(list_path), "list_sha256": list_sha,
                      "parent_snapshot_id": parent.snapshot_id, "listed": dataset_of[name] in by_ds}
                     if list_path is not None else {"type": "all", "parent_snapshot_id": parent.snapshot_id})
        metas[name] = dict(r["meta"], selection=selection)
    dropped = sorted(set(pm["sources"]) - set(metas))
    derive_meta = {
        "parent": {"snapshot_id": parent.snapshot_id, "path": str(parent_dir)},
        "list": ({"path": str(list_path), "sha256": list_sha, "rows": rows,
                  "datasets": {k: len(v) for k, v in by_ds.items()}} if list_path is not None else None),
        "rules": {"duplicates": "count once", "unmatched_ids": "fatal" if require_all else "skipped and reported",
                  "unlisted_sources": "kept whole" if keep_unlisted else "dropped",
                  "statistics": "copied from the parent (full legal population)",
                  "text_cache": ("rows copied from the parent cache" if not new_texts else
                                 f"{new_texts} texts are not in the parent cache: build with "
                                 "scripts/precompute/build_text_cache.py --reuse <parent cache>")},
        "sources": reports, "dropped_sources": dropped,
    }
    if rules_spec:
        derive_meta["text_rules"] = {"spec": {k: rules_spec[k] for k in rules_spec if k not in ("sha256", "path")},
                                     "path": rules_spec["path"], "sha256": rules_spec["sha256"],
                                     "report": rules_report, "new_texts": new_texts}
    if concat_report is not None:
        derive_meta["concat_crossing"] = {"sources": concat_report, "new_texts": new_texts}
    (tmp / "DERIVE.json").write_text(json.dumps(derive_meta, indent=1, ensure_ascii=False) + "\n")
    files = {str(p.relative_to(tmp)): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    body = {"schema": SCHEMA, "name": out.name, "created_unix": time.time(),
            **{k: pm[k] for k in ("experiment", "overrides", "seed") if k in pm},
            "code": code, "derived_from": derive_meta["parent"] | {"list_sha256": list_sha},
            "sources": metas, "texts": len(texts), "texts_digest": digest(texts), "files": files}
    body["snapshot_id"] = out.name + "-" + hashlib.sha256(json.dumps(
        {"files": files, "sources": metas}, sort_keys=True).encode()).hexdigest()[:12]
    (tmp / "SNAPSHOT.json").write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    log(f"snapshot {body['snapshot_id']}: {len(texts)} texts, "
        + ", ".join(f"{n}: {m['legal_hours']:.1f} h / {m['windows']} windows" for n, m in metas.items()))

    derived = Snapshot(out)
    cache_dir = None
    if not copy_cache:
        parent_cache = None
    elif parent_cache is None and (parent_dir / "text_cache" / "meta.json").is_file():
        parent_cache = parent_dir / "text_cache"
    if parent_cache is not None and new_texts:
        # New texts need the text encoder: the cache is built afterwards, reusing the parent's rows.
        cache_dir = out / "text_cache"
        log(f"text cache: {new_texts} new texts, not copied; build {cache_dir} with "
            f"scripts/precompute/build_text_cache.py encode/finalize --reuse {parent_cache}")
    elif parent_cache is not None:
        copy_text_cache(parent, Path(parent_cache), derived, out / "text_cache", cache_shards, log=log, parent_ids=used)
        cache_dir = out / "text_cache"
    overrides = [f"dataloader.snapshot_dir={out}"]
    overrides.append(f"dataloader.text_cache_dir={cache_dir}" if cache_dir else "dataloader.text_cache_dir=null")
    overrides += [f"++dataloader.datasets.{n}.enabled=false" for n in dropped]
    overrides += [f"dataloader.datasets.{n}.weight={m['legal_hours']}" for n, m in metas.items()]
    (out / "TRAIN_OVERRIDES.txt").write_text(
        "# Hydra overrides to train on this snapshot (manual weights = selected legal hours)\n"
        + "\n".join(overrides) + "\n")
    log("overrides: " + " ".join(overrides))
    return body
