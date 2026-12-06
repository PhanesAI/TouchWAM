#!/usr/bin/env python3
"""Derive a training snapshot from a parent snapshot and an episode list (CPU, no model).

    python scripts/data/derive_snapshot.py \
        --parent ./data/datasets \
        --list ./data/episodes.jsonl \
        --out ./data/datasets [--keep-unlisted] [--require-all] [--no-text-cache] \
        [--text-rules scripts/data/text_rules/<rules>.json]

The list is jsonl with one ``{"dataset": <sidecar dataset name>, "source_id": <annotation record id>}``
per line. ``source_id`` is matched to the ``record_id`` of the sidecar each parent source was
built from, i.e. to one raw episode. The derived snapshot keeps every legal span of the
selected episodes; nothing else changes:

* rows, legal spans, labels and reader configs are the parent's, filtered to whole episodes;
* normalization statistics and checkpoint normalizer artifacts are copied unchanged
  (statistics stay those of the parent's full legal population, so checkpoints of different
  lists share one normalized coordinate system);
* the text table is the subset of parent texts the kept labels reference; the offline text
  cache is copied row by row from the parent's verified packed cache (same encoder and
  tokenizer fingerprints, no UMT5 load), so the training-side cache checks are unchanged.

``--text-rules`` rewrites the label texts of the buckets a rule names with regular-expression
substitutions (for example the arm side in captions of single-arm robots). Texts are shared
between buckets, so only the labels of the named buckets change; a rewritten text the parent
already holds reuses its row, the others are new texts. With new texts the cache cannot be
copied whole: build it with ``scripts/precompute/build_text_cache.py ... --reuse <parent cache>``
(parent rows are copied, only the new texts are encoded). ``DERIVE.json`` records the rules,
their sha256 and what each one changed.

``--concat-crossing M`` freezes, for every window that overlaps two or more subtask segments,
the time-ordered concatenation of those segments' texts (prompt_policy ``crossing_mode: concat``),
for every ``min_overlap_frames`` from 0 to M. Subsets derived from such a snapshot carry the
concatenations along (their cache rows are copied). Without ``--list`` every parent episode is
kept (a full snapshot with rewritten texts / concatenations).

Rules: duplicate ids count once; ids absent from the sidecar, or whose episode has no legal
window in the parent (failed QC, trimmed below one window, bucket not in the parent such as
RW-RL subsets without an eef version) are skipped and reported (``--require-all`` makes them
fatal); parent sources whose dataset the list does not mention are dropped (``--keep-unlisted``
keeps them whole); sources left empty are dropped. ``DERIVE.json`` records the parent, the
list sha256, per-source counts / legal hours / skip reasons; ``TRAIN_OVERRIDES.txt`` lists the
Hydra overrides to train on the result (snapshot and text cache paths, disabled sources,
weights = selected legal hours). Implementation: touchwam/data/snapshot/derive.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    from touchwam.data.snapshot.derive import derive

    spec = importlib.util.spec_from_file_location("_build_snapshot", PROJECT_ROOT / "scripts/data/build_snapshot.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--list", help="episode list (jsonl); omitted = keep every parent episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-unlisted", action="store_true", help="keep parent sources the list does not mention")
    ap.add_argument("--require-all", action="store_true", help="fail if any listed id has no legal episode")
    ap.add_argument("--parent-cache", help="parent text cache (default <parent>/text_cache when finalized)")
    ap.add_argument("--cache-shards", type=int, default=8)
    ap.add_argument("--no-text-cache", action="store_true", help="skip the text-cache copy (dry runs)")
    ap.add_argument("--text-rules", help="text rewrite rules (touchwam_text_rules_v1 json)")
    ap.add_argument("--concat-crossing", type=int, metavar="M",
                    help="freeze crossing-window concatenations for min_overlap_frames 0..M")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    derive(Path(a.parent), Path(a.list) if a.list else None, Path(a.out), keep_unlisted=a.keep_unlisted, require_all=a.require_all,
           parent_cache=Path(a.parent_cache) if a.parent_cache else None, cache_shards=a.cache_shards,
           log=bs.log, code=bs.code_identity(), copy_cache=not a.no_text_cache,
           text_rules=Path(a.text_rules) if a.text_rules else None, concat_crossing=a.concat_crossing,
           workers=a.workers)


if __name__ == "__main__":
    main()
