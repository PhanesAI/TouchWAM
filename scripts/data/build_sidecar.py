#!/usr/bin/env python3
"""Build the sidecar of one published annotation version (CPU, read-only on inputs).

    python scripts/data/build_sidecar.py \
        ./data/datasets \
        ./data/sidecars/RW-RL/<version>

    # a delivery without a raw root in BINDING.json, media paths from another mount
    python scripts/data/build_sidecar.py ./data/datasets <out> \
        --raw-root /path/to/dataset/lerobot_v3 \
        --path-map /path/to/original_raw=/path/to/local_raw

    # annotations made on v2.1 files, bound to the eef-v3 conversion (renumbered episodes)
    python scripts/data/build_sidecar.py ./data/datasets <out> \
        --raw-root <eef-v3 root>/three_cameras-or-version-root \
        --bucket-map 're:^(tasks|partial_views)/=' --source-episode-column source.episode_index

The annotation directory must contain BINDING.json and its delivery (portable annotation,
seven_file_episode_v1 or manifest_record_v1; detected unless ``--delivery-format`` is given).  The
raw version may be LeRobot v3 or v2.x.  See touchwam/data/snapshot/sidecar.py.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from touchwam.data.snapshot.sidecar import DELIVERY_READERS, build_sidecar  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotation_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--media-report", action="append", default=[],
                    help="JSON list of episodes whose media cannot be decoded (status media_unreadable)")
    ap.add_argument("--raw-root", help="raw version root (overrides BINDING.json)")
    ap.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW",
                    help="rewrite absolute record media paths starting with OLD (repeatable)")
    ap.add_argument("--bucket-map", action="append", default=[], metavar="OLD=NEW",
                    help="converted bucket name -> bucket name of the annotated v2 media (prefix, or re:PATTERN=REPL)")
    ap.add_argument("--source-episode-column",
                    help="data column holding the annotated source episode of each converted episode "
                         "(e.g. source.episode_index for eef conversions)")
    ap.add_argument("--numeric-qc", choices=["required", "not_applicable"], default="required",
                    help="not_applicable: human video, a passing QC without numeric motion checks is ok")
    ap.add_argument("--record-map", help="jsonl binding records to raw episodes and frames (native conversions)")
    ap.add_argument("--allow-unmatched", action="store_true",
                    help="records without a raw episode in this raw version are counted, not fatal")
    ap.add_argument("--delivery-format", choices=sorted(DELIVERY_READERS))
    ap.add_argument("--partial-records", choices=["allow", "mismatch"],
                    help="records covering part of an episode: keep as a clip, or mark alignment_mismatch "
                         "(default: allow for manifest_record_v1, mismatch otherwise)")
    a = ap.parse_args()
    partial = None if a.partial_records is None else a.partial_records == "allow"
    build_sidecar(Path(a.annotation_dir), Path(a.out_dir), media_reports=a.media_report, raw_root=a.raw_root,
                  path_map=a.path_map, delivery_format=a.delivery_format, partial_records=partial,
                  bucket_map=a.bucket_map, source_episode_column=a.source_episode_column,
                  allow_unmatched=a.allow_unmatched, record_map=a.record_map, numeric_qc=a.numeric_qc,
                  log=lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True))


if __name__ == "__main__":
    main()
