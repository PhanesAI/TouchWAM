#!/usr/bin/env python3
"""Decode exact saved futures after evaluation, without loading the full model."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from touchwam.serving.prediction_visualization import CheckpointVideoDecoder, render_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="One records.h5 or capture root")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-chunks", type=int, default=0, help="0 renders all chunks; positive evenly samples")
    args = parser.parse_args()
    paths = [args.records] if args.records.is_file() else sorted(args.records.rglob("records.h5"))
    if not paths:
        parser.error("No sealed records.h5 found; flush or finish recording first")
    if args.max_chunks < 0:
        parser.error("--max-chunks must be nonnegative")
    decoder = CheckpointVideoDecoder(args.checkpoint_dir, args.device)
    for path in paths:
        print(json.dumps(render_recording(path, decoder, max_chunks=args.max_chunks)), flush=True)


if __name__ == "__main__":
    main()
