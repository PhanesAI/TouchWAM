#!/usr/bin/env python3
"""Encode an evaluation's prompts ahead of time, so inference needs no UMT5.

Besides the prompts given here, it takes the ``task_prompts`` of the checkpoint's
``benchmark_metadata.json``, so an exported Bench2Dex checkpoint needs none. The
empty prompt is always included, because CFG needs it. Only UMT5 is moved to
``--device``, so this also works on a card too small for the whole model. Encode
on GPU: CPU bf16 rounds differently and changes the results (``--allow-cpu``).

  python scripts/precompute/build_prompt_embeds.py --ckpt-dir <dir> \
      --prompt "<task text>"

Then serve with ``optimization.prompt_embed_file=prompt_embeds.safetensors``
(relative to the checkpoint directory). See touchwam/serving/prompt_embeds.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))


def collect_prompts(prompts, prompts_file, ckpt_dir) -> list:
    """Requested prompts, one per file line, then the benchmark's, after the empty prompt."""
    collected = list(prompts or [])
    if prompts_file:
        collected += [line.strip() for line in Path(prompts_file).read_text().splitlines() if line.strip()]
    metadata = Path(ckpt_dir) / "benchmark_metadata.json"
    if metadata.is_file():
        collected += json.loads(metadata.read_text()).get("task_prompts", {}).values()
    if not any(collected):
        raise ValueError(f"no prompts: give --prompt or --prompts-file, or a checkpoint with task_prompts in {metadata}")
    return list(dict.fromkeys(["", *collected]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--ckpt-name", help="Checkpoint file; defaults to the latest step.")
    parser.add_argument("--prompt", action="append", help="Repeat for several prompts.")
    parser.add_argument("--prompts-file", help="One prompt per line.")
    parser.add_argument("--normalization-source", help="Required for mixture checkpoints.")
    parser.add_argument("--device", default="cuda:0", help="Where UMT5 runs.")
    parser.add_argument("--allow-cpu", action="store_true", help="Accept CPU encoding, which changes the results.")
    parser.add_argument("--out", help="Defaults to <ckpt-dir>/prompt_embeds.safetensors.")
    args = parser.parse_args()
    prompts = collect_prompts(args.prompt, args.prompts_file, args.ckpt_dir)
    if args.device.startswith("cpu") and not args.allow_cpu:
        parser.error("CPU encoding does not match training or GPU inference; pass --allow-cpu to accept that")

    from touchwam.serving.model_loader import load_from_checkpoint_dir
    from touchwam.serving.prompt_embeds import DEFAULT_NAME, encode_prompts, save_prompt_embeds

    start = time.time()
    _, architecture = load_from_checkpoint_dir(
        args.ckpt_dir, device="cpu", ckpt_name=args.ckpt_name,
        normalization_source=args.normalization_source, text_encoder_device="cpu",
    )
    backbone = architecture.video_backbone
    backbone.text_encoder.to(args.device)
    rows = encode_prompts(backbone, prompts, device=args.device)
    out = Path(args.out) if args.out else Path(args.ckpt_dir) / DEFAULT_NAME
    save_prompt_embeds(out, rows, backbone=backbone, ckpt_dir=args.ckpt_dir, device=args.device)
    print(json.dumps(dict(out=str(out), prompts=[p for p in rows if p], tokens={p: len(r) for p, r in rows.items()},
                          seconds=round(time.time() - start, 1)), ensure_ascii=False))


if __name__ == "__main__":
    main()
