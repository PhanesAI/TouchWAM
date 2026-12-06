#!/usr/bin/env python3
"""Build and verify offline UMT5 text-context caches for training.

The cache is keyed by the exact prompt strings emitted by the configured
reader.  Only the valid UMT5 rows are stored; the training path reconstructs
the configured ``max_length``/``longest`` padding before the Wan forward pass.

Examples (on a GPU with the same checkpoint/config as training)::

  python scripts/precompute/build_text_cache.py encode --out /path/cache \
      --shard 0 --num-shards 1 --config-name experiment/posttrain_sim/bench2dex_phase2
  python scripts/precompute/build_text_cache.py finalize --out /path/cache \
      --num-shards 1 --config-name experiment/posttrain_sim/bench2dex_phase2
  python scripts/precompute/build_text_cache.py verify --out /path/cache
  # a snapshot's text table, whatever its sources' readers (e.g. sources without a reader yet)
  python scripts/precompute/build_text_cache.py encode --out <snapshot>/text_cache --snapshot <snapshot> \
      --shard 0 --num-shards 8 --config-name experiment/pretrain/touchwam

Hydra overrides may be placed after ``--``.  The cache builder forcibly
disables configured cache paths while constructing the reader, so it always
encodes from the online path and cannot accidentally cache a cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
BATCH = 48


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compose_cfg(config_name: str, overrides: list[str]):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        cfg = compose(config_name=config_name, overrides=list(overrides))
    # Multiple modality views can point at the same prompt cache. Remove all
    # reader paths during construction, then the encode pass is unambiguously
    # online.
    OmegaConf.update(cfg, "dataloader.text_cache_dir", None, force_add=True)
    for source in (cfg.dataloader.get("datasets", {}) or {}).values():
        if hasattr(source, "get"):
            OmegaConf.update(source, "text_cache_dir", None, force_add=True)
    return cfg


def build_dataset(cfg):
    from touchwam.data.registry import build_dataset

    dataset = build_dataset(cfg.dataloader, split="train")
    children = getattr(dataset, "_datasets", None)
    if hasattr(dataset, "encode_cache_prompts"):
        return dataset
    if children:
        if not all(hasattr(child, "encode_cache_prompts") for child in children):
            raise ValueError("every mixture source must implement the text-cache protocol")
        return dataset
    raise ValueError(f"{type(dataset).__name__} does not implement the text-cache protocol")


def cache_target(dataset):
    """Return the leaf whose samples carry ``text_cache_dir``.

    When VA and VAT leaves share one prompt population and one cache,
    cache metadata must therefore be the leaf signature (the reader validates
    against that signature), while the mixture remains the source of windows.
    """
    children = getattr(dataset, "_datasets", None)
    if not children:
        return dataset
    target = children[0]
    signature = target.encode_cache_text_signature()
    prompts = target.encode_cache_prompts()
    for child in children[1:]:
        if child.encode_cache_text_signature() != signature or child.encode_cache_prompts() != prompts:
            raise ValueError("mixture text-cache sources must have identical prompt signatures")
    return target


class SnapshotTexts:
    """The text-cache protocol of a snapshot's text table, without building its readers.

    Readers in load mode serve exactly ``Snapshot.text_list`` and check a cache against
    ``Snapshot.text_signature()``; this gives the same two, so a cache encoded from it is the
    one those readers accept (and sources without a reader can be encoded too).
    """

    def __init__(self, path):
        from touchwam.data.snapshot.store import Snapshot

        self.snapshot = Snapshot(path)

    def encode_cache_prompts(self):
        return self.snapshot.text_list

    def encode_cache_text_signature(self):
        return self.snapshot.text_signature()


def text_dataset(args, cfg):
    if getattr(args, "snapshot", None):
        return SnapshotTexts(args.snapshot)
    return cache_target(build_dataset(cfg))


def build_backbone(cfg, device):
    import torch
    from touchwam.training.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

    torch.cuda.set_device(device)
    _, architecture, _ = build_architecture_from_ckpt_dir(
        cfg.training.finetune_ckpt_path, weights_required=True, override_cfg=cfg
    )
    architecture.set_dtype_device(architecture.dtype, device)
    architecture.freeze_modules(list(cfg.model.get("freeze", [])))
    if architecture.video_backbone.text_encoder is None:
        raise ValueError("configured architecture has no text encoder")
    return architecture.video_backbone


class _Reuse:
    """Verified text caches whose rows stand in for re-encoding; a prompt comes from the first cache holding it."""

    def __init__(self, caches):
        self.caches = caches
        self.index = {}
        for c, cache in enumerate(caches):
            for prompt, i in cache["index"].items():
                self.index.setdefault(prompt, (c, i))
        self.meta = caches[0]["meta"]
        self.manifest = "+".join(cache["meta"]["manifest_sha256"] for cache in caches)

    def row(self, prompt, length, k):
        c, i = self.index[prompt]
        cache = self.caches[c]
        if int(cache["lens"][i]) != length:
            raise ValueError(f"reuse cache token length differs for prompt {k}")
        return cache["rows"].row(i, prefix=length)


def _open_reuse(paths, encoder_fp, tokenizer_sha):
    if not paths:
        return None
    if isinstance(paths, str):
        paths = [paths]
    caches = [_open_one_reuse(p, encoder_fp, tokenizer_sha) for p in paths]
    if len({tuple(c["meta"]["row_shape"][1:]) for c in caches}) != 1:
        raise ValueError("reuse caches have different row widths")
    return _Reuse(caches)


def _open_one_reuse(path, encoder_fp, tokenizer_sha):
    """A verified text cache whose rows can stand in for re-encoding (same encoder, tokenizer, length)."""
    import numpy as np
    from touchwam.data.utils import encode_cache as ec

    meta = ec.load_verified_meta(path, "text")
    if meta["encoder_fingerprint"] != encoder_fp or meta.get("tokenizer_sha256") != tokenizer_sha:
        raise ValueError(f"reuse cache {path} was built with a different text encoder or tokenizer")
    if meta["signature"].get("max_length") != ec.TEXT_MAX_LENGTH:
        raise ValueError(f"reuse cache {path} uses max_length {meta['signature'].get('max_length')}")
    prompts = json.loads((Path(path) / "prompts.json").read_text())
    lens = np.load(Path(path) / "seq_lens.npy")
    return {"meta": meta, "index": {p: i for i, p in enumerate(prompts)}, "lens": lens,
            "rows": ec._ShardedRows(path, meta, row_tokens=lens)}


LENGTH_CHECK_SAMPLE = 2048


def _tokenize_lengths(texts, tokenizer, batch=4096):
    """Token counts (special tokens included, truncated at the cache's max length) of ``texts``."""
    from touchwam.data.utils import encode_cache as ec

    out = []
    for start in range(0, len(texts), batch):
        # Padding to the longest prompt of the batch gives the same counts as padding to max_length.
        _, mask = tokenizer(texts[start:start + batch], return_mask=True, add_special_tokens=True,
                            max_length=ec.TEXT_MAX_LENGTH, padding="longest", truncation=True)
        out.extend(mask.gt(0).sum(dim=1).tolist())
    return out


def _token_lengths(prompts, tokenizer, reuse, seed=0):
    """Token count of every prompt.

    Prompts a reuse cache holds take the count stored with their row (the cache was built with the same
    encoder and tokenizer, checked when it was opened); a random sample of them is tokenized again and must
    agree. Only the other prompts are tokenized.
    """
    import numpy as np

    lengths = [None] * len(prompts)
    known = []
    if reuse is not None:
        for k, prompt in enumerate(prompts):
            hit = reuse.index.get(prompt)
            if hit is not None:
                c, i = hit
                lengths[k] = int(reuse.caches[c]["lens"][i])
                known.append(k)
    todo = [k for k, n in enumerate(lengths) if n is None]
    for k, n in zip(todo, _tokenize_lengths([prompts[k] for k in todo], tokenizer)):
        lengths[k] = int(n)
    if known:
        rng = np.random.default_rng(seed)
        sample = sorted(rng.choice(known, size=min(LENGTH_CHECK_SAMPLE, len(known)), replace=False).tolist())
        got = _tokenize_lengths([prompts[k] for k in sample], tokenizer)
        bad = [k for k, n in zip(sample, got) if n != lengths[k]]
        if bad:
            raise ValueError(f"reuse cache token counts differ from the tokenizer for {len(bad)} of {len(sample)} "
                             f"sampled prompts (e.g. prompt {bad[0]})")
    log(f"token lengths: {len(known)} from reuse caches ({min(LENGTH_CHECK_SAMPLE, len(known))} rechecked), "
        f"{len(todo)} tokenized")
    return lengths


def encode(args, cfg):
    import numpy as np
    import torch
    from touchwam.data.utils import encode_cache as ec
    from touchwam.third_party.wan import encode as wan_encode
    from touchwam.training.utils.seeding import seed_everything

    seed_everything(int(cfg.project.seed), rank=args.shard)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    dataset = text_dataset(args, cfg)
    vb = build_backbone(cfg, device)
    prompts = ec.candidate_prompt_list(dataset)
    if not prompts:
        raise ValueError("configured dataset emits no prompts")
    tokenizer = vb._tokenizer
    encoder_fp = ec.text_encoder_fingerprint(vb)
    tokenizer_sha = ec.tree_digest(ec.checkpoint_tokenizer_dir(cfg))
    reuse = _open_reuse(getattr(args, "reuse", None), encoder_fp, tokenizer_sha)
    lengths = _token_lengths(prompts, tokenizer, reuse, seed=int(cfg.project.seed))
    max_tokens = max(lengths)
    if max_tokens > ec.TEXT_MAX_LENGTH:
        raise ValueError("prompt reaches UMT5 max length; cache would be lossy")
    start, end = ec.shard_bounds(len(prompts), args.shard, args.num_shards)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = ec.shard_name(args.shard, args.num_shards)
    part = out / (name + ".partial")
    layout = getattr(args, "layout", "packed")
    if layout not in ("packed", "padded"):
        raise ValueError(f"unknown text cache layout {layout!r}")
    rows = None
    dim = None
    sink = part.open("wb") if layout == "packed" else None
    reused = 0
    t0 = time.time()
    log(f"text shard {args.shard}: prompts [{start}, {end})/{len(prompts)}"
        + (f", reusing {getattr(args, 'reuse')}" if reuse else ""))

    def emit(k, n, arr):
        nonlocal rows, dim
        dim = int(arr.shape[-1])
        if sink is not None:
            sink.write(np.ascontiguousarray(arr[:n]).tobytes())
            return
        if rows is None:
            rows = np.memmap(part, dtype=np.int16, mode="w+", shape=(end - start, max_tokens, dim))
        rows[k - start, :n] = arr[:n]

    # Prompts a reuse cache already holds are copied bit for bit; the rest are encoded in
    # batches of BATCH. Rows are written in prompt order either way.
    todo = [k for k in range(start, end) if reuse is None or prompts[k] not in reuse.index]
    encoded = {}
    emitted = [start]
    with torch.no_grad():
        for pos in range(0, len(todo), BATCH):
            ks = todo[pos:pos + BATCH]
            context, seq_lens = wan_encode.encode_text(
                [prompts[k] for k in ks], tokenizer=tokenizer, text_encoder=vb.text_encoder, device=device,
                padding="max_length", dedup=False,
            )
            if context.dtype != torch.bfloat16 or context.shape[1] != ec.TEXT_MAX_LENGTH:
                raise ValueError(f"unexpected text encoder output {context.dtype} {tuple(context.shape)}")
            if seq_lens[:len(ks)].tolist() != [lengths[k] for k in ks]:
                raise ValueError("token lengths changed between tokenizer passes")
            # Online encode_text zero-fills after each sequence length, so only the
            # valid prefix is stored: per row (packed) or the common prefix (padded).
            bits = context[:len(ks), :max_tokens].contiguous().view(torch.int16).cpu().numpy()
            for j, k in enumerate(ks):
                encoded[k] = bits[j, :lengths[k]].copy()
            # Flush every row that precedes the next prompt still to encode.
            limit = todo[pos + BATCH] if pos + BATCH < len(todo) else end
            while emitted[0] < limit:
                k = emitted[0]
                if k in encoded:
                    emit(k, lengths[k], encoded.pop(k))
                else:
                    emit(k, lengths[k], reuse.row(prompts[k], lengths[k], k).view(torch.int16).numpy())
                    reused += 1
                emitted[0] += 1
        while emitted[0] < end:  # only reused rows remain (or nothing was left to encode)
            k = emitted[0]
            emit(k, lengths[k], reuse.row(prompts[k], lengths[k], k).view(torch.int16).numpy())
            reused += 1
            emitted[0] += 1
    if sink is not None:
        sink.close()
    elif rows is None:
        part.write_bytes(b"")
    else:
        rows.flush()
        del rows
    if dim is None:
        dim = int(reuse.meta["row_shape"][-1]) if reuse else int(getattr(vb.text_encoder, "dim", 4096))
    part.replace(out / name)
    np.save(out / f"seq_lens-{args.shard:02d}.npy", np.asarray(lengths[start:end], dtype=np.int32))
    ec.write_shard_record(
        out, args.shard, args.num_shards, start, end, out / name,
        extra={"signature_sha256": ec.digest(ec.text_signature(dataset)),
               "encoder_fingerprint": encoder_fp,
               "tokenizer_sha256": tokenizer_sha,
               "row_shape": [max_tokens, dim], "num_rows": len(prompts),
               "layout": ec.LAYOUT_PACKED if layout == "packed" else None,
               "encode_batch": BATCH, "encode_seconds": time.time() - t0,
               "vae_encode_options": {},
               "reused_rows": reused,
               "reused_from": reuse.manifest if reuse else None},
    )
    log(f"text shard {args.shard}: done in {time.time() - t0:.1f}s ({reused} of {end - start} rows reused)")


def finalize(args, cfg):
    import numpy as np
    from touchwam.data.utils import encode_cache as ec

    dataset = text_dataset(args, cfg)
    out = Path(args.out)
    records = ec.load_shard_records(out, args.num_shards)
    prompts = ec.candidate_prompt_list(dataset)
    lens = np.concatenate([np.load(out / f"seq_lens-{i:02d}.npy") for i in range(args.num_shards)])
    if len(lens) != len(prompts):
        raise ValueError("cached sequence lengths do not match prompt population")
    (out / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n")
    np.save(out / "seq_lens.npy", lens)
    meta = ec.finalize_meta(
        out, kind="text", signature=ec.text_signature(dataset), num_rows=len(prompts),
        row_shape=records[0]["row_shape"], count=args.num_shards,
        side_files={name: ec.sha256_file(out / name) for name in ("prompts.json", "seq_lens.npy")},
        layout=records[0].get("layout"), row_tokens=lens,
        extra={"built_by": "scripts/precompute/build_text_cache.py", "batch": records[0]["encode_batch"],
               "encode_seconds_per_shard": [r["encode_seconds"] for r in records],
               "padding": "per_row_valid_tokens" if records[0].get("layout") else "max_length_valid_prefix",
               "reused_rows": int(sum(r.get("reused_rows") or 0 for r in records)),
               "reused_from": sorted({r["reused_from"] for r in records if r.get("reused_from")})},
    )
    log(f"text cache finalized: {len(prompts)} prompts, manifest={meta['manifest_sha256'][:16]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("encode", "finalize", "verify"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=int(os.environ.get("RANK", 0)))
    ap.add_argument("--num-shards", type=int, default=int(os.environ.get("WORLD_SIZE", 1)))
    ap.add_argument("--config-name", default="train")
    ap.add_argument("--reuse", action="append", help="verified text cache (same encoder/tokenizer) whose rows are "
                    "copied instead of re-encoding the prompts it already holds; repeatable (the first cache holding a "
                    "prompt is used)")
    ap.add_argument("--snapshot", help="encode this snapshot's text table directly (no reader is built; the "
                    "config still supplies the text encoder checkpoint)")
    ap.add_argument("--layout", choices=("packed", "padded"), default="packed",
                    help="packed: each row's valid tokens only (default); padded: every row padded to the longest")
    args, rest = ap.parse_known_args()
    overrides = rest[1:] if rest[:1] == ["--"] else rest
    if args.command == "verify":
        from touchwam.data.utils import encode_cache as ec
        log(str(ec.verify_cache(Path(args.out))))
        return
    cfg = compose_cfg(args.config_name, overrides)
    if args.command == "encode":
        encode(args, cfg)
    else:
        finalize(args, cfg)


if __name__ == "__main__":
    main()
