"""Build the native HandsOn latent cache from atomically published RGB episode shards."""

from bisect import bisect_right
from datetime import timedelta
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
import time
from zipfile import ZipFile

import numpy as np
from safetensors import safe_open
import torch
import torch.distributed as dist

from touchwam.data.handson_phase2 import HandsOnPhase2Dataset
from touchwam.data.utils import encode_cache
from touchwam.data.utils.handson_frame_cache import episode_shard
from touchwam.third_party.wan import encode
from touchwam.third_party.wan.models.vae import WanVideoVAE38, vae_fusion
from touchwam.models.video_backbone.wan_backbone import _cudnn_autotune
from touchwam.training.utils.checkpointing import find_latest_weights

ROOT = Path(os.environ.get('HANDSON_CACHE_ROOT', './data/handson_cache'))
RGB = ROOT / 'frame-cache-letterbox-v1'
OUT = ROOT / 'latent-cache-phase2-letterbox-v1'
SOURCE = Path(os.environ.get('HANDSON_DATA_ROOT', './data/handson'))
CKPT = Path(os.environ.get('TOUCHWAM_PRETRAIN_DIR', './checkpoints/pretrain'))
STATS = Path(os.environ.get('HANDSON_ACTION_STATS', str(ROOT / 'phase2-v1/normalization_stats.json')))
BATCH, SHARDS = 48, 256
SHAPE = (48, 3, 24, 20)
FRAME_OFFSETS = np.arange(0, 33, 4)


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def signature(raw):
    return raw.encode_cache_latent_signature()


def window_table(raw):
    result = np.empty((len(raw), 3), np.int32)
    for seg, (episode, _, stride) in enumerate(raw.windows):
        lo, hi = raw.offsets[seg:seg+2]
        result[lo:hi, 0] = 0
        result[lo:hi, 1] = episode
        result[lo:hi, 2] = np.arange(hi - lo, dtype=np.int32) * stride
    return result


def load_vae(device):
    prefix = 'video_backbone.vae.'
    ckpt = find_latest_weights(str(CKPT))
    with safe_open(ckpt, framework='pt', device='cpu') as reader:
        state = {k.removeprefix(prefix): reader.get_tensor(k)
                 for k in reader.keys() if k.startswith(prefix)}
    vae = WanVideoVAE38().to(dtype=torch.bfloat16)
    vae.load_state_dict(state, strict=True)
    vae.eval().requires_grad_(False).to(device)
    for module in vae.modules():
        if isinstance(module, torch.nn.Conv3d):
            module.to(memory_format=torch.channels_last_3d)
    return vae


@torch.no_grad()
def encode_batch(vae, device, pixels):
    stack = encode.preprocess_video_batch([None] * BATCH, dtype=torch.bfloat16, device=device,
                                          uint8_clips=list(torch.from_numpy(pixels)))
    stack = stack.contiguous(memory_format=torch.channels_last_3d)
    with _cudnn_autotune(True), vae_fusion(True):
        value = encode.encode_video(stack, vae=vae)
    if tuple(value.shape) != (BATCH, *SHAPE) or value.dtype != torch.bfloat16:
        raise ValueError(f'Unexpected latent batch {value.shape} / {value.dtype}')
    return value.cpu().contiguous()


@lru_cache(maxsize=2)
def rgb_episode(episode, count):
    path = episode_shard(RGB, episode)
    deadline = time.monotonic() + 7200
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'RGB shard did not publish: {path}')
        time.sleep(3)
    out = np.empty((count, 384, 320, 3), dtype=np.uint8)
    with ZipFile(path) as archive:
        for i in range(count):
            out[i] = np.frombuffer(archive.read(str(i)), dtype=np.uint8).reshape(384, 320, 3)
    return out


def make_batch(raw, start, stop):
    pixels = np.empty((BATCH, 9, 384, 320, 3), dtype=np.uint8)
    for slot, i in enumerate(range(start, stop)):
        seg = bisect_right(raw.offsets, i) - 1
        _, row, stride = raw.windows[seg]
        first = (i - raw.offsets[seg]) * stride
        frames = rgb_episode(row['episode_index'], int(row['frames']))
        pixels[slot] = frames[first + FRAME_OFFSETS]
    pixels[stop - start:] = pixels[stop - start - 1]
    return pixels


def pilot(raw, vae, device, rank, fingerprint):
    deadline = time.monotonic() + 1800
    eligible = []
    while not eligible:
        eligible = [i for i, (_, row, _) in enumerate(raw.windows[:512])
                    if row['frames'] >= 80 and episode_shard(RGB, row['episode_index']).is_file()]
        if time.monotonic() >= deadline: raise TimeoutError('No RGB pilot episode published')
        if not eligible: time.sleep(5)
    seg = random.Random(42 + rank).choice(eligible)
    start = raw.offsets[seg]
    pixels = make_batch(raw, start, start + BATCH)
    for i in (0, 17, 47):
        online = np.stack([np.asarray(f) for f in raw[start + i]['video']])
        if not np.array_equal(online, pixels[i]):
            raise ValueError(f'GPU pilot input differs for window {start + i}')
    first = encode_batch(vae, device, pixels)
    t0 = time.monotonic()
    second = encode_batch(vae, device, pixels)
    elapsed = time.monotonic() - t0
    if not torch.isfinite(second).all() or not torch.equal(first, second):
        raise ValueError('VAE pilot repeat or finite check failed')
    p = OUT / f'pilot-rank{rank}.bin'
    first.view(torch.int16).numpy().tofile(p)
    readback = torch.from_numpy(np.fromfile(p, dtype=np.int16)).view(torch.bfloat16).reshape_as(first)
    if not torch.equal(first, readback):
        raise ValueError('Latent BF16 cache roundtrip changed bits')
    atomic_json(OUT / f'pilot-rank{rank}.json',
                dict(pixels_equal=True, bf16_equal=True, seconds_per_48=elapsed, fingerprint=fingerprint))
    print(f'pilot rank={rank} RGB parity and BF16 roundtrip passed, {elapsed:.3f}s/48 windows', flush=True)


def run():
    for path in (RGB, OUT):
        if path.resolve() != path or not path.is_relative_to(ROOT):
            raise ValueError(f'Unexpected cache path: {path}')
    OUT.mkdir(exist_ok=True, parents=True)
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if world != 8 or torch.cuda.device_count() != 8:
        raise ValueError('Expected eight visible A800s')
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(hours=10))
    raw = HandsOnPhase2Dataset.from_config(dict(data_root=str(SOURCE), action_stats_path=str(STATS),
        image_resize_mode='letterbox', action_mode='eef_base_delta', normalize_mode='quantile'))
    sig = signature(raw)
    deadline = time.monotonic() + 3600
    while not (RGB / 'cache_identity.json').is_file():
        if time.monotonic() >= deadline: raise TimeoutError('RGB cache did not start')
        time.sleep(5)
    rgb_identity = json.loads((RGB / 'cache_identity.json').read_text())
    if rgb_identity['manifest_sha256'] != sig['manifest_sha256'] or rgb_identity['format'] != sig['rgb_rendering']:
        raise ValueError('RGB cache source mismatch')
    vae = load_vae(device)
    fingerprint = encode_cache.vae_fingerprint(SimpleNamespace(vae=vae))
    extra = dict(signature_sha256=encode_cache.digest(sig), encoder_fingerprint=fingerprint,
                 tokenizer_sha256=None, row_shape=list(SHAPE), num_rows=len(raw),
                 encode_batch=BATCH, vae_encode_options=sig['vae_encode_options'])
    pilot(raw, vae, device, rank, fingerprint)
    dist.barrier()
    if rank == 0:
        pilots = [json.loads((OUT / f'pilot-rank{i}.json').read_text()) for i in range(world)]
        if len({p['fingerprint'] for p in pilots}) != 1:
            raise ValueError('VAE fingerprints differ across GPUs')
        atomic_json(OUT / 'PILOT_PASSED.json', dict(ranks=pilots, signature=sig))
        temp = OUT / 'windows.partial'
        with temp.open('wb') as handle:
            np.save(handle, window_table(raw), allow_pickle=False)
        temp.replace(OUT / 'windows.npy')
    dist.barrier()
    for shard in range(rank, SHARDS, world):
        lo, hi = encode_cache.shard_bounds(len(raw), shard, SHARDS)
        path = OUT / encode_cache.shard_name(shard, SHARDS)
        record = OUT / f'shard-{shard:02d}-of-{SHARDS:02d}.json'
        if record.is_file():
            r = json.loads(record.read_text())
            if (r['row_start'], r['row_end']) != (lo, hi) or any(r[k] != v for k, v in extra.items()):
                raise ValueError(f'Shard identity changed: {record}')
            if path.stat().st_size != (hi - lo) * 2 * int(np.prod(SHAPE)):
                raise ValueError(f'Wrong existing shard size: {path}')
            continue
        started = time.monotonic()
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as handle:
            for i in range(lo, hi, BATCH):
                stop = min(i + BATCH, hi)
                value = encode_batch(vae, device, make_batch(raw, i, stop))
                if not torch.isfinite(value[:stop-i]).all():
                    raise ValueError(f'Nonfinite latent at row {i}')
                value[:stop-i].view(torch.int16).numpy().tofile(handle)
        tmp.replace(path)
        encode_cache.write_shard_record(OUT, shard, SHARDS, lo, hi, path, extra=extra)
        print(f'rank={rank} shard={shard}/{SHARDS} rows={hi-lo} seconds={time.monotonic()-started:.1f}', flush=True)
    dist.barrier()
    if rank == 0:
        deadline = time.monotonic() + 7200
        while not (RGB / 'CACHE_COMPLETE.json').is_file():
            if time.monotonic() >= deadline: raise TimeoutError('RGB cache completion marker missing')
            time.sleep(10)
        windows = OUT / 'windows.npy'
        meta = encode_cache.finalize_meta(
            OUT, kind='latent', signature=sig, num_rows=len(raw), row_shape=SHAPE, count=SHARDS,
            side_files={'windows.npy': encode_cache.sha256_file(windows)},
            extra={'build_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'vae_encode_options': sig['vae_encode_options'], 'encode_batch': BATCH})
        verified = encode_cache.verify_cache(OUT, workers=8)
        atomic_json(OUT / 'LATENT_COMPLETE.json',
                    dict(rows=len(raw), shards=SHARDS, manifest_sha256=meta['manifest_sha256'], verified=verified))
        print(f'Latent cache verified: {len(raw)} windows / {SHARDS} shards', flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    run()

