"""Packed (per-row valid tokens) and padded text caches return identical rows."""
import json

import numpy as np
import pytest
import torch

from touchwam.data.utils import encode_cache as ec

DIM = 8
SIG = {"dataset": "synthetic", "max_length": ec.TEXT_MAX_LENGTH}


def _write(cache, rows, lens, shards, layout):
    cache.mkdir()
    max_tokens = int(lens.max())
    n = len(lens)
    for i in range(shards):
        a, b = ec.shard_bounds(n, i, shards)
        path = cache / ec.shard_name(i, shards)
        with path.open("wb") as f:
            for r in range(a, b):
                if layout == ec.LAYOUT_PACKED:
                    f.write(rows[r][: lens[r]].tobytes())
                else:
                    padded = np.zeros((max_tokens, DIM), np.int16)
                    padded[: lens[r]] = rows[r][: lens[r]]
                    f.write(padded.tobytes())
        ec.write_shard_record(cache, i, shards, a, b, path, extra={
            "signature_sha256": ec.digest(SIG), "encoder_fingerprint": "enc", "tokenizer_sha256": "tok",
            "row_shape": [max_tokens, DIM], "num_rows": n, "encode_batch": 48, "vae_encode_options": {},
            "layout": layout})
    (cache / "prompts.json").write_text(json.dumps([f"p{i}" for i in range(n)]))
    np.save(cache / "seq_lens.npy", lens.astype(np.int32))
    meta = ec.finalize_meta(cache, kind="text", signature=SIG, num_rows=n, row_shape=[max_tokens, DIM], count=shards,
                            side_files={k: ec.sha256_file(cache / k) for k in ("prompts.json", "seq_lens.npy")},
                            layout=layout, row_tokens=lens)
    ec.verify_cache(cache)
    return ec.load_verified_meta(cache, "text") and meta


@pytest.mark.parametrize("shards", [1, 3, 8])
def test_packed_rows_equal_padded_rows(tmp_path, shards):
    rng = np.random.default_rng(shards)
    n = 5
    lens = rng.integers(1, 12, n)
    rows = [rng.integers(-2000, 2000, (12, DIM)).astype(np.int16) for _ in range(n)]
    packed = _write(tmp_path / "packed", rows, lens, shards, ec.LAYOUT_PACKED)
    padded = _write(tmp_path / "padded", rows, lens, shards, None)
    assert "layout" not in padded and packed["layout"] == ec.LAYOUT_PACKED
    assert sum(r["bytes"] for r in packed["shards"]) == int(lens.sum()) * DIM * 2
    rp = ec._ShardedRows(tmp_path / "packed", packed, row_tokens=lens)
    rq = ec._ShardedRows(tmp_path / "padded", padded)
    for i in rng.permutation(n):
        a, b = rp.row(int(i), prefix=int(lens[i])), rq.row(int(i), prefix=int(lens[i]))
        assert a.dtype == torch.bfloat16 and a.shape == (lens[i], DIM)
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        assert torch.equal(a.view(torch.int16), torch.from_numpy(rows[i][: lens[i]]))


def test_padded_manifest_digest_is_unchanged(tmp_path):
    meta = {k: f"v-{k}" for k in ec.MANIFEST_KEYS}
    assert ec.manifest_digest(meta) == ec.digest(meta)  # pre-layout caches keep their digest
    assert ec.manifest_digest({**meta, "layout": ec.LAYOUT_PACKED}) != ec.digest(meta)


def test_packed_shard_with_wrong_size_is_refused(tmp_path):
    lens = np.array([3, 4])
    rows = [np.ones((4, DIM), np.int16)] * 2
    cache = tmp_path / "c"
    _write(cache, rows, lens, 1, ec.LAYOUT_PACKED)
    shard = cache / ec.shard_name(0, 1)
    shard.write_bytes(shard.read_bytes()[:-2])
    with pytest.raises(ValueError):
        ec.verify_cache(cache)
    with pytest.raises(ValueError, match="packed layout needs"):
        ec.finalize_meta(cache, kind="text", signature=SIG, num_rows=2, row_shape=[4, DIM], count=1, side_files={},
                         layout=ec.LAYOUT_PACKED)
