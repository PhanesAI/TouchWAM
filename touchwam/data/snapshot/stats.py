"""Normalization statistics of a snapshot source, computed the way each native stats script does.

Every legal row of the snapshot (the selected episodes' legal spans) is read once; the
population is the snapshot instead of the native split/exclusion/trim population, but
the rows, columns, pooling, grouping and finalization follow the native generators:

* the reader decides which statistics group a bucket belongs to
  (``_snapshot_stats_group``) and turns a block of span rows into named column blocks
  (``_snapshot_stat_blocks``), exactly as its native stats script does, e.g.
  AgiBot: ``action.ee_base`` / ``observation.state.gripper`` / ... per column with the
  episode-span terminal action row dropped; RoboCOIN: ``eef`` (action + state rows pooled
  1:1) and ``hand``; InternData-A1: ``eef``; DROID: ``eef`` (10-D arm, state + action);
* blocks accumulate like the native ``Accumulator`` (exact mean / variance / extrema via
  Welford-merges, quantiles from a bounded uniform reservoir) and are merged across data
  files like ``agibotworld_stats_computation._merge_into``;
* finalization uses the native ``_finalize`` (std < 1e-8 -> 1) unless the reader keeps
  the raw std (DROID, as ``oxe_stats_computation``), then the reader's classmethod
  ``_snapshot_finalize_stats`` applies the native rot6d / padding pins.

The reader turns the stored group into its training transform in load mode
(``_snapshot_materialize``), with the same code its native ``_load_stats`` uses.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import zlib
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from touchwam.data.utils.stats_computation.agibotworld_stats_computation import (
    GLOBAL_CAP,
    WORKER_CAP,
    _merge_into,
)
from touchwam.data.utils.stats_computation.robocoin_stats_computation import Accumulator

_STATE: dict = {}


def _read_table(path, columns):
    try:
        return pq.read_table(path, columns=list(columns))
    except pa.ArrowInvalid as exc:  # dotted LeRobot names read as nested paths by some pyarrow versions
        if "Dot path" not in str(exc):
            raise
        return pq.read_table(path).select(list(columns))


def not_last_rows(lengths) -> np.ndarray:
    """Row mask over concatenated spans: False on the last row of every span."""
    lengths = np.asarray(lengths, dtype=np.int64)
    mask = np.ones(int(lengths.sum()), dtype=bool)
    mask[np.cumsum(lengths) - 1] = False
    return mask


def _file_job(job):
    bi, chunk, file, spans = job
    bucket = _STATE["buckets"][bi]
    path = bucket._dataset_dir / bucket._data_path_template.format(chunk_index=chunk, file_index=file)
    table = _read_table(str(path), bucket._snapshot_stat_columns())
    idx = np.concatenate([np.arange(o + s, o + e, dtype=np.int64) for o, s, e in spans])
    if idx.size and idx.max() >= table.num_rows:
        raise ValueError(f"{path}: span row {int(idx.max())} beyond {table.num_rows} rows")
    df = table.take(pa.array(idx)).to_pandas()
    lengths = np.asarray([e - s for _, s, e in spans], dtype=np.int64)
    blocks = bucket._snapshot_stat_blocks(df, lengths)
    seed = zlib.crc32(f"{bucket.snapshot_bucket}/{chunk}/{file}".encode())
    out = {}
    for key, arr in blocks.items():
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2 or not len(arr):
            continue
        if not np.isfinite(arr).all():
            raise ValueError(f"{path}: non-finite values in stats block {key!r}")
        acc = Accumulator(dim=arr.shape[1], reservoir_cap=_STATE["worker_cap"], seed=seed)
        acc.update_batch(arr)
        out[key] = {"count": int(acc.count), "mean": acc.mean.astype(np.float64), "m2": acc.m2.astype(np.float64),
                    "min": acc.min_val.astype(np.float64), "max": acc.max_val.astype(np.float64),
                    "res": acc._res[: acc._res_n].copy()}
    return bi, bucket._snapshot_stats_group(), out, int(idx.size)


def _finalize_block(s: dict, floor_std: bool) -> dict:
    std = np.sqrt(s["m2"] / max(s["count"], 1))
    if floor_std:
        std = np.where(std < 1e-8, 1.0, std)
    res = s["res"]
    q01 = np.quantile(res, 0.01, axis=0) if len(res) else s["min"]
    q99 = np.quantile(res, 0.99, axis=0) if len(res) else s["max"]
    return {"mean": [float(x) for x in s["mean"]], "std": [float(x) for x in std],
            "min": [float(x) for x in s["min"]], "max": [float(x) for x in s["max"]],
            "q01": [float(x) for x in q01], "q99": [float(x) for x in q99],
            "num_timesteps": int(s["count"]), "quantile_reservoir_rows": int(len(res))}


def compute_group_stats(buckets, *, processes: int | None = None, seed: int = 0) -> dict:
    """Grouped native-style statistics over every legal row of the (selected) build-mode buckets."""
    buckets = [b for b in buckets if len(b)]
    if not buckets:
        return {"groups": {}, "bucket_group": {}}
    cls = type(buckets[0])
    worker_cap = int(getattr(cls, "SNAPSHOT_STATS_WORKER_CAP", WORKER_CAP))
    global_cap = int(getattr(cls, "SNAPSHOT_STATS_GLOBAL_CAP", GLOBAL_CAP))
    jobs = []
    for bi, b in enumerate(buckets):
        eps = b._eps_df
        by_file = defaultdict(list)
        for chunk, file, off, vs, ve in zip(eps["data/chunk_index"].astype(int), eps["data/file_index"].astype(int),
                                            b._ep_data_row_offset, b._ep_valid_start, b._ep_valid_end):
            by_file[(int(chunk), int(file))].append((int(off), int(vs), int(ve)))
        jobs += [(bi, c, f, sorted(spans)) for (c, f), spans in sorted(by_file.items())]
    _STATE.update(buckets=buckets, worker_cap=worker_cap)
    processes = processes or max(1, min(len(jobs), (os.cpu_count() or 8) - 8))
    states = defaultdict(dict)
    contrib = defaultdict(set)
    rows = defaultdict(int)
    rngs = {}
    import touchwam.data.utils.stats_computation.agibotworld_stats_computation as native

    old_cap = native.GLOBAL_CAP
    native.GLOBAL_CAP = global_cap  # _merge_reservoir reads the module constant
    try:
        with mp.get_context("fork").Pool(processes) as pool:
            for bi, group, out, n in pool.imap(_file_job, jobs, chunksize=1):
                rng = rngs.setdefault(group, np.random.default_rng([seed, zlib.crc32(group.encode())]))
                _merge_into(states[group], out, rng)
                contrib[group].add(bi)
                rows[group] += n
    finally:
        native.GLOBAL_CAP = old_cap
        _STATE.clear()
    result = {"groups": {}, "bucket_group": {b.snapshot_bucket: b._snapshot_stats_group() for b in buckets}}
    floor = bool(getattr(cls, "SNAPSHOT_STATS_FLOOR_STD", True))
    for group, g in sorted(states.items()):
        members = [buckets[i] for i in sorted(contrib[group])]
        blocks = {key: _finalize_block(s, floor) for key, s in sorted(g.items())}
        blocks = cls._snapshot_finalize_stats(group, blocks, members)
        blocks["_population"] = {"buckets": len(members), "rows_read": int(rows[group])}
        result["groups"][group] = blocks
    result["method"] = {"reader": cls.__name__, "rows": "every legal snapshot row", "worker_reservoir_cap": worker_cap,
                        "global_reservoir_cap": global_cap, "std_floor_1e-8_to_1": floor, "seed": seed}
    return result
