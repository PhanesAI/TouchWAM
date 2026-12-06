"""Materialize HandsOn absolute EEF52 statistics using only the published train split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(root, output, workers=16):
    root=Path(root).resolve(strict=True); output=Path(output).resolve()
    if output.is_relative_to(root):raise ValueError('Statistics output must be outside the immutable dataset root')
    rows=[json.loads(x) for x in (root/'source_manifest.jsonl').read_text().splitlines() if x.strip()]
    split=json.loads((root/'meta/splits.json').read_text())
    train=[r for r in rows if r['split']=='train']
    assert {r['episode_index'] for r in train}==set(split['train'])
    assert not {r['collection_session_id'] for r in train} & {r['collection_session_id'] for r in rows if r['split']=='validation'}
    official=json.loads((root/'norm_stats.json').read_text())['norm_stats']
    def one(row):
        path=(root/row['data_path']).resolve(strict=True)
        if not path.is_relative_to(root):raise ValueError('Data path escape')
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['parquet_sha256']:raise ValueError(f'Changed parquet {path}')
        table=pq.read_table(pa.BufferReader(data),columns=['action','observation.state'],use_threads=False)
        result={}
        for source,target in [('action','actions'),('observation.state','state')]:
            x=np.asarray(table[source].to_pylist(),dtype=np.float32)
            if x.shape!=(row['frames'],52) or not np.isfinite(x).all():raise ValueError('Invalid numeric data')
            result[target]=(x.min(0),x.max(0))
        return row['frames'],result
    lo={k:np.full(52,np.inf) for k in official};hi={k:np.full(52,-np.inf) for k in official}; frames=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(n,result) in enumerate(pool.map(one,train)):
            frames+=n
            for k,(a,b) in result.items():lo[k]=np.minimum(lo[k],a);hi[k]=np.maximum(hi[k],b)
            if i%1000==0:print(json.dumps(dict(episodes=i+1,frames=frames)),flush=True)
    for k in official:
        official[k]['min']=lo[k].tolist();official[k]['max']=hi[k].tolist()
    payload=dict(norm_stats=official, provenance=dict(
        source_manifest_sha256=sha(root/'source_manifest.jsonl'),splits_sha256=sha(root/'meta/splits.json'),
        official_norm_stats_sha256=sha(root/'norm_stats.json'),train_episodes=len(train),train_frames=frames,
        semantics='absolute_world_palm_eef52_right_left; 52D official moments/quantiles + verified train-only extrema',
        validation_frames_used=0,parquet_sha256_verified=True))
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_name(output.name+'.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n');os.replace(tmp,output)
    print(json.dumps(dict(output=str(output),sha256=sha(output),**payload['provenance'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=16);a=p.parse_args()
    prepare(a.root,a.output,a.workers)
