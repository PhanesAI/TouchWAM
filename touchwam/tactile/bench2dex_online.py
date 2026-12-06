"""Live Bench2Dex tactile maps -> the 20 Hz unified TouchWAM contract.

Each robot declares its fingertip sites and canonical regions in the evaluation
export and packet metadata.
"""
import base64
from collections import deque
import math
import zlib

import cv2
import numpy as np

REGIONS = [f'{side}.{finger}.tip' for side in ('right','left')
           for finger in ('thumb','index','middle','ring','pinky')]
SITES = [x.replace('.tip','_elastomer').replace('.','_') for x in REGIONS]
SHAPE = (4,10,240,240)
NBYTES = int(np.prod(SHAPE))
NORMALIZATION = None


def _check_layout(sites, regions):
    sites, regions = list(sites), list(regions)
    if (not 0 < len(regions) <= len(REGIONS) or len(sites) != len(regions) or len(set(sites)) != len(sites)
            or len(set(regions)) != len(regions) or not set(regions) <= set(REGIONS)):
        raise ValueError('Invalid Bench2Dex fingertip site/region layout')
    return sites, regions


def validate_contract(c, regions=None, normalization=NORMALIZATION):
    """Region/sensor/encoder ids for ``regions`` on a unified latent TouchWAM checkpoint."""
    del normalization
    regions = list(REGIONS if regions is None else regions)
    obs = c.get('observation_encoder') or {}
    if obs.get('kind') != 'unified_tactile_v1':
        raise ValueError('Expected a unified latent TouchWAM checkpoint (unified_tactile_v1)')
    return _validate_unified(c, regions)


def _validate_unified(c, regions):
    """Phase-2 checkpoints: our frozen unified encoder reads the native uint8 tacmaps (no pixel
    normalization); history = the last 4 rows at 20 Hz, futures 4 rows apart on the dataset clock."""
    if (c.get('schema') != 'tactile_regions_v1' or c.get('model_version') != 'touchwam_regions_v1'
            or c.get('codec') != 'tactile_intensity_v1' or c.get('history') != 4 or c.get('fps') != 20
            or c.get('future_stride') != 4 or c.get('future_frames') != 8 or c.get('map_size') != 32
            or c.get('prediction') != 'latent' or 'future_clock' not in c):
        raise ValueError('Expected the 20 Hz phase-2 Bench2Dex checkpoint (latent touch, dataset clock)')
    names=[x['name'] for x in c['observation_encoder']['sensors']]
    if 'SharpaWave' not in names or 'bench2dex_sim' not in c['sensor_names']:
        raise ValueError('Phase-2 checkpoint has no SharpaWave encoder row or bench2dex_sim sensor')
    if len(set(names)) != len(names) or len(set(c['region_names'])) != len(c['region_names']):
        raise ValueError('Duplicate registry identities')
    n=len(regions)
    return (np.asarray([c['region_names'].index(x) for x in regions],dtype=np.int64),
            np.full(n,c['sensor_names'].index('bench2dex_sim'),dtype=np.int64),
            np.full(n,names.index('SharpaWave'),dtype=np.int64))


class NativeHistory:
    def __init__(self,contract,sites=SITES,regions=REGIONS,normalization=NORMALIZATION):
        self.sites,self.regions=_check_layout(sites,regions)
        validate_contract(contract,self.regions,normalization)
        self.shape=(4,len(self.sites),240,240)
        self.reset()

    def reset(self):
        self.frames=deque(maxlen=4)
        self.last_time=None

    def skip(self):
        """A 20 Hz step that was not sampled: earlier frames no longer form a continuous history."""
        self.frames.clear();self.last_time=None

    def append(self,timestamp,raw):
        t=float(timestamp)
        if not math.isfinite(t) or (self.last_time is not None and not math.isclose(t-self.last_time,.05,abs_tol=1e-7)):
            raise ValueError('Live tactile history must advance once per 20 Hz simulation observation')
        if set(raw['tacmap']) != set(self.sites):
            raise ValueError(f'Expected {len(self.sites)} explicitly named fingertip tacmaps, got {sorted(raw["tacmap"])}')
        frames=[]
        for site in self.sites:
            a=np.asarray(raw['tacmap'][site])
            if a.shape != (240,240) or a.dtype != np.uint8:
                raise ValueError('Expected native 240x240 uint8 tacmaps: '+site)
            frames.append(a)
        current=np.stack(frames)
        self.frames.append(current);self.last_time=t
        values=np.zeros(self.shape,dtype=np.uint8)
        values[-len(self.frames):]=np.stack(self.frames)
        valid=np.zeros(self.shape[:2],dtype=bool);valid[-len(self.frames):]=True
        packet=dict(schema='bench2dex_native_history_v1',encoding='uint8-zlib-base64',site_names=self.sites,
                    region_names=self.regions,shape=list(self.shape),valid=valid.tolist(),timestamp_s=t,
                    data=base64.b64encode(zlib.compress(values.tobytes(),level=1)).decode('ascii'))
        return packet,valid,current


def unpack_observation(packet,contract):
    """Server side: the policy adapter has already matched sites/regions/normalization to its export."""
    if 'region_names' in packet:
        _,regions=_check_layout(packet.get('site_names',[]),packet['region_names'])
    elif packet.get('site_names') == SITES:
        regions=list(REGIONS)
    else:
        raise ValueError('Native tactile wire identity mismatch')
    region_ids,sensor_ids,encoder_ids=validate_contract(contract,regions,None)
    n=len(regions);shape=(4,n,240,240);nbytes=int(np.prod(shape))
    if (packet.get('schema') != 'bench2dex_native_history_v1' or packet.get('encoding') != 'uint8-zlib-base64'
            or packet.get('shape') != list(shape)):
        raise ValueError('Native tactile wire identity mismatch')
    if not math.isfinite(float(packet['timestamp_s'])):
        raise ValueError('Nonfinite simulation timestamp')
    valid=np.asarray(packet['valid'])
    if valid.shape != (4,n) or valid.dtype != np.bool_ or not valid[-1].all():
        raise ValueError('Invalid native fingertip masks')
    if not (valid==valid[:,0:1]).all() or (valid[:-1] & ~valid[1:]).any():
        raise ValueError('History must be a contiguous suffix of complete fingertip frames')
    text=packet['data']
    if not isinstance(text,str) or len(text)>4*nbytes//3+4096:
        raise ValueError('Oversized native tactile packet')
    compressed=base64.b64decode(text,validate=True)
    decoder=zlib.decompressobj();data=decoder.decompress(compressed,nbytes+1)
    if len(data)!=nbytes or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError('Truncated, trailing or oversized tactile pixels')
    raw=np.frombuffer(data,dtype=np.uint8).reshape(shape)
    if raw[~valid].any():raise ValueError('Masked history must be zero')
    import torch
    from torch.nn import functional as F
    maps=F.interpolate(torch.from_numpy(raw.copy()).reshape(4*n,1,240,240).float()/255,
                       (32,32),mode='area').reshape(4,n,1,32,32).numpy()
    obs=np.zeros((4,n,1,224,224),dtype=np.float32)
    for t,i in np.argwhere(valid):
        obs[t,i,0]=cv2.resize(raw[t,i],(224,224),interpolation=cv2.INTER_AREA)
    obs *= 1/255
    return dict(tactile_maps=maps,tactile_valid=valid,tactile_region_ids=region_ids,
                tactile_layout_present=np.ones(n,dtype=bool),tactile_sensor_ids=sensor_ids,
                tactile_spatial_valid=np.ones((n,1,32,32),dtype=bool),
                tactile_query_mask=np.ones((8,n),dtype=bool),tactile_codec='tactile_intensity_v1',
                tactile_observation_maps=obs,tactile_observation_spatial_valid=np.ones((n,1,224,224),dtype=bool),
                tactile_encoder_ids=encoder_ids)
