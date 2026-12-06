"""Pure-NumPy tactile mapping, normalization, and online wire codec for DexJoCo DJ-TFA-2.0-palmar.

Shared single source of truth imported by:
  - the training reader (``touchwam.data.dexjoco_phase2``),
  - the deploy policy server (``touchwam.serving.server``), and
  - the closed-loop MuJoCo evaluator (``benchmarks.dexjoco.eval_dexjoco``, running inside the
    ``dexjoco`` environment without PyTorch).

Physical specification (``DJ-TFA-2.0-palmar`` from ``ME-Dex-1.0``):
  - Single-arm tasks (right Allegro hand): 16 palmar pads in fixed order ``right/<PAD>``.
  - Dual-arm tasks (left + right Allegro hands): 32 pads in fixed order ``[left/16, right/16]``.
  - Each pad has a 10x14 taxel grid of 3-axis interval-averaged contact force ``[Fn, Fu, Fv]``
    in Newtons (``tactile/force_canonical``), plus its spatial sum ``tactile/net_force`` ``[Fn, Fu, Fv]``.

Two TouchWAM encoder representations are supported:
  - ``contact3`` (default, ``tactile_contact3_v1``): ``[T, N, 3, 10, 14]`` float32 in ``[0, 1]``
    where ``Fn_s = Fn / (||F|| + scale)`` and ``Fu_s, Fv_s = 0.5 + 0.5 * (Fu,v / (||F|| + scale))``.
    Fits natively inside ``UnifiedTactileEncoder`` 16x16 pressure canvas without resizing.
  - ``points`` (ablation, ``tactile_points_v1``): ``[T, N, 6, 1, 1]`` float32 where the first 3
    channels are ``[Fn_s, Fu_s, Fv_s]`` (normal in ``[0, 1]``, shear in ``[-1, 1]``) and the
    3 torque channels are zero (``measured=[True, True, True, False, False, False]``).
"""
from __future__ import annotations

import base64
from collections import deque
import math
from typing import Optional
import zlib

import numpy as np

# Fixed 16-pad order matching DJ-TFA-2.0-palmar REGION_DEFINITIONS.
ALLEGRO_PAD_ORDER: tuple[str, ...] = (
    "PALM_1",
    "TH_PROX",
    "TH_PAD",
    "TH_TIP",
    "FF_PROX",
    "FF_BASE",
    "FF_PAD",
    "FF_TIP",
    "MF_PROX",
    "MF_BASE",
    "MF_PAD",
    "MF_TIP",
    "RF_PROX",
    "RF_BASE",
    "RF_PAD",
    "RF_TIP",
)

# Exact 1-to-1 mapping from DJ-TFA-2.0 pad names to TouchWAM 67-region vocabulary suffixes.
# Note: in DJ-TFA-2.0, PROX=proximal link, BASE=medial link, PAD=distal link, TIP=fingertip.
ALLEGRO_PAD_TO_REGION_SUFFIX: dict[str, str] = {
    "PALM_1": "palm",
    "TH_PROX": "thumb.base_thenar",
    "TH_PAD": "thumb.proximal",
    "TH_TIP": "thumb.tip",
    "FF_PROX": "index.base",
    "FF_BASE": "index.proximal",
    "FF_PAD": "index.middle",
    "FF_TIP": "index.tip",
    "MF_PROX": "middle.base",
    "MF_BASE": "middle.proximal",
    "MF_PAD": "middle.middle",
    "MF_TIP": "middle.tip",
    "RF_PROX": "ring.base",
    "RF_BASE": "ring.proximal",
    "RF_PAD": "ring.middle",
    "RF_TIP": "ring.tip",
}

TACTILE_REPRESENTATIONS: tuple[str, ...] = ("contact3", "points")
CONTACT3_CODEC = "tactile_contact3_v1"
POINTS_CODEC = "tactile_points_v1"
CONTACT3_SHAPE: tuple[int, int] = (10, 14)
POINTS_SHAPE: tuple[int, int] = (1, 1)
POINT_CHANNELS = 6
NO_SHEAR = 0.5

# Force soft-saturation scales (Newtons) matching scripts/data/export_tactile.py convention
# ("a strong touch near 0.5"):
#   - Taxel |F| p90 across DexJoCo ~ 2.08 N -> default 2.0 N for contact3.
#   - Pad   |F| matches WujiHand2 pretraining scale 4.0 N -> default 4.0 N for points.
DEFAULT_CONTACT3_SCALE = 2.0
DEFAULT_POINTS_SCALE = 4.0

DEFAULT_CONTACT3_SENSOR = "dexjoco_djtfa2"
DEFAULT_CONTACT3_ENCODER = "DexJoCoPad"
DEFAULT_POINTS_SENSOR = "WujiHand2"
DEFAULT_POINTS_ENCODER = "WujiHand2"

WIRE_SCHEMA = "dexjoco_tactile_history_v1"
TACTILE_FPS = 30
TACTILE_HISTORY_FRAMES = 4


def dexjoco_pad_names(dual_arm: bool) -> list[str]:
    """Expected HDF5 ``tactile/pad_name`` order for single-arm (16) or dual-arm (32)."""
    sides = ("left", "right") if dual_arm else ("right",)
    return [f"{side}/{pad}" for side in sides for pad in ALLEGRO_PAD_ORDER]


def dexjoco_region_names(dual_arm: bool) -> list[str]:
    """TouchWAM 67-region vocabulary names matching :func:`dexjoco_pad_names` order."""
    sides = ("left", "right") if dual_arm else ("right",)
    return [f"{side}.{ALLEGRO_PAD_TO_REGION_SUFFIX[pad]}" for side in sides for pad in ALLEGRO_PAD_ORDER]


def default_tactile_params(representation: str) -> dict:
    """Resolve canonical codec, shape, scale, sensor, and encoder defaults for a representation."""
    if representation == "contact3":
        return dict(
            codec=CONTACT3_CODEC,
            observation_shape=CONTACT3_SHAPE,
            scale=DEFAULT_CONTACT3_SCALE,
            sensor_name=DEFAULT_CONTACT3_SENSOR,
            encoder_name=DEFAULT_CONTACT3_ENCODER,
        )
    if representation == "points":
        return dict(
            codec=POINTS_CODEC,
            observation_shape=POINTS_SHAPE,
            scale=DEFAULT_POINTS_SCALE,
            sensor_name=DEFAULT_POINTS_SENSOR,
            encoder_name=DEFAULT_POINTS_ENCODER,
        )
    raise ValueError(f"Unsupported tactile_representation {representation!r}; expected one of {TACTILE_REPRESENTATIONS}")


def soft_scale_force_vectors(vectors: np.ndarray, scale: float) -> np.ndarray:
    """Scale ``[..., 3]`` ``(Fn, Fu, Fv)`` vectors to direction-preserving ``F / (||F|| + scale)``.

    Normal force ``Fn`` is clamped non-negative first (matching ``scripts/data/export_tactile.py``).
    Non-finite values are zeroed before scaling.
    """
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Force scale must be positive and finite, got {scale!r}")
    v = np.asarray(vectors, dtype=np.float32)
    if v.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3 for (Fn, Fu, Fv), got shape {v.shape}")
    v = np.where(np.isfinite(v), v, 0.0)
    if np.any(v[..., 0] < 0.0):
        v = v.copy()
        v[..., 0] = np.maximum(v[..., 0], 0.0)
    mag = np.linalg.norm(v, axis=-1, keepdims=True)
    return (v / (mag + np.float32(scale))).astype(np.float32, copy=False)


def encode_contact3_frames(
    force_canonical: np.ndarray,
    *,
    scale: float = DEFAULT_CONTACT3_SCALE,
    valid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert raw ``[T, N, 3, 10, 14]`` ``[Fn, Fu, Fv]`` (Newtons) to ``tactile_contact3_v1``.

    Returns float32 ``[T, N, 3, 10, 14]`` in ``[0, 1]``:
      - channel 0: ``Fn_s in [0, 1]``
      - channels 1, 2: ``0.5 + 0.5 * Fu,v_s in [0, 1]`` (``0.5`` = zero shear)
    Masked frames (``valid == False``) are set to exact ``0.0`` across all channels.
    """
    fc = np.asarray(force_canonical, dtype=np.float32)
    if fc.ndim != 5 or fc.shape[2:] != (3, *CONTACT3_SHAPE):
        raise ValueError(f"Expected force_canonical [T, N, 3, 10, 14], got {fc.shape}")
    # Move channel to last axis for soft scaling: [T, N, 10, 14, 3].
    vec = soft_scale_force_vectors(np.moveaxis(fc, 2, -1), scale=scale)
    out = np.empty(fc.shape, dtype=np.float32)
    out[:, :, 0] = np.clip(vec[..., 0], 0.0, 1.0)
    out[:, :, 1] = np.clip(NO_SHEAR + 0.5 * vec[..., 1], 0.0, 1.0)
    out[:, :, 2] = np.clip(NO_SHEAR + 0.5 * vec[..., 2], 0.0, 1.0)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.ndim == 1 and v.shape[0] == fc.shape[0]:
            v = np.broadcast_to(v[:, None], fc.shape[:2])
        if v.shape != fc.shape[:2]:
            raise ValueError(f"valid shape {v.shape} does not match [T, N]={fc.shape[:2]}")
        out = np.where(v[:, :, None, None, None], out, 0.0).astype(np.float32, copy=False)
    return out


def encode_points_frames(
    net_force: np.ndarray,
    *,
    scale: float = DEFAULT_POINTS_SCALE,
    valid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert raw ``[T, N, 3]`` ``[Fn, Fu, Fv]`` (Newtons) to ``tactile_points_v1``.

    Returns float32 ``[T, N, 6, 1, 1]``:
      - channel 0: ``Fn_s in [0, 1]``
      - channels 1, 2: ``Fu_s, Fv_s in [-1, 1]``
      - channels 3, 4, 5: ``0.0`` (unmeasured torque channels)
    Masked frames (``valid == False``) are set to exact ``0.0``.
    """
    nf = np.asarray(net_force, dtype=np.float32)
    if nf.ndim != 3 or nf.shape[2] != 3:
        raise ValueError(f"Expected net_force [T, N, 3], got {nf.shape}")
    vec = soft_scale_force_vectors(nf, scale=scale)
    out = np.zeros((nf.shape[0], nf.shape[1], POINT_CHANNELS, 1, 1), dtype=np.float32)
    out[:, :, 0, 0, 0] = np.clip(vec[..., 0], 0.0, 1.0)
    out[:, :, 1, 0, 0] = np.clip(vec[..., 1], -1.0, 1.0)
    out[:, :, 2, 0, 0] = np.clip(vec[..., 2], -1.0, 1.0)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.ndim == 1 and v.shape[0] == nf.shape[0]:
            v = np.broadcast_to(v[:, None], nf.shape[:2])
        if v.shape != nf.shape[:2]:
            raise ValueError(f"valid shape {v.shape} does not match [T, N]={nf.shape[:2]}")
        out = np.where(v[:, :, None, None, None], out, 0.0).astype(np.float32, copy=False)
    return out


# --------------------------------------------------------------------------- online closed-loop protocol


class DexJoCoTactileHistory:
    """Client-side rolling 4-frame tactile history buffer (pure NumPy, no torch required).

    Append once per 30 Hz environment observation tick (including intermediate steps inside an
    executed action chunk) so that replanning always receives a continuous 4-frame causal history.
    """

    def __init__(
        self,
        *,
        dual_arm: bool,
        representation: str = "contact3",
        scale: Optional[float] = None,
        sensor_name: Optional[str] = None,
        encoder_name: Optional[str] = None,
        history: int = TACTILE_HISTORY_FRAMES,
        fps: int = TACTILE_FPS,
    ):
        defaults = default_tactile_params(representation)
        self.dual_arm = bool(dual_arm)
        self.representation = str(representation)
        self.codec = defaults["codec"]
        self.observation_shape = defaults["observation_shape"]
        self.scale = float(defaults["scale"] if scale is None else scale)
        self.sensor_name = str(defaults["sensor_name"] if sensor_name is None else sensor_name)
        self.encoder_name = str(defaults["encoder_name"] if encoder_name is None else encoder_name)
        self.history = int(history)
        self.fps = int(fps)
        self.region_names = dexjoco_region_names(self.dual_arm)
        self.num_regions = len(self.region_names)
        self._frames: deque[np.ndarray] = deque(maxlen=self.history)
        self._last_timestamp: Optional[float] = None

    def reset(self) -> None:
        self._frames.clear()
        self._last_timestamp = None

    def append(
        self,
        timestamp_s: float,
        *,
        force_canonical: Optional[np.ndarray] = None,
        net_force: Optional[np.ndarray] = None,
    ) -> dict:
        """Record one live frame from ``DJTFA2PalmarCollector.flush_interval()`` and return wire packet."""
        t = float(timestamp_s)
        if not math.isfinite(t):
            raise ValueError(f"Non-finite tactile timestamp: {timestamp_s!r}")
        if self.representation == "contact3":
            if force_canonical is None:
                raise ValueError("contact3 representation requires force_canonical [N, 3, 10, 14]")
            arr = np.asarray(force_canonical, dtype=np.float32)
            if arr.shape != (self.num_regions, 3, *CONTACT3_SHAPE):
                raise ValueError(f"Expected force_canonical {(self.num_regions, 3, *CONTACT3_SHAPE)}, got {arr.shape}")
            encoded = encode_contact3_frames(arr[None], scale=self.scale)[0]
        else:
            if net_force is None:
                if force_canonical is not None:
                    net_force = np.asarray(force_canonical, dtype=np.float32).sum(axis=(-2, -1))
                else:
                    raise ValueError("points representation requires net_force [N, 3] or force_canonical")
            arr = np.asarray(net_force, dtype=np.float32)
            if arr.shape != (self.num_regions, 3):
                raise ValueError(f"Expected net_force {(self.num_regions, 3)}, got {arr.shape}")
            encoded = encode_points_frames(arr[None], scale=self.scale)[0]

        self._frames.append(encoded)
        self._last_timestamp = t
        return self.build_packet()

    def build_packet(self) -> dict:
        """Serialize current rolling history into a compact JSON-safe dict for ``obs[dexjoco_tactile_v1]``."""
        if not self._frames:
            raise ValueError("Cannot build tactile packet before appending at least one frame")
        frame_shape = self._frames[0].shape
        values = np.zeros((self.history, *frame_shape), dtype=np.float32)
        valid = np.zeros((self.history, self.num_regions), dtype=bool)
        start = self.history - len(self._frames)
        for i, frame in enumerate(self._frames):
            values[start + i] = frame
            valid[start + i] = True
        raw_bytes = np.ascontiguousarray(values, dtype=np.float32).tobytes()
        encoded_b64 = base64.b64encode(zlib.compress(raw_bytes, level=1)).decode("ascii")
        return {
            "schema": WIRE_SCHEMA,
            "encoding": "float32-zlib-base64",
            "representation": self.representation,
            "codec": self.codec,
            "region_names": list(self.region_names),
            "sensor_name": self.sensor_name,
            "encoder_name": self.encoder_name,
            "shape": list(values.shape),
            "valid": valid.tolist(),
            "timestamp_s": float(self._last_timestamp or 0.0),
            "fps": self.fps,
            "data": encoded_b64,
        }


def resolve_dexjoco_tactile_contract(
    contract: dict,
    *,
    representation: Optional[str] = None,
    auto: bool = True,
) -> Optional[dict]:
    """Inspect a server PONG ``tactile`` contract and return DexJoCo client settings, or None.

    When ``representation is None`` and ``auto=True``, only checkpoints that explicitly register
    ``DexJoCoPad`` (contact3) are auto-enabled so pure video_action phase-2 checkpoints (which
    inherit ``WujiHand2`` from the base model config) are never accidentally sent live tactile.
    Pass ``representation="points"`` explicitly to evaluate a ``WujiHand2`` points ablation.
    """
    if not isinstance(contract, dict) or not contract:
        return None
    obs_enc = contract.get("observation_encoder") or {}
    if obs_enc.get("kind") != "unified_tactile_v1":
        return None
    sensors = obs_enc.get("sensors") or []
    sensor_names = list(contract.get("sensor_names") or [])
    by_name = {s.get("name"): s for s in sensors if isinstance(s, dict)}

    if representation in (None, "contact3"):
        if DEFAULT_CONTACT3_ENCODER in by_name and by_name[DEFAULT_CONTACT3_ENCODER].get("kind") == "matrix":
            sname = DEFAULT_CONTACT3_SENSOR if DEFAULT_CONTACT3_SENSOR in sensor_names else (
                "rh20t_uskin" if "rh20t_uskin" in sensor_names else sensor_names[0]
            )
            return dict(
                representation="contact3",
                encoder_name=DEFAULT_CONTACT3_ENCODER,
                sensor_name=sname,
                scale=DEFAULT_CONTACT3_SCALE,
                history=int(contract.get("history", TACTILE_HISTORY_FRAMES)),
                fps=int(contract.get("fps", TACTILE_FPS)),
            )
        if representation == "contact3":
            return None
    if representation == "points" or (representation is None and not auto):
        if DEFAULT_POINTS_ENCODER in by_name and by_name[DEFAULT_POINTS_ENCODER].get("kind") == "points":
            sname = DEFAULT_POINTS_SENSOR if DEFAULT_POINTS_SENSOR in sensor_names else sensor_names[0]
            return dict(
                representation="points",
                encoder_name=DEFAULT_POINTS_ENCODER,
                sensor_name=sname,
                scale=DEFAULT_POINTS_SCALE,
                history=int(contract.get("history", TACTILE_HISTORY_FRAMES)),
                fps=int(contract.get("fps", TACTILE_FPS)),
            )
    return None


def unpack_dexjoco_tactile_packet(packet: dict, contract: dict) -> dict:
    """Server-side decoder: validate wire packet against checkpoint contract and build model inputs."""
    import torch
    from torch.nn import functional as F

    if not isinstance(packet, dict) or packet.get("schema") != WIRE_SCHEMA:
        raise ValueError(f"Expected tactile packet schema {WIRE_SCHEMA!r}")
    if packet.get("encoding") != "float32-zlib-base64":
        raise ValueError(f"Unsupported tactile packet encoding {packet.get('encoding')!r}")
    rep = packet.get("representation")
    defaults = default_tactile_params(rep)
    codec = packet.get("codec")
    if codec != defaults["codec"]:
        raise ValueError(f"Packet codec {codec!r} does not match representation {rep!r}")

    obs_enc = (contract or {}).get("observation_encoder") or {}
    if obs_enc.get("kind") != "unified_tactile_v1":
        raise ValueError("DexJoCo live tactile requires a unified_tactile_v1 TouchWAM checkpoint")
    region_vocab = list(contract["region_names"])
    sensor_vocab = list(contract["sensor_names"])
    encoder_vocab = [s["name"] for s in obs_enc["sensors"]]
    history = int(contract["history"])
    future_frames = int(contract["future_frames"])
    map_size = int(contract["map_size"])

    region_names = list(packet.get("region_names") or [])
    if not region_names or len(set(region_names)) != len(region_names) or set(region_names) - set(region_vocab):
        raise ValueError("Invalid or unregistered DexJoCo tactile region_names")
    sensor_name = packet.get("sensor_name")
    encoder_name = packet.get("encoder_name")
    if sensor_name not in sensor_vocab:
        raise ValueError(f"Unregistered tactile sensor_name {sensor_name!r}; checkpoint has {sensor_vocab}")
    if encoder_name not in encoder_vocab:
        raise ValueError(f"Unregistered tactile encoder_name {encoder_name!r}; checkpoint has {encoder_vocab}")

    n = len(region_names)
    expected_shape = (
        (history, n, 3, *CONTACT3_SHAPE) if rep == "contact3" else (history, n, POINT_CHANNELS, 1, 1)
    )
    if tuple(packet.get("shape") or ()) != expected_shape:
        raise ValueError(f"Tactile packet shape {packet.get('shape')} != expected {list(expected_shape)}")

    valid = np.asarray(packet.get("valid"), dtype=bool)
    if valid.shape != (history, n) or not valid[-1].all():
        raise ValueError("Invalid tactile history validity mask (newest frame must be valid)")
    if not (valid == valid[:, :1]).all() or (valid[:-1] & ~valid[1:]).any():
        raise ValueError("Tactile history must be a contiguous suffix of complete frames")

    nbytes = int(np.prod(expected_shape)) * 4
    text = packet.get("data")
    if not isinstance(text, str) or len(text) > 4 * nbytes // 3 + 4096:
        raise ValueError("Invalid or oversized tactile payload")
    compressed = base64.b64decode(text, validate=True)
    decompressor = zlib.decompressobj()
    raw = decompressor.decompress(compressed, nbytes + 1)
    if len(raw) != nbytes or not decompressor.eof or decompressor.unused_data or decompressor.unconsumed_tail:
        raise ValueError("Truncated or oversized tactile payload")

    obs = np.frombuffer(raw, dtype=np.float32).reshape(expected_shape).copy()
    if not np.isfinite(obs).all():
        raise ValueError("Non-finite values in DexJoCo tactile payload")
    if obs[~valid].any():
        raise ValueError("Masked tactile history frames must be zero")

    if rep == "contact3":
        normal_t = torch.from_numpy(obs[:, :, :1]).reshape(history * n, 1, *CONTACT3_SHAPE)
        maps = F.interpolate(normal_t, (map_size, map_size), mode="area").reshape(
            history, n, 1, map_size, map_size
        ).numpy()
        obs_spatial = np.ones((n, 1, *CONTACT3_SHAPE), dtype=bool)
    else:
        maps = np.broadcast_to(obs[:, :, :1], (history, n, 1, map_size, map_size)).copy()
        obs_spatial = np.ones((n, 1, 1, 1), dtype=bool)

    return {
        "tactile_maps": maps,
        "tactile_valid": valid,
        "tactile_region_ids": np.asarray([region_vocab.index(r) for r in region_names], dtype=np.int64),
        "tactile_sensor_ids": np.full(n, sensor_vocab.index(sensor_name), dtype=np.int64),
        "tactile_encoder_ids": np.full(n, encoder_vocab.index(encoder_name), dtype=np.int64),
        "tactile_layout_present": np.ones(n, dtype=bool),
        "tactile_query_mask": np.ones((future_frames, n), dtype=bool),
        "tactile_spatial_valid": np.ones((n, 1, map_size, map_size), dtype=bool),
        "tactile_observation_maps": obs,
        "tactile_observation_spatial_valid": obs_spatial,
        "tactile_codec": codec,
    }
