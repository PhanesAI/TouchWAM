"""Unified tactile encoder as TouchWAM's observation encoder and prediction target.

One frozen encoder (``touchwam/tactile_encoder``) reads the history clip and the future clip of
every tactile region. Its tokens, four of width 256 per region and frame, standardised per
sensor, are both the clean history input of the tactile stream and the flow-matching target of
the future frames: the stream predicts encoder tokens, not tactile images.

Readers deliver the maps at the encoder's resolution (``tactile_observation_maps``, and
``future_tactile_observation_maps`` for the targets) and name the sensor of every region
(``tactile_encoder_names``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F

from touchwam.tactile.registry import REGION_NAMES
from touchwam.tactile_encoder.model import (
    DEFAULTS, ELEMENT_CHANNELS, IMAGE_SIZE, POINTS, PRESSURE_CANVAS, SENSORS, SIGNALS, SLOTS,
    UnifiedTactileEncoder, with_tangential)

# Signal types a sensor entry may name: the maps of the encoder plus regions given as one force each.
ALL_SIGNALS = (*SIGNALS, POINTS)


def _plain_config(value):
    """Detach nested Hydra containers while their interpolation context exists."""
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True, throw_on_missing=True)
    if isinstance(value, dict):
        return {key: _plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_config(item) for item in value]
    return value

KIND = "unified_tactile_v1"
STATISTICS_SCHEMA = "tactile_latent_statistics_v1"


def sensor_signal(sensor):
    """Signal type of a sensor entry: which stem of the encoder reads it."""
    if sensor["kind"] == "points":
        return POINTS
    if sensor["kind"] == "matrix":
        return "pressure"
    return "gray" if sensor["input_representation"] == "deform" else "rgb"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def read_latent_statistics(path, weights_sha256, sensors, shape):
    """Read calibrated rows from the same frozen encoder. Unknown sensor groups stay absent."""
    from safetensors import safe_open

    rows = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("schema") != STATISTICS_SCHEMA or metadata.get("encoder_sha256") != weights_sha256:
            raise RuntimeError("Tactile latent statistics were not measured with these encoder weights")
        keys = set(handle.keys())
        for sensor in sensors:
            group = sensor["statistics"]
            mean_key, std_key = f"mean.{group}", f"std.{group}"
            if mean_key not in keys and std_key not in keys:
                continue
            if mean_key not in keys or std_key not in keys:
                raise RuntimeError(f"Incomplete tactile latent statistics: {group}")
            mean, std = handle.get_tensor(mean_key).float(), handle.get_tensor(std_key).float()
            if mean.shape != shape or std.shape != shape or not (
                    torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
                raise RuntimeError(f"Invalid tactile latent statistics: {group}")
            rows[sensor["name"]] = mean, std
    return rows


def normalize_unified_spec(value):
    """Validate the model contract without opening any file.

    ``root`` (the folder of the weights and statistics) is returned separately: it is a location,
    not part of the model, and must not enter the checkpoint metadata.
    """
    s = _plain_config(value)
    defaults = dict(kind=KIND, initialization="pretrained", root="", weights={}, statistics={},
                    settings={}, image_size=IMAGE_SIZE, chunk_cells=2048, sensors=[])
    if set(s) - set(defaults):
        raise ValueError(f"Unknown unified tactile encoder settings: {sorted(set(s) - set(defaults))}")
    defaults.update(s)
    s = defaults
    root = s.pop("root")
    if s["kind"] != KIND or s["initialization"] not in ("pretrained", "random"):
        raise ValueError("Unknown unified tactile encoder kind/initialization")
    if set(s["settings"]) - set(DEFAULTS):
        raise ValueError(f"Unknown unified tactile encoder model settings: {sorted(set(s['settings']) - set(DEFAULTS))}")
    s["settings"] = {**DEFAULTS, **s["settings"]}
    if s["image_size"] != IMAGE_SIZE:
        raise ValueError(f"The unified tactile encoder reads {IMAGE_SIZE}x{IMAGE_SIZE} images")
    if type(s["chunk_cells"]) is not int or s["chunk_cells"] < 1:
        raise ValueError("chunk_cells must be a positive integer")
    names = [x.get("name") for x in s["sensors"]]
    if not names or len(names) != len(set(names)) or any(not isinstance(n, str) or not n or "." in n for n in names):
        raise ValueError("Encoder names must be nonempty, unique and without dots")
    for sensor in s["sensors"]:
        allowed = {"name", "kind", "input_representation", "input_shape", "sensor", "statistics", "measured"}
        if set(sensor) - allowed:
            raise ValueError(f"Unknown sensor settings: {sorted(set(sensor) - allowed)}")
        if sensor.get("kind") not in ("image", "matrix", "points"):
            raise ValueError("Encoder kind must be image, matrix or points")
        if sensor["kind"] == "points":
            measured = sensor.get("measured")
            if (not isinstance(measured, list) or len(measured) != len(ELEMENT_CHANNELS)
                    or any(type(m) is not bool for m in measured) or not measured[0]):
                raise ValueError(f"Point sensors require measured: {len(ELEMENT_CHANNELS)} booleans, normal first")
            if not s["settings"].get("elements"):
                raise ValueError("Point sensors need an encoder built with the elements setting")
        elif "measured" in sensor:
            raise ValueError("Only point sensors declare measured channels")
        if sensor["kind"] == "image" and sensor.get("input_representation") not in ("rgb", "deform"):
            raise ValueError("Image sensors require rgb/deform input_representation")
        if sensor["kind"] == "matrix":
            shape = sensor.get("input_shape", [])
            if len(shape) != 2 or any(type(n) is not int or not 1 <= n <= PRESSURE_CANVAS for n in shape):
                raise ValueError(f"Matrix sensors require input_shape [H,W] within the {PRESSURE_CANVAS}x{PRESSURE_CANVAS} canvas")
        # The encoder's own sensor table; an unlisted sensor uses the row it was trained to fall back to.
        sensor.setdefault("sensor", sensor["name"] if sensor["name"] in SENSORS else "unknown")
        if sensor["sensor"] not in SENSORS:
            raise ValueError(f"Unknown unified encoder sensor: {sensor['sensor']}")
        sensor.setdefault("statistics", sensor["name"])
        if not isinstance(sensor["statistics"], str) or not sensor["statistics"]:
            raise ValueError("A sensor's statistics group must be a name")
    if s["initialization"] == "pretrained":
        for key in ("weights", "statistics"):
            item = s[key]
            if (set(item) != {"file", "sha256"} or not item["file"] or not isinstance(item["sha256"], str)
                    or len(item["sha256"]) != 64):
                raise ValueError(f"Pinned {key} file and SHA256 required")
    elif s["weights"] or s["statistics"]:
        raise ValueError("A randomly initialised encoder takes no weights or statistics")
    return s, str(root)


class UnifiedObservationEncoder(nn.Module):
    """Frozen encoder -> standardised tokens ``[B,T,N,4,256]`` of a tactile clip."""

    # RegionalTouchWAMArchitecture.configure_training_fastpath(validate_inputs=False) clears it.
    _validate_inputs = True
    tokens_per_region = SLOTS

    def __init__(self, spec, region_names, root=""):
        super().__init__()
        self.spec, self.root = spec, str(root)
        self.encoder_names = [x["name"] for x in spec["sensors"]]
        self.encoder = UnifiedTactileEncoder(**spec["settings"])
        self.width = self.encoder.out_width
        count = len(self.encoder_names)
        self.register_buffer("signal_ids", torch.tensor([ALL_SIGNALS.index(sensor_signal(x)) for x in spec["sensors"]]),
                             persistent=False)
        self.register_buffer("measured", torch.tensor([x.get("measured", [False] * len(ELEMENT_CHANNELS))
                                                       for x in spec["sensors"]], dtype=torch.bool), persistent=False)
        self.register_buffer("sensor_rows", torch.tensor([SENSORS.index(x["sensor"]) for x in spec["sensors"]]),
                             persistent=False)
        self.register_buffer("registry_ids", torch.tensor([REGION_NAMES.index(name) for name in region_names]),
                             persistent=False)
        random = spec["initialization"] == "random"
        # Not-a-number until measured: a sensor without statistics cannot be encoded by accident.
        fill = 0.0 if random else float("nan")
        self.register_buffer("latent_mean", torch.full((count, SLOTS, self.width), fill))
        self.register_buffer("latent_std", torch.full((count, SLOTS, self.width), 1.0 if random else fill))
        # Persists in full checkpoints; a warm start from another model must load the files explicitly.
        self.register_buffer("weights_initialized", torch.tensor(random))
        self.apply_freeze_policy()

    def apply_freeze_policy(self):
        self.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)  # a target encoder never leaves evaluation mode

    def _apply(self, fn, recurse=True):
        # Weights, position tables and statistics keep their float32 values whatever dtype the model
        # is cast to (a bf16 time frequency is off by up to 0.4 %, and a cast there and back is
        # lossy); only the device follows. The forward runs under bf16 autocast, as in pretraining.
        def keep_dtype(tensor):
            moved = fn(tensor)
            if tensor.is_floating_point() and moved.dtype != tensor.dtype:
                return tensor.to(moved.device)
            return moved

        return super()._apply(keep_dtype, recurse)

    def load_weights(self):
        """Strict weights of the pinned file; returns its checksum and the step it was saved at."""
        from safetensors import safe_open
        from safetensors.torch import load_file

        self.weights_initialized.fill_(False)
        weights = Path(self.root) / self.spec["weights"]["file"]
        digest = file_sha256(weights)
        if digest != self.spec["weights"]["sha256"]:
            raise RuntimeError("Unified tactile encoder checksum mismatch")
        with safe_open(str(weights), framework="pt") as handle:
            metadata = handle.metadata() or {}
        if {**DEFAULTS, **json.loads(metadata.get("settings", "{}"))} != self.spec["settings"]:
            raise RuntimeError("Unified tactile encoder settings differ from the weights file")
        # Weights of encoders saved before tangential channels / the 32-row sensor table load unchanged.
        self.encoder.load_state_dict(with_tangential(load_file(str(weights), device="cpu")), strict=True)
        return str(weights), digest, metadata.get("step")

    def read_statistics(self):
        """Read verified latent statistics for this frozen encoder."""
        from safetensors import safe_open
        from safetensors.torch import load_file

        statistics = Path(self.root) / self.spec["statistics"]["file"]
        if file_sha256(statistics) != self.spec["statistics"]["sha256"]:
            raise RuntimeError("Tactile latent statistics checksum mismatch")
        with safe_open(str(statistics), framework="pt") as handle:
            described = handle.metadata() or {}
        if (described.get("schema") != STATISTICS_SCHEMA
                or described.get("encoder_sha256") != self.spec["weights"]["sha256"]):
            raise RuntimeError("Tactile latent statistics were not measured with these encoder weights")
        return statistics, load_file(str(statistics), device="cpu")

    def statistic_row(self, values, group):
        try:
            mean, std = values[f"mean.{group}"], values[f"std.{group}"]
        except KeyError as exc:
            raise RuntimeError(f"Missing tactile latent statistics: {group}") from exc
        if mean.shape != self.latent_mean.shape[1:] or std.shape != mean.shape or not (
                torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise RuntimeError(f"Invalid tactile latent statistics: {group}")
        return mean.float(), std.float()

    def load_pretrained(self):
        """The pinned weights, and the token statistics that were measured with exactly them."""
        if self.spec["initialization"] == "random":
            return {"initialization": "explicit_random", "reused_parameters": 0}
        weights, digest, step = self.load_weights()
        statistics = Path(self.root) / self.spec["statistics"]["file"]
        if file_sha256(statistics) != self.spec["statistics"]["sha256"]:
            raise RuntimeError("Tactile latent statistics checksum mismatch")
        rows = read_latent_statistics(statistics, digest, self.spec["sensors"], self.latent_mean.shape[1:])
        for index, name in enumerate(self.encoder_names):
            if name in rows:
                self.latent_mean[index], self.latent_std[index] = rows[name]
        self.weights_initialized.fill_(True)
        self.apply_freeze_policy()
        return dict(initialization="unified_tactile_pretrained", file=weights, sha256=digest, step=step,
                    statistics_file=str(statistics), statistics_sha256=self.spec["statistics"]["sha256"],
                    sensors_with_statistics=list(rows), sensors_without_statistics=[n for n in self.encoder_names if n not in rows],
                    reused_parameters=sum(p.numel() for p in self.encoder.parameters()))

    def batch_signal(self, channels, height, width):
        """A microbatch has one observation shape, which names the signal type.

        ``[6, 1, 1]`` = one force per region (points); 224 x 224 = an image (3 channels RGB, 1 grey);
        anything within the pressure canvas = a contact map of 1 or 3 channels.
        """
        if (height, width) == (1, 1) and channels == len(ELEMENT_CHANNELS):
            return POINTS
        if (height, width) == (IMAGE_SIZE, IMAGE_SIZE):
            return "rgb" if channels == 3 else "gray"
        if channels not in (1, 3):
            raise ValueError(f"A {channels}-channel {height}x{width} observation is no encoder input")
        return "pressure"

    @torch.no_grad()
    def encode(self, maps, valid, spatial, encoder_ids, region_ids, times):
        """``maps [B,T,N,C,H,W]`` in [0,1], ``valid [B,T,N]``, ``spatial [B,N,1,H,W]``, ``encoder_ids``
        and ``region_ids [B,N]`` (the model's own region index, -1 padding), ``times [T]`` seconds.

        Returns the standardised tokens ``[B,T,N,4,W]`` (zero where nothing was encoded) and the
        cells that were encoded ``[B,T,N]``. The tokens of a frame depend on earlier frames of the
        same clip only (the encoder is causal).
        """
        b, t, n, c, h, w = maps.shape
        if encoder_ids.shape != (b, n) or encoder_ids.dtype != torch.long or region_ids.shape != (b, n):
            raise ValueError("Encoder and region IDs must be int64 [B,N]")
        if spatial.shape != (b, n, 1, h, w) or spatial.dtype != torch.bool:
            raise ValueError("Observation spatial ROI differs from layout")
        if valid.shape != (b, t, n) or valid.dtype != torch.bool or times.shape != (t,):
            raise ValueError("Observation validity must be bool [B,T,N] with one time per frame")
        signal = self.batch_signal(c, h, w)
        supported = spatial.flatten(2).any(-1) & (encoder_ids >= 0) & (region_ids >= 0)
        pixels = valid[..., None, None, None] & spatial[:, None]
        observed = valid & supported[:, None] & (torch.isfinite(maps) | ~pixels).flatten(3).all(-1)
        pixels = pixels & observed[..., None, None, None]
        index = encoder_ids.clamp(0, len(self.encoder_names) - 1)
        if self._validate_inputs:
            if not self.weights_initialized.item():
                raise RuntimeError("Unified tactile encoder weights not initialized; load the pinned file or a full checkpoint")
            if (encoder_ids >= len(self.encoder_names)).any() or ((encoder_ids < 0) & valid.any(1)).any():
                raise ValueError("Unknown tactile encoder ID")
            used = index[observed.any(1)]
            if (self.signal_ids[used] != ALL_SIGNALS.index(signal)).any():
                raise ValueError(f"A {c}-channel {h}x{w} observation is not the input of every sensor in this batch")
            if signal == "pressure" and (h > PRESSURE_CANVAS or w > PRESSURE_CANVAS):
                raise ValueError("A pressure pad exceeds the encoder's canvas")
            if not torch.isfinite(self.latent_mean[used]).all():
                raise RuntimeError("No latent statistics for a sensor of this batch; measure them with "
                                   "scripts/tactile_encoder/latent_statistics.py")
            low = torch.zeros(c, device=maps.device)
            if signal == POINTS:  # normal in [0,1], tangential forces and torques signed in [-1,1]
                low[1:] = -1
            if (((maps < low[:, None, None]) | (maps > 1)) & pixels).any():
                raise ValueError("Observation values outside their range ([0,1]; [-1,1] for signed point channels)")
        maps = torch.where(pixels, maps, 0).float()
        if signal == "pressure":
            # The canvas the encoder was pretrained with: the pad in its top-left corner.
            pad = (0, PRESSURE_CANVAS - w, 0, PRESSURE_CANVAS - h)
            maps, spatial = F.pad(maps, pad), F.pad(spatial, pad)
        registry = self.registry_ids[region_ids.clamp_min(0)]
        sensors = self.sensor_rows[index]
        clock = times.float()[None].expand(b, -1)
        is_frozen = not any(p.requires_grad for p in self.encoder.parameters())
        if is_frozen and maps.is_cuda:
            self.encoder.compile_for_inference()
        # Under frozen CUDA inference (no backward activations), double the runtime chunk budget
        # without altering self.spec["chunk_cells"] so streaming batches launch ~2x fewer chunks.
        runtime_chunk_cells = max(self.spec["chunk_cells"], 4096) if (is_frozen and maps.is_cuda) else self.spec["chunk_cells"]
        step = max(1, runtime_chunk_cells // max(1, t * n))
        parts = []
        elements = None
        if signal == POINTS:  # every region one element at the centre of its surface
            elements = dict(values=maps[..., 0, 0][:, :, :, None, :], measured=self.measured[index],
                            positions=maps.new_zeros(b, n, 1, 2), valid=torch.ones(b, n, 1, dtype=torch.bool, device=maps.device))
        timer = getattr(self, "_stage_timer", None)
        stage_ctx = timer.stage("encode_tactile") if timer is not None else contextlib.nullcontext()
        # Frozen tactile encoder runs forward only (1x FLOPs); subtract from enclosing trainable "model" scope.
        flops_ctx = (
            timer.count_flops("tactile_encoder", subtract_from="model")
            if (timer is not None and is_frozen)
            else contextlib.nullcontext()
        )
        grad_ctx = torch.no_grad() if is_frozen else contextlib.nullcontext()
        # Do NOT flip cudnn.benchmark=True here: in 20-source tactile mixtures with
        # heterogeneous (chunk_b, T, N) shapes, cuDNN heuristic on NHWC channels_last Conv2d
        # already selects Tensor Core implicit-GEMM kernels with 0ms autotune stall, whereas
        # cudnn.benchmark triggers 3-5.3s autotuning stalls on each unseen chunk shape.
        with stage_ctx, flops_ctx, grad_ctx, torch.autocast(
            maps.device.type, dtype=torch.bfloat16, enabled=maps.device.type == "cuda"
        ):
            for start in range(0, b, step):
                chunk = slice(start, start + step)
                if elements is None:
                    out = self.encoder(signal, maps[chunk], observed[chunk], spatial[chunk], registry[chunk],
                                       sensors[chunk], clock[chunk], validate_inputs=self._validate_inputs)
                else:
                    out = self.encoder(POINTS, None, observed[chunk], None, registry[chunk], sensors[chunk], clock[chunk],
                                       elements={k: v[chunk] for k, v in elements.items()},
                                       validate_inputs=self._validate_inputs)
                parts.append(out.float())
        tokens = torch.cat(parts) if parts else maps.new_zeros(0, t, n, SLOTS, self.width)
        tokens = (tokens - self.latent_mean[index][:, None]) / self.latent_std[index][:, None]
        return tokens.masked_fill(~observed[..., None, None], 0), observed

    def denormalize(self, tokens, encoder_ids):
        """Standardised ``[B,T,N,4,W]`` back to the encoder's own token space."""
        index = encoder_ids.clamp(0, len(self.encoder_names) - 1)
        return tokens.float() * self.latent_std[index][:, None] + self.latent_mean[index][:, None]
