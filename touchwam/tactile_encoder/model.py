"""Unified tactile encoder and the predictor used to pretrain it.

Shapes: ``B`` clips, ``T`` frames, ``N`` regions, ``S`` = 4 tokens per region and frame.

    signal map of one region and frame      (force array, deformation image or RGB image)
      -> the sensing surface stretched to one square, whatever its native size and shape
      -> stem                               -> surface tokens with a 2D position
      -> local blocks, inside one region    (4 layers, rotary position on the sensor surface)
      -> pooling to S region tokens         (queries placed at the four quadrant centres)
      -> global blocks, across regions/time (8 layers, hand-distance bias, causal in time)
      -> S tokens of width 256 per region and frame

Every block is shared, and so is the stem of the one-channel contact signals: a force array
and a deformation image are both "how hard, where on the surface", and reading them with the
same weights on the same surface coordinates is what lets a readout fitted on one sensor work
on another (with a stem per signal type and force pads kept at their taxel pitch in a canvas
corner, it was measured not to). A contact signal has one channel, the response along the surface
normal, or three: the normal response and the two tangential ones (shear), as three-axis taxels
give them. Both enter the same stem; a sensor without tangential channels uses only the weights of
the normal one. Optical RGB images have their own stem.

Signals that are not on a grid (``elements`` setting) enter as a set of measuring elements, each
with a position on the surface of its region and values from one table of channels
(``ELEMENT_CHANNELS``): taxels placed anywhere on a curved fingertip, or the single force and
torque of a region, which is a set of one element at the centre. One small network turns an
element into a surface token; from there on the tokens take the same path as the surface tokens
of a map, their position entering by the same rotation. A clip may give some regions as maps and
others as elements. A region is addressed
by its place on the body (side, member, segment), not by a sensor-specific slot. Time enters as
a rotation by real seconds, so clips of different frame rates share one model. The global
blocks are causal: the tokens of a frame never depend on later frames, which lets a robot
extend the history frame by frame.

With ``factorized`` the global blocks alternate between the regions of one frame and the frames
of one region token, instead of attending over all ``T*N*S`` tokens at once: a 16-frame clip of
the 30-pad glove has 1920 tokens, and one attention over all of them does not fit.
"""

from __future__ import annotations

import functools
import math

import torch
from torch import nn
from torch.nn import functional as F

from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
from torch.utils.flop_counter import FlopCounterMode, _FlopCounterMode

from touchwam.models.architectures.utils.varlen_cross_attn import fa2_eligible, flash_attn


def _tactile_active_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _tactile_fast_eligible(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and _tactile_active_dtype(x) in (torch.bfloat16, torch.float16)
        and not torch.is_grad_enabled()
        and not any(isinstance(m, (_FlopCounterMode, FlopCounterMode)) for m in _get_current_dispatch_mode_stack())
    )

from .topology import BUCKETS, MEMBERS, SEGMENTS, SIDES, address_table, distance_buckets

SLOTS = 4
SIGNALS = ("pressure", "gray", "rgb")
# The physical sensor model of a region. Index 0 is used when the sensor is unknown (and at
# random during training, so an unseen sensor still gets a trained embedding). The table has
# spare rows: a new sensor takes the next free index without changing any tensor shape.
SENSORS = ("unknown", "SharpaWave", "TouchScaleGlove", "FreeTacMan", "GelSightMini", "MCTac",
           "OpenLoongVTouch", "ViTaMIn", "exUMI", "HumanTouchGlove", "TouchInTheWildPad", "UniVTACSim",
           "WujiHand2", "DexH13Taxel", "XelaUSkin", "InspireF1", "LinkerL6Pad", "PsyonicAbilityTouch")
# Rows of the sensor embedding, and the stride of the (region, sensor) groups of the teachers' running
# statistics. It was 16 until the table was full; ``with_tangential`` pads older weights and
# ``regroup`` moves older statistics, so earlier checkpoints load unchanged.
SENSOR_ROWS = 32
OLD_SENSOR_ROWS = 16
PRESSURE_CANVAS = 16
IMAGE_SIZE = 224
# Channels of a contact signal: the normal response in [0,1], then the tangential responses along
# the rows and along the columns of the surface, signed, stored as 0.5 + half of a value in [-1,1].
CONTACT_CHANNELS = 3
NO_SHEAR = 0.5
STEMS = dict(pressure="contact", gray="contact", rgb="rgb")
# What an element measures, in this order: the first three are the channels of a contact map. Forces
# and deformations are in [0,1] along the normal and signed in [-1,1] otherwise; zero is "nothing".
ELEMENT_CHANNELS = ("normal", "along_rows", "along_columns", "torque_normal", "torque_rows", "torque_columns")
POINTS = "points"  # a clip in which every region is given as elements, without maps
DEFAULTS = dict(width=384, heads=6, local_depth=4, global_depth=8, out_width=256, causal=True, factorized=False,
                elements=False)


def rotation(coordinates, frequencies):
    """``[..., L, A]`` coordinates and ``[A, P]`` frequencies -> cos, sin of ``[..., L, A*P]`` angles."""
    angles = (coordinates[..., None].float() * frequencies).flatten(-2)
    return angles.cos(), angles.sin()


def rotate(x, rot):
    """Rotary position: turn the first ``2R`` head dimensions of ``x [B,h,L,d]`` pairwise."""
    if rot is None:
        return x
    cos, sin = (value[:, None].to(x.dtype) for value in rot)
    r = cos.shape[-1]
    a, b = x[..., :r], x[..., r:2 * r]
    return torch.cat((a * cos - b * sin, a * sin + b * cos, x[..., 2 * r:]), dim=-1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.proj = nn.Linear(width, width)

    def _fused_qkv_weight(self):
        cache = getattr(self, "_qkv_cache", None)
        qw, kvw = self.q.weight, self.kv.weight
        if cache is None or cache[0] is not qw or cache[1] is not kvw or cache[2].device != qw.device or cache[2].dtype != qw.dtype:
            w_cat = torch.cat((qw, kvw), dim=0)
            b_cat = torch.cat((self.q.bias, self.kv.bias), dim=0) if (self.q.bias is not None and self.kv.bias is not None) else None
            cache = (qw, kvw, w_cat, b_cat)
            self._qkv_cache = cache
        return cache[2], cache[3]

    def forward(self, x, context=None, rot_q=None, rot_k=None, mask=None):
        is_self = context is None
        context = x if is_self else context
        b, lq, w = x.shape
        lk = context.shape[1]
        if is_self and _tactile_fast_eligible(x) and rot_q is rot_k:
            from touchwam.infra.kernels.tactile_kernels import triton_qkv_split_rope_bhsd

            qkv_w, qkv_b = self._fused_qkv_weight()
            dt = _tactile_active_dtype(x)
            x_in = x if x.dtype == dt else x.to(dt)
            w_in = qkv_w if qkv_w.dtype == dt else qkv_w.to(dt)
            b_in = None if qkv_b is None else (qkv_b if qkv_b.dtype == dt else qkv_b.to(dt))
            qkv = F.linear(x_in, w_in, b_in)
            if mask is None and rot_q is None and fa2_eligible(x, self.heads):
                hd = w // self.heads
                qkv_v = qkv.view(b, lq, 3, self.heads, hd)
                det = torch.are_deterministic_algorithms_enabled()
                out = flash_attn.flash_attn_func(qkv_v[:, :, 0], qkv_v[:, :, 1], qkv_v[:, :, 2], deterministic=det)
                return self.proj(out.reshape(b, lq, w))
            q, k, v = triton_qkv_split_rope_bhsd(qkv, self.heads, rot_q)
            if mask is not None and mask.dtype != torch.bool and mask.dtype != q.dtype:
                mask = mask.to(q.dtype)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return self.proj(out.transpose(1, 2).reshape(b, lq, w))
        if mask is None and rot_q is None and rot_k is None and fa2_eligible(x, self.heads):
            hd = w // self.heads
            q = self.q(x).view(b, lq, self.heads, hd)
            kv = self.kv(context).view(b, lk, 2, self.heads, hd)
            det = torch.are_deterministic_algorithms_enabled()
            out = flash_attn.flash_attn_func(q, kv[:, :, 0], kv[:, :, 1], deterministic=det)
            return self.proj(out.reshape(b, lq, w))
        q = self.q(x).reshape(b, lq, self.heads, -1).transpose(1, 2)
        k, v = self.kv(context).reshape(b, lk, 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        if mask is not None and mask.dtype != torch.bool and mask.dtype != q.dtype:
            mask = mask.to(q.dtype)
        out = F.scaled_dot_product_attention(rotate(q, rot_q), rotate(k, rot_k), v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(b, lq, w))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, rot=None, mask=None):
        if _tactile_fast_eligible(x):
            from touchwam.infra.kernels.tactile_kernels import triton_add_layernorm_, triton_gelu_exact_

            dt = _tactile_active_dtype(x)
            if x.dtype != dt:
                x = x.to(dt)
            _, n1 = triton_add_layernorm_(x, None, self.norm1.weight, self.norm1.bias, self.norm1.eps, out_dtype=dt)
            attn_out = self.attn(n1, rot_q=rot, rot_k=rot, mask=mask)
            x, n2 = triton_add_layernorm_(x, attn_out, self.norm2.weight, self.norm2.bias, self.norm2.eps, out_dtype=dt)
            h = self.mlp[0](n2)
            triton_gelu_exact_(h)
            mlp_out = self.mlp[2](h)
            return x.add_(mlp_out)
        x = x + self.attn(self.norm1(x), rot_q=rot, rot_k=rot, mask=mask)
        return x + self.mlp(self.norm2(x))


def _grid(rows, columns):
    """Cell centres of a ``rows x columns`` grid in [-1, 1], row-major, as ``[rows*columns, 2]``."""
    ys = (torch.arange(rows) + 0.5) / rows * 2 - 1
    xs = (torch.arange(columns) + 0.5) / columns * 2 - 1
    return torch.stack(torch.meshgrid(ys, xs, indexing="ij"), dim=-1).reshape(-1, 2)


def stretch(maps, spatial, size):
    """Resample the sensing surface of every cell, the bounding box of ``spatial``, to ``size x size``.

    ``maps [M,C,H,W]``, ``spatial [M,1,H,W]``. A 3x8 pad in a canvas corner and a 16x10 pad then
    both fill the square, so a position on it means the same place on the pad for every sensor.
    Returns the stretched maps (zero where the surface has no element), the stretched mask and
    the surface's rows and columns as a fraction of the input's, ``[M,2]``.
    """
    count = len(maps)
    unit = (torch.arange(size, device=maps.device).float() + 0.5) / size

    def axis(present):
        """Sampling positions along one axis, in [-1,1] of the input, and the covered fraction."""
        length = present.shape[1]
        index = torch.arange(length, device=maps.device)
        first = torch.where(present, index, length).amin(1).float()[:, None]
        end = torch.where(present, index, -1).amax(1).float()[:, None] + 1
        # Positions in element edges (element i spans [i, i+1]); never beyond the centres of the
        # first and last element, so nothing outside the surface is blended in.
        position = torch.minimum(torch.maximum(first + unit * (end - first), first + 0.5), end - 0.5)
        return position / length * 2 - 1, ((end - first) / length)[:, 0]

    (ys, rows), (xs, columns) = axis(spatial[:, 0].any(2)), axis(spatial[:, 0].any(1))
    grid = torch.stack((xs[:, None, :].expand(count, size, size), ys[:, :, None].expand(count, size, size)), dim=-1)
    sample = functools.partial(F.grid_sample, grid=grid, padding_mode="border", align_corners=False)
    mask = sample(spatial.float(), mode="nearest") > 0.5
    values = sample((maps * spatial).float(), mode="bilinear").masked_fill(~mask, 0)
    return values.to(maps.dtype), mask, torch.stack((rows, columns), dim=1)


def stretch_spatial_grid(spatial, size):
    """Precompute stretch sampling grid, stretched mask and extent once per ``(B*N)`` region."""
    count = len(spatial)
    unit = (torch.arange(size, device=spatial.device).float() + 0.5) / size

    def axis(present):
        length = present.shape[1]
        index = torch.arange(length, device=spatial.device)
        first = torch.where(present, index, length).amin(1).float()[:, None]
        end = torch.where(present, index, -1).amax(1).float()[:, None] + 1
        position = torch.minimum(torch.maximum(first + unit * (end - first), first + 0.5), end - 0.5)
        return position / length * 2 - 1, ((end - first) / length)[:, 0]

    (ys, rows), (xs, columns) = axis(spatial[:, 0].any(2)), axis(spatial[:, 0].any(1))
    grid = torch.stack((xs[:, None, :].expand(count, size, size), ys[:, :, None].expand(count, size, size)), dim=-1)
    mask = F.grid_sample(spatial.float(), grid, mode="nearest", padding_mode="border", align_corners=False) > 0.5
    return grid, mask, torch.stack((rows, columns), dim=1), xs, ys


class ImageStem(nn.Module):
    """Contact signal or optical tactile image, 224x224 -> 7x7 surface tokens."""

    def __init__(self, channels, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, width // 8, 7, stride=4, padding=3), nn.GELU(),
            nn.Conv2d(width // 8, width // 4, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(width // 4, width // 2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(width // 2, width, 3, stride=2, padding=1))
        self.norm = nn.LayerNorm(width)
        self.register_buffer("coordinates", _grid(IMAGE_SIZE // 32, IMAGE_SIZE // 32), persistent=False)

    def forward(self, x, spatial):
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Image stems read {IMAGE_SIZE}x{IMAGE_SIZE} maps")
        x = (x * 2 - 1).masked_fill(~spatial, 0)
        first = self.net[0]
        if x.shape[1] == first.in_channels:
            tokens = self.net(x)
        else:  # the leading channels only: a channel that a sensor does not measure adds nothing to the sum
            tokens = self.net[1:](F.conv2d(x, first.weight[:, :x.shape[1]], first.bias, first.stride, first.padding))
        tokens = tokens.flatten(2).transpose(1, 2)
        valid = F.adaptive_avg_pool2d(spatial.float(), IMAGE_SIZE // 32).flatten(1) > 0
        return self.norm(tokens), valid

    def forward_prenormed(self, x_in: torch.Tensor, spatial_bn: torch.Tensor, t_frames: int):
        """Run Conv2d stem on already ``(x * 2 - 1) * mask`` NHWC input with in-place GELU & BF16 norm."""
        from touchwam.infra.kernels.tactile_kernels import triton_add_layernorm_, triton_gelu_exact_

        first = self.net[0]
        if x_in.shape[1] == first.in_channels:
            h = first(x_in)
        else:
            h = F.conv2d(x_in, first.weight[:, :x_in.shape[1]], first.bias, first.stride, first.padding)
        h = triton_gelu_exact_(h)
        h = triton_gelu_exact_(self.net[2](h))
        h = triton_gelu_exact_(self.net[4](h))
        h = self.net[6](h)
        tokens = h.flatten(2).transpose(1, 2).contiguous()
        valid_bn = F.adaptive_avg_pool2d(spatial_bn.float(), IMAGE_SIZE // 32).flatten(1) > 0
        valid = valid_bn[:, None].expand(-1, t_frames, -1).reshape(tokens.shape[0], -1)
        dt = _tactile_active_dtype(tokens)
        _, normed = triton_add_layernorm_(tokens, None, self.norm.weight, self.norm.bias, self.norm.eps, out_dtype=dt)
        return normed, valid


class ElementStem(nn.Module):
    """A measuring element (a taxel, or the one force of a region) -> one surface token.

    The element's values are read together with the marks of the channels that its sensor measures,
    so "not measured" and "measured as zero" are different inputs.
    """

    def __init__(self, width):
        super().__init__()
        channels = len(ELEMENT_CHANNELS)
        self.net = nn.Sequential(nn.Linear(2 * channels, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, values, measured):
        """``values [M,K,C]``, ``measured [M,C]`` -> ``[M,K,width]``."""
        marks = measured[:, None].expand_as(values).to(values.dtype)
        return self.norm(self.net(torch.cat((values * marks, marks), dim=-1)))


class AddressEmbedding(nn.Module):
    """Sum of side, member and segment embeddings of a registry region."""

    def __init__(self, width):
        super().__init__()
        self.side = nn.Embedding(len(SIDES), width)
        self.member = nn.Embedding(len(MEMBERS), width)
        self.segment = nn.Embedding(len(SEGMENTS), width)
        self.register_buffer("table", address_table(), persistent=False)
        for table in (self.side, self.member, self.segment):
            nn.init.normal_(table.weight, std=0.02)

    def forward(self, region_ids):
        parts = self.table[region_ids]
        return self.side(parts[..., 0]) + self.member(parts[..., 1]) + self.segment(parts[..., 2])


class RegionTimeTransformer(nn.Module):
    """Blocks over the ``T*N*S`` region tokens of a clip.

    Attention between two tokens is biased by the hand distance of their regions (one learned
    value per head and distance bucket) and rotated by their time difference in seconds.
    With ``causal`` a token only reads frames up to its own.

    ``factorized``: even blocks attend between the tokens of one frame (distance bias), odd
    blocks between the frames of one region token (time rotation, causal mask). Two blocks
    then let any token reach any other one, at a cost that grows linearly with the clip length.
    """

    def __init__(self, width, depth, heads, causal, factorized=False):
        super().__init__()
        self.causal, self.heads, self.factorized = causal, heads, factorized
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.address = AddressEmbedding(width)
        self.slot = nn.Parameter(torch.randn(SLOTS, width) * 0.02)
        self.distance_bias = nn.Embedding(BUCKETS, heads)
        nn.init.zeros_(self.distance_bias.weight)
        self.register_buffer("buckets", distance_buckets(), persistent=False)
        pairs = width // heads // 4  # half of the rotary pairs carry time, the rest stay content-only
        periods = torch.logspace(math.log10(1 / 15), math.log10(8.0), pairs)
        self.register_buffer("time_frequencies", (2 * math.pi / periods)[None], persistent=False)

    def forward(self, tokens, present, region_ids, times):
        """``tokens [B,T,N,S,W]``, ``present [B,T,N]`` (cells that may be read), ``times [B,T]`` seconds."""
        b, t, n, s, w = tokens.shape
        x = tokens + self.address(region_ids)[:, None, :, None] + self.slot
        bucket = self.buckets[region_ids[:, :, None], region_ids[:, None, :]]  # [B,N,N]
        if self.factorized:
            return self._factorized(x, present, bucket, times)
        x = x.reshape(b, t * n * s, w)
        frame = torch.arange(t, device=x.device).repeat_interleave(n * s)
        region = torch.arange(n, device=x.device).repeat_interleave(s).repeat(t)
        bias = self.distance_bias(bucket[:, region[:, None], region[None, :]]).permute(0, 3, 1, 2).float()
        allowed = present.reshape(b, 1, t * n)[:, :, :, None].expand(-1, -1, -1, s).reshape(b, 1, 1, -1)
        if self.causal:
            allowed = allowed & (frame[None, :] <= frame[:, None])[None, None]
        # A cell that is not present still reads itself, so no attention row is empty.
        allowed = allowed | torch.eye(t * n * s, dtype=torch.bool, device=x.device)[None, None]
        mask = bias.masked_fill(~allowed, float("-inf"))
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            mask = mask.to(torch.get_autocast_dtype("cuda"))
        else:
            mask = mask.to(x.dtype)
        rot = rotation(times.repeat_interleave(n * s, dim=1)[..., None], self.time_frequencies)
        for block in self.blocks:
            x = block(x, rot=rot, mask=mask)
        return x.reshape(b, t, n, s, w)

    def _factorized(self, x, present, bucket, times):
        b, t, n, s, w = x.shape
        device = x.device
        region = torch.arange(n, device=device).repeat_interleave(s)
        bias = self.distance_bias(bucket[:, region[:, None], region[None, :]]).permute(0, 3, 1, 2).float()  # [B,h,NS,NS]
        # A cell that is not present still reads itself, so no attention row is empty.
        keys = present[..., None].expand(b, t, n, s).reshape(b, t, 1, 1, n * s)
        keys = keys | torch.eye(n * s, dtype=torch.bool, device=device)
        space = bias[:, None].expand(b, t, -1, -1, -1).masked_fill(~keys, float("-inf")).flatten(0, 1)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            space = space.to(torch.get_autocast_dtype("cuda"))
        else:
            space = space.to(x.dtype)
        along = present.transpose(1, 2)[:, :, None, None, None, :].expand(b, n, s, 1, 1, t).reshape(b * n * s, 1, 1, t)
        if self.causal:
            along = along & torch.ones(t, t, dtype=torch.bool, device=device).tril()
        along = along | torch.eye(t, dtype=torch.bool, device=device)
        rot = rotation(times.repeat_interleave(n * s, dim=0)[..., None], self.time_frequencies)
        for index, block in enumerate(self.blocks):
            if index % 2 == 0:
                x = block(x.reshape(b * t, n * s, w), mask=space).reshape(b, t, n, s, w)
            else:
                x = block(x.permute(0, 2, 3, 1, 4).reshape(b * n * s, t, w), rot=rot, mask=along)
                x = x.reshape(b, n, s, t, w).permute(0, 3, 1, 2, 4)
        return x


class UnifiedTactileEncoder(nn.Module):
    def __init__(self, **settings):
        super().__init__()
        unknown = set(settings) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown encoder settings: {sorted(unknown)}")
        self.settings = {**DEFAULTS, **settings}
        width, heads = self.settings["width"], self.settings["heads"]
        if width % heads or width // heads % 4:
            raise ValueError("width / heads must be a multiple of four (rotary pairs)")
        self.out_width = self.settings["out_width"]
        self.stems = nn.ModuleDict(dict(contact=ImageStem(CONTACT_CHANNELS, width), rgb=ImageStem(3, width)))
        # Added to the surface tokens of a cell whose signal has tangential channels: "no shear measured"
        # and "shear measured as zero" are then different inputs.
        self.tangential = nn.Parameter(torch.zeros(width))
        if self.settings["elements"]:
            self.stems["elements"] = ElementStem(width)
        # Rows and columns of a force pad (over the canvas size): the stretch removes its size and shape.
        self.extent = nn.Linear(2, width)
        self.sensor = nn.Embedding(SENSOR_ROWS, width)
        nn.init.normal_(self.sensor.weight, std=0.02)
        self.local_address = AddressEmbedding(width)
        self.local_blocks = nn.ModuleList([Block(width, heads) for _ in range(self.settings["local_depth"])])
        pairs = width // heads // 4
        self.register_buffer("surface_frequencies",
                             (math.pi * 2 ** torch.linspace(0, 3, pairs)).expand(2, -1).clone(), persistent=False)
        self.pool_queries = nn.Parameter(torch.randn(SLOTS, width) * 0.02)
        self.pool_norm_q, self.pool_norm_k = nn.LayerNorm(width), nn.LayerNorm(width)
        self.pool = Attention(width, heads)
        self.register_buffer("quadrants", _grid(2, 2), persistent=False)  # slot k looks from quadrant k
        self.global_blocks = RegionTimeTransformer(width, self.settings["global_depth"], heads,
                                                   self.settings["causal"], self.settings["factorized"])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, self.out_width)

    @classmethod
    def from_file(cls, path):
        """A frozen encoder and the step it was saved at.

        ``path`` is the safetensors file that pretraining writes at its end, or one of its
        ``checkpoint_step_*.pt`` files (the target encoder is taken).
        """
        import json

        if str(path).endswith(".pt"):
            state = torch.load(str(path), map_location="cpu", weights_only=False)
            settings, weights, step = state["config"]["model"], state["target_encoder"], state["step"]
        else:
            from safetensors import safe_open
            from safetensors.torch import load_file

            with safe_open(str(path), framework="pt") as handle:
                metadata = handle.metadata()
            settings, weights, step = json.loads(metadata["settings"]), load_file(str(path)), metadata.get("step")
        encoder = cls(**settings)
        encoder.load_state_dict(with_tangential(weights), strict=True)
        return encoder.requires_grad_(False).eval(), step

    def _compute_dtype(self, device):
        if device.type == "cuda" and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        return self.out.weight.dtype

    def _region_tokens_maps_dense(self, signal, maps, visible, spatial, context):
        """Zero-sync dense path for pure-map batches (no ``.nonzero()`` host stall)."""
        b, t, n, c, h, w = maps.shape
        if b == 0 or t == 0 or n == 0:
            return self.out.weight.new_zeros(b, t, n, SLOTS, self.settings["width"])
        stem = self.stems[STEMS[signal]]
        contact = STEMS[signal] == "contact"
        if c not in ((1, CONTACT_CHANNELS) if contact else (3,)):
            raise ValueError(f"A {signal} map has {c} channels")
        sheared = contact and c == CONTACT_CHANNELS
        comp_dtype = self._compute_dtype(maps.device)
        # Guard any invisible cell whose spatial ROI is all-False so stretch/pool never see empty rows.
        sp_bn = spatial.reshape(b * n, 1, h, w)
        has_sp = sp_bn.flatten(1).any(1)
        sp_safe = sp_bn.clone()
        sp_safe[:, :, 0, 0] |= ~has_sp[:, None]
        # Arrange as (B, N, T) so per-(B, N) spatial grids and contexts expand cleanly over T.
        x_bnt = maps.transpose(1, 2).reshape(b * n * t, c, h, w)
        extent_emb = None
        fast_conv0 = (
            maps.is_cuda
            and comp_dtype in (torch.bfloat16, torch.float16)
            and not torch.is_grad_enabled()
            and not any(isinstance(m, (_FlopCounterMode, FlopCounterMode)) for m in _get_current_dispatch_mode_stack())
        )
        if signal == "pressure":
            grid_bn, mask_bn, extent_bn, xs_bn, ys_bn = stretch_spatial_grid(sp_safe, IMAGE_SIZE)
            extent_emb = self.extent(extent_bn.to(comp_dtype))[:, None].expand(b * n, t, -1).reshape(b * n * t, 1, -1)
            if fast_conv0:
                from touchwam.infra.kernels.tactile_kernels import triton_tactile_stretch_norm

                x_in = triton_tactile_stretch_norm(x_bnt, sp_safe, xs_bn, ys_bn, mask_bn, t, sheared, comp_dtype)
                tokens, valid = stem.forward_prenormed(x_in, mask_bn, t)
            else:
                if sheared:
                    x_bnt = torch.cat((x_bnt[:, :1], x_bnt[:, 1:] - NO_SHEAR), dim=1)
                sp_exp = sp_safe[:, None].expand(b * n, t, 1, h, w).reshape(b * n * t, 1, h, w)
                grid_exp = grid_bn[:, None].expand(b * n, t, IMAGE_SIZE, IMAGE_SIZE, 2).reshape(
                    b * n * t, IMAGE_SIZE, IMAGE_SIZE, 2
                )
                roi_bnt = mask_bn[:, None].expand(b * n, t, 1, IMAGE_SIZE, IMAGE_SIZE).reshape(
                    b * n * t, 1, IMAGE_SIZE, IMAGE_SIZE
                )
                x_bnt = F.grid_sample(
                    (x_bnt * sp_exp).float(), grid_exp, mode="bilinear", padding_mode="border", align_corners=False
                ).masked_fill(~roi_bnt, 0)
                if sheared:
                    x_bnt = torch.cat((x_bnt[:, :1], x_bnt[:, 1:] + NO_SHEAR), dim=1)
                x_in = x_bnt.to(comp_dtype)
                if x_in.is_cuda:
                    x_in = x_in.contiguous(memory_format=torch.channels_last)
                tokens, valid = stem(x_in, roi_bnt)
        else:
            if fast_conv0 and h == IMAGE_SIZE and w == IMAGE_SIZE:
                from touchwam.infra.kernels.tactile_kernels import triton_tactile_scale_mask_224

                x_in = triton_tactile_scale_mask_224(x_bnt, sp_safe, t, comp_dtype)
                tokens, valid = stem.forward_prenormed(x_in, sp_safe, t)
            else:
                roi_bnt = sp_safe[:, None].expand(b * n, t, 1, h, w).reshape(b * n * t, 1, h, w)
                x_in = x_bnt.to(comp_dtype)
                if x_in.is_cuda:
                    x_in = x_in.contiguous(memory_format=torch.channels_last)
                tokens, valid = stem(x_in, roi_bnt)
        ctx_exp = context.reshape(b * n, 1, -1)[:, None].expand(b * n, t, 1, -1).reshape(b * n * t, 1, -1)
        tokens = tokens + ctx_exp
        if contact:
            tokens = tokens + self.tangential * float(sheared)
        if extent_emb is not None:
            tokens = tokens + extent_emb
        pooled = self.pooled(tokens, valid, stem.coordinates[None])
        out = pooled.reshape(b, n, t, SLOTS, self.settings["width"]).transpose(1, 2)
        return out.masked_fill(~visible[..., None, None], 0)

    def _region_tokens_points_dense(self, visible, elements, context):
        """Zero-sync dense path for pure-elements (POINTS) batches."""
        b, t, n = visible.shape
        if b == 0 or t == 0 or n == 0:
            return self.out.weight.new_zeros(b, t, n, SLOTS, self.settings["width"])
        comp_dtype = self._compute_dtype(visible.device)
        vals = elements["values"]  # [B, T, N, K, C]
        k, c = vals.shape[-2], vals.shape[-1]
        vis_flat = visible.reshape(b * t * n)
        vals_flat = vals.reshape(b * t * n, k, c).to(comp_dtype)
        measured_flat = elements["measured"][:, None].expand(b, t, n, c).reshape(b * t * n, c)
        pos_flat = elements["positions"][:, None].expand(b, t, n, k, 2).reshape(b * t * n, k, 2)
        valid_flat = elements["valid"][:, None].expand(b, t, n, k).reshape(b * t * n, k)
        valid_safe = valid_flat.clone()
        valid_safe[:, 0] |= ~vis_flat
        tokens = self.stems["elements"](vals_flat, measured_flat)
        ctx_flat = context[:, None].expand(b, t, n, -1).reshape(b * t * n, 1, -1)
        tokens = tokens + ctx_flat
        pooled = self.pooled(tokens, valid_safe, pos_flat)
        out = pooled.reshape(b, t, n, SLOTS, self.settings["width"])
        return out.masked_fill(~visible[..., None, None], 0)

    def region_tokens(self, signal, maps, visible, spatial, region_ids, sensor_ids, elements=None, *,
                      validate_inputs=True):
        """Surface tokens, local blocks and pooling of the visible cells -> ``[B,T,N,S,W]`` (zeros elsewhere)."""
        b, t, n = visible.shape
        if elements is not None and "elements" not in self.stems:
            raise ValueError("This encoder was built without the elements setting")
        if elements is None and signal == POINTS:
            raise ValueError("A clip of points needs its elements")
        context = self.local_address(region_ids) + self.sensor(sensor_ids)
        # Fast zero-sync dense path on CUDA when inputs are homogeneous (pure maps or pure points)
        # and strict per-cell validation is off (or during inference).
        if not validate_inputs and visible.is_cuda:
            if elements is None:
                if signal == POINTS:
                    raise ValueError("A clip of points has no maps: every region is given as elements")
                return self._region_tokens_maps_dense(signal, maps, visible, spatial, context)
            if "regions" not in elements:
                return self._region_tokens_points_dense(visible, elements, context)
        dtype = self._compute_dtype(visible.device)
        result = self.out.weight.new_zeros(b, t, n, SLOTS, self.settings["width"])
        given = torch.zeros(b, n, dtype=torch.bool, device=visible.device)  # regions given as elements
        if elements is not None:
            given = elements["regions"] if "regions" in elements else ~given
        if elements is None or "regions" in elements:
            index = (visible & ~given[:, None]).nonzero(as_tuple=True)
            if len(index[0]):
                if signal == POINTS:
                    raise ValueError("A clip of points has no maps: every region is given as elements")
                stem = self.stems[STEMS[signal]]
                x, roi = maps[index], spatial[index[0], index[2]]
                if validate_inputs and not roi.flatten(1).any(1).all():
                    raise ValueError("A visible tactile cell has no valid surface element")
                contact = STEMS[signal] == "contact"
                if x.shape[1] not in ((1, CONTACT_CHANNELS) if contact else (3,)):
                    raise ValueError(f"A {signal} map has {x.shape[1]} channels")
                sheared = contact and x.shape[1] == CONTACT_CHANNELS
                extent = None
                if signal == "pressure":
                    if sheared:  # resampled around "no shear", so the edge of the surface does not turn into shear
                        x = torch.cat((x[:, :1], x[:, 1:] - NO_SHEAR), dim=1)
                    x, roi, extent = stretch(x, roi, IMAGE_SIZE)
                    if sheared:
                        x = torch.cat((x[:, :1], x[:, 1:] + NO_SHEAR), dim=1)
                x_in = x.to(dtype)
                if x_in.is_cuda:
                    x_in = x_in.contiguous(memory_format=torch.channels_last)
                tokens, valid = stem(x_in, roi)
                tokens = tokens + context[index[0], index[2]][:, None]
                if contact:  # always in the graph, so the parameter has a gradient (zero) without three-axis data too
                    tokens = tokens + self.tangential * float(sheared)
                if extent is not None:
                    tokens = tokens + self.extent(extent.to(tokens.dtype))[:, None]
                result[index] = self.pooled(tokens, valid, stem.coordinates[None]).to(result.dtype)
        if elements is not None:
            index = (visible & given[:, None]).nonzero(as_tuple=True)
            if len(index[0]):
                valid = elements["valid"][index[0], index[2]]
                if validate_inputs and not valid.any(1).all():
                    raise ValueError("A visible tactile cell has no valid element")
                tokens = self.stems["elements"](elements["values"][index].to(dtype), elements["measured"][index[0], index[2]])
                tokens = tokens + context[index[0], index[2]][:, None]
                result[index] = self.pooled(tokens, valid, elements["positions"][index[0], index[2]]).to(result.dtype)
        return result

    def pooled(self, tokens, valid, positions):
        """Local blocks over the surface tokens of every cell and pooling to its ``S`` region tokens.

        ``tokens [M,L,W]``, ``valid [M,L]``, ``positions [M or 1,L,2]`` (row, column) in [-1,1] across the surface.
        """
        rot = rotation(positions, self.surface_frequencies)
        key_mask = valid[:, None, None, :]
        for block in self.local_blocks:
            tokens = block(tokens, rot=rot, mask=key_mask)
        queries = self.pool_norm_q(self.pool_queries)[None].expand(len(tokens), -1, -1)
        pooled = self.pool(queries, context=self.pool_norm_k(tokens), mask=key_mask,
                           rot_q=rotation(self.quadrants[None], self.surface_frequencies), rot_k=rot)
        return self.pool_queries + pooled

    def compile_for_inference(self) -> None:
        """Enable NHWC Conv2d + per-block ``torch.compile`` for frozen CUDA inference.

        Uses :func:`compile_outside_dispatch_modes` so ``FlopCounterMode`` runs eagerly
        on FLOP-counted steps and all steady steps execute fused Inductor/Triton kernels.
        """
        if getattr(self, "_inference_compiled", False):
            return
        # Keep NHWC channels_last on Conv2d stems, but skip per-block torch.compile:
        # across 20-source heterogeneous tactile shapes (T, N, K) and K=1 point sensors,
        # 13 separate compiled closures trigger repeated 3-6.8s cold compilations inside
        # steady-state training for negligible steady-state gain on width=384 blocks.
        for m in self.stems.modules():
            if isinstance(m, nn.Conv2d):
                m.to(memory_format=torch.channels_last)
        self._inference_compiled = True

    def forward(self, signal, maps, visible, spatial, region_ids, sensor_ids, times, elements=None, *,
                validate_inputs=True):
        """Encode a clip of one signal type.

        ``maps [B,T,N,C,H,W]`` in [0,1]; ``visible [B,T,N]`` cells to encode (measured and not
        hidden); ``spatial [B,N,1,H,W]`` valid surface elements; ``region_ids``, ``sensor_ids``
        ``[B,N]``; ``times [B,T]`` seconds. Returns ``[B,T,N,S,out_width]``, zero where not visible.

        A pressure or grey map has one channel (normal response) or ``CONTACT_CHANNELS``: the normal
        response, then the tangential responses along the rows and along the columns of the map,
        each stored as ``NO_SHEAR`` + half of a signed value in [-1,1]. The reader of a source fixes
        which way the rows and columns of a region run on the body; a reader that mirrors or turns
        a pad has to turn the tangential components with it.

        ``elements`` gives regions as sets of measuring elements instead of maps: ``values
        [B,T,N,K,C]`` in the order of ``ELEMENT_CHANNELS``, ``measured [B,N,C]`` (channels the sensor
        of a region has), ``positions [B,N,K,2]`` (row, column) in [-1,1] across the surface of the
        region, ``valid [B,N,K]`` (elements that exist) and, optionally, ``regions [B,N]``: the
        regions it holds, all of them when left out. The force of a whole region is one element
        at ``(0, 0)``. With the signal ``POINTS`` there are no maps at all (``maps`` and ``spatial``
        may be ``None``).
        """
        if signal not in SIGNALS + (POINTS,):
            raise ValueError(f"Unknown tactile signal type {signal!r}")
        tokens = self.region_tokens(signal, maps, visible, spatial, region_ids, sensor_ids, elements,
                                    validate_inputs=validate_inputs)
        tokens = self.global_blocks(tokens, visible, region_ids, times)
        return self.out(self.out_norm(tokens)).masked_fill(~visible[..., None, None], 0)


def with_tangential(weights, prefix=""):
    """Encoder weights saved before the contact stem had tangential channels, in today's layout.

    The stem's first convolution gets zero weights for the two new channels and the tangential
    mark is zero, so the tokens of every one-channel signal are exactly what they were. ``prefix``
    is the encoder's name inside a larger state (``"encoder."`` in a ``Pretrainer``).
    """
    weights = dict(weights)
    key = f"{prefix}stems.contact.net.0.weight"
    old = weights[key]
    if old.shape[1] == 1:
        weights[key] = torch.cat((old, old.new_zeros(old.shape[0], CONTACT_CHANNELS - 1, *old.shape[2:])), dim=1)
    weights.setdefault(f"{prefix}tangential", old.new_zeros(weights[f"{prefix}sensor.weight"].shape[1]))
    sensor = weights[f"{prefix}sensor.weight"]
    if len(sensor) < SENSOR_ROWS:
        # New sensors start like a fresh embedding row; the seed makes the student and target rows equal.
        extra = torch.randn(SENSOR_ROWS - len(sensor), sensor.shape[1], generator=torch.Generator().manual_seed(0)) * 0.02
        weights[f"{prefix}sensor.weight"] = torch.cat((sensor, extra.to(sensor)), dim=0)
    return weights


def regroup(groups, rows=OLD_SENSOR_ROWS):
    """A (region, sensor) group id saved with ``rows`` sensor rows, as today's id."""
    return {(group // rows) * SENSOR_ROWS + group % rows: value for group, value in groups.items()}


class Predictor(nn.Module):
    """Predicts the target encoder's tokens of hidden cells from the visible ones."""

    def __init__(self, token_width=256, width=256, depth=4, heads=4, factorized=False):
        super().__init__()
        self.enter = nn.Linear(token_width, width)
        self.hidden = nn.Parameter(torch.randn(width) * 0.02)
        self.blocks = RegionTimeTransformer(width, depth, heads, causal=False, factorized=factorized)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, token_width)

    def forward(self, tokens, visible, hidden, region_ids, times):
        """``tokens [B,T,N,S,D]`` of the visible cells; ``hidden [B,T,N]`` cells to predict."""
        x = torch.where(visible[..., None, None], self.enter(tokens), self.hidden.to(tokens.dtype))
        x = self.blocks(x, visible | hidden, region_ids, times)
        return self.out(self.norm(x))
