"""FP8 (e4m3) Wan feed-forward projections for serving (SM89+, ``torch._scaled_mm``).

The two FFN projections are most of a Wan block's GEMM time. ``Fp8Linear`` keeps a
per-tensor-scaled e4m3 copy of the weight and quantizes the activation per call:

* dynamic: the activation scale is ``amax(|x|) / 448`` of each call (device-side, no sync);
* static: one calibrated scale per projection (``calibrate.calibrate_static_fp8``), the max
  over representative requests. Values above it saturate at ±448.

The output is BF16 with FP32 accumulation (``use_fast_accum=False``). Requesting FP8 on a
device that cannot run it raises; there is never a silent BF16 fallback.

``quantize_wan_ffn_fp8`` swaps the modules in place, optionally moves the original BF16
weights to host memory (same ``Parameter`` objects, exact values) and returns a handle
whose ``restore()`` puts everything back. While it is installed the architecture is marked
``_serving_quantized`` and ``save_checkpoint`` refuses to run.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0
_SCALE_FLOOR = 1e-12
_VERIFIED: dict[str, bool] = {}


def quantize_fp8_weight(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Per-tensor e4m3 weight; returns the transposed (column-major) packed weight and its scale."""
    scale = weight.detach().float().abs().amax().clamp_min(_SCALE_FLOOR) / FP8_MAX
    packed = (weight.detach().float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return packed.t(), scale


def activation_scale(x: Tensor) -> Tensor:
    return x.detach().float().abs().amax().clamp_min(_SCALE_FLOOR) / FP8_MAX


def fp8_linear(x: Tensor, weight_t: Tensor, weight_scale: Tensor, bias: Tensor | None,
               act_scale: Tensor | None = None) -> Tensor:
    shape = x.shape
    matrix = x.reshape(-1, shape[-1])
    scale = activation_scale(matrix) if act_scale is None else act_scale
    packed = (matrix.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    out = torch._scaled_mm(
        packed,
        weight_t,
        scale_a=scale,
        scale_b=weight_scale,
        bias=bias,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
    )
    return out.reshape(*shape[:-1], weight_t.shape[1])


def verify_fp8_kernel(device) -> None:
    """Raise unless ``device`` runs ``torch._scaled_mm`` e4m3 GEMMs correctly (SM89 or newer)."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"FP8 serving requires a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = str(device)
    if _VERIFIED.get(key):
        return
    capability = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    if capability < (8, 9):
        raise RuntimeError(f"FP8 serving requires compute capability >= 8.9 (Ada/Hopper/Blackwell); "
                           f"{name} is SM{capability[0]}{capability[1]}")
    generator = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(64, 128, device=device, dtype=torch.bfloat16, generator=generator)
    w = torch.randn(96, 128, device=device, dtype=torch.bfloat16, generator=generator) * 0.05
    b = torch.randn(96, device=device, dtype=torch.bfloat16, generator=generator) * 0.1
    try:
        weight_t, weight_scale = quantize_fp8_weight(w)
        out = fp8_linear(x, weight_t, weight_scale, b).float()
    except Exception as error:  # noqa: BLE001 - reported as an explicit unsupported-FP8 error
        raise RuntimeError(f"torch._scaled_mm FP8 self-test failed on {name}: {error}") from error
    reference = F.linear(x.float(), w.float(), b.float())
    relative = float((out - reference).norm() / reference.norm())
    if not torch.isfinite(out).all() or relative > 0.08:
        raise RuntimeError(f"torch._scaled_mm FP8 self-test on {name}: relative error {relative:.3g} > 0.08")
    _VERIFIED[key] = True


class Fp8Linear(nn.Module):
    """Inference-only e4m3 replacement for an ``nn.Linear`` with BF16 output."""

    def __init__(self, linear: nn.Linear, *, static: bool):
        super().__init__()
        if type(linear) is not nn.Linear:
            raise TypeError("Fp8Linear replaces a plain nn.Linear")
        weight = linear.weight
        if weight.dtype != torch.bfloat16 or not weight.is_cuda:
            raise ValueError("Fp8Linear requires a CUDA BF16 weight")
        if any(n % 16 for n in weight.shape):
            raise ValueError(f"Fp8Linear requires 16-aligned features, got {tuple(weight.shape)}")
        if linear.bias is not None and linear.bias.dtype != torch.bfloat16:
            raise ValueError("Fp8Linear requires a BF16 bias")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        packed_t, scale = quantize_fp8_weight(weight)
        self.register_buffer("weight_fp8_t", packed_t, persistent=False)
        self.register_buffer("weight_scale", scale, persistent=False)
        self.register_buffer("act_scale", torch.zeros((), dtype=torch.float32, device=weight.device), persistent=False)
        self.bias = linear.bias  # shared Parameter: unchanged by quantization
        self.static = bool(static)
        self.collecting_scales = False
        self.scale_locked = False

    def extra_repr(self) -> str:
        mode = "static" if self.static else "dynamic"
        return f"in_features={self.in_features}, out_features={self.out_features}, fp8=e4m3, activation={mode}"

    def forward(self, x: Tensor) -> Tensor:
        scale = None
        if self.static:
            if self.collecting_scales:
                scale = activation_scale(x)
                torch.maximum(self.act_scale, scale, out=self.act_scale)
            elif not self.scale_locked:
                raise RuntimeError("Static FP8 activation scales are not calibrated; run calibrate_static_fp8")
            else:
                scale = self.act_scale
        return fp8_linear(x, self.weight_fp8_t, self.weight_scale, self.bias, scale)


class Fp8Quantization:
    """Installed FP8 FFN projections of one architecture; ``restore()`` rolls back exactly."""

    def __init__(self, model: nn.Module, replaced: list, offloaded: list):
        self.model = model
        self._replaced = replaced  # (Sequential, index, original nn.Linear, Fp8Linear)
        self._offloaded = offloaded  # (Parameter, original device)
        self.restored = False

    @property
    def modules(self) -> list[Fp8Linear]:
        return [q for _, _, _, q in self._replaced]

    @property
    def offloaded_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p, _ in self._offloaded)

    def restore(self) -> None:
        if self.restored:
            return
        with torch.no_grad():
            for parameter, device in self._offloaded:
                parameter.data = parameter.data.to(device)
            for sequential, index, original, _ in self._replaced:
                sequential[index] = original
        self._offloaded.clear()
        self._replaced.clear()
        self.restored = True
        self.model._serving_quantized = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def quantize_wan_ffn_fp8(model: nn.Module, *, static: bool, offload_bf16: bool = True) -> Fp8Quantization:
    """Replace every Wan block's ``ffn[0]``/``ffn[2]`` with :class:`Fp8Linear` (in place)."""
    if getattr(model, "_serving_quantized", False):
        raise ValueError("The model is already quantized")
    if model.training:
        raise ValueError("FP8 serving is eval-only; call model.eval() first")
    blocks = model.video_backbone.dit.blocks
    targets = []
    for block in blocks:
        ffn = block.ffn
        if not isinstance(ffn, nn.Sequential) or len(ffn) != 3:
            raise ValueError("Unexpected Wan FFN layout")
        for index in (0, 2):
            linear = ffn[index]
            if type(linear) is not nn.Linear:
                raise ValueError(f"Wan FFN projection is {type(linear).__name__}, expected nn.Linear")
            if linear.weight.dtype != torch.bfloat16 or not linear.weight.is_cuda:
                raise ValueError("FP8 serving requires CUDA BF16 Wan weights")
            if any(n % 16 for n in linear.weight.shape):
                raise ValueError("FP8 serving requires 16-aligned Wan FFN projections")
            targets.append((ffn, index, linear))
    if not targets:
        raise ValueError("No Wan FFN projections to quantize")
    verify_fp8_kernel(targets[0][2].weight.device)
    replaced, offloaded = [], []
    try:
        with torch.no_grad():
            for ffn, index, linear in targets:
                quantized = Fp8Linear(linear, static=static)
                ffn[index] = quantized
                replaced.append((ffn, index, linear, quantized))
            if offload_bf16:
                for _, _, linear, _ in replaced:
                    parameter = linear.weight
                    orig_device = parameter.device
                    parameter.data = parameter.data.to("cpu")
                    offloaded.append((parameter, orig_device))
    except Exception:
        with torch.no_grad():
            for parameter, orig_device in reversed(offloaded):
                parameter.data = parameter.data.to(orig_device)
            for ffn, index, original, _ in reversed(replaced):
                ffn[index] = original
        replaced.clear()
        offloaded.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    model._serving_quantized = True
    if offloaded:
        torch.cuda.empty_cache()
    return Fp8Quantization(model, replaced, offloaded)


__all__ = [
    "FP8_MAX",
    "Fp8Linear",
    "Fp8Quantization",
    "fp8_linear",
    "quantize_fp8_weight",
    "quantize_wan_ffn_fp8",
    "verify_fp8_kernel",
]
