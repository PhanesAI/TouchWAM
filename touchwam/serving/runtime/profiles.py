"""Serving profiles: one call to attach, one ``close()`` to roll back.

=============  ==========================================================================
profile        what is attached
=============  ==========================================================================
``bf16``       StepContext (per-request text/proprio K/V) + folded tactile caps + GraphedStep
``fp8_dynamic`` ``bf16`` + dynamic-scale FP8 Wan FFN projections (+ BF16 weights offloaded)
``fp8_static``  ``bf16`` + calibrated static-scale FP8 Wan FFN projections (+ offload)
=============  ==========================================================================

``GraphedStep`` (``touchwam.cuda_graph``) is the only graph mechanism: a profile never adds
``torch.compile(mode="reduce-overhead")`` (its own CUDA graphs would nest inside the
captured step), and attaching refuses a model that carries such a compiled loop. The
profile name, the calibration hash and the RoPE precision are part of the graph signature,
so attaching, recalibrating or closing a profile always captures a fresh graph.

Usage::

    with attach_serving_runtime(model, "fp8_static", calibration_fn=calibration_cases):
        result = model.generate(**request)
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .calibrate import calibrate_static_fp8, drop_cuda_graph
from .context import DEFAULT_MAX_TEXT_LEN, StepContext, StepContextBuilder
from .fold import fold_tactile_caps, unfold_tactile_caps
from .fp8 import Fp8Quantization, quantize_wan_ffn_fp8


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    fp8: Optional[str] = None  # None | "dynamic" | "static"
    description: str = ""


PROFILES: dict[str, ProfileSpec] = {
    "bf16": ProfileSpec("bf16", None, "StepContext + folded tactile caps + GraphedStep"),
    "fp8_dynamic": ProfileSpec("fp8_dynamic", "dynamic", "bf16 + dynamic FP8 Wan FFN (+ BF16 offload)"),
    "fp8_static": ProfileSpec("fp8_static", "static", "bf16 + calibrated static FP8 Wan FFN (+ BF16 offload)"),
}

# Request-varying values that the denoising forward never reads. Leaving them in the step
# inputs would put them in the graph signature (a recapture per prompt or seed).
REQUEST_ONLY_KEYS = frozenset({
    "prompt", "seed", "rand_device", "num_inference_steps", "noise",
    "context", "context_mask", "seq_lens", "proprio", "_proprio_sample_mask",
    "uncond_context", "uncond_context_mask",
})


def resolve_architecture(model_or_engine) -> nn.Module:
    if isinstance(model_or_engine, nn.Module):
        return model_or_engine
    model = getattr(model_or_engine, "architecture", None)
    if not isinstance(model, nn.Module):
        raise TypeError("Expected an architecture (nn.Module) or an engine with .architecture")
    return model


class ServingRuntime:
    """Handle of an attached profile. ``close()`` (or leaving the ``with`` block) rolls back."""

    def __init__(self, model: nn.Module, spec: ProfileSpec, *, max_text_len: Optional[int], rope_impl: Optional[str]):
        self.model = model
        self.spec = spec
        self.rope_impl = rope_impl
        self.builder = StepContextBuilder(model, max_text_len=max_text_len)
        self.quantization: Optional[Fp8Quantization] = None
        self.folded_blocks = 0
        self.closed = False
        self._previous_rope_impl = getattr(model.video_backbone.dit, "rope_impl", None)
        self._rope_changed = False

    @property
    def profile(self) -> str:
        return self.spec.name

    @property
    def calibration_hash(self) -> Optional[str]:
        return self.model.__dict__.get("_serving_calibration_hash")

    def graph_key(self) -> tuple:
        """Part of the GraphedStep signature: a different profile/calibration/RoPE recaptures."""
        dit = self.model.video_backbone.dit
        return ("serving", self.spec.name, self.calibration_hash, getattr(dit, "rope_impl", None))

    def build_step_context(self, shared: Mapping, proprio=None) -> StepContext:
        return self.builder.build(
            shared["context"], shared.get("context_mask"), proprio=proprio, seq_lens=shared.get("seq_lens"))

    @staticmethod
    def step_inputs(shared: Mapping, step_context: StepContext) -> dict:
        inputs = {k: v for k, v in shared.items() if k not in REQUEST_ONLY_KEYS}
        inputs["step_context"] = step_context
        return inputs

    def _attach(self, *, offload_bf16: bool, calibration_fn, calibration_requests: int) -> None:
        model = self.model
        drop_cuda_graph(model)
        if self.rope_impl is not None:
            model.video_backbone.dit.set_rope_impl(self.rope_impl)
            self._rope_changed = True
        self.folded_blocks = fold_tactile_caps(model)
        model._serving_runtime = self
        if self.spec.fp8 is not None:
            self.quantization = quantize_wan_ffn_fp8(model, static=self.spec.fp8 == "static", offload_bf16=offload_bf16)
        if self.spec.fp8 == "static":
            calibrate_static_fp8(model, calibration_fn, calibration_requests=calibration_requests)

    def close(self) -> None:
        if self.closed:
            return
        model = self.model
        try:
            drop_cuda_graph(model)
            if self.quantization is not None:
                self.quantization.restore()
            for key in ("_serving_calibration_hash", "_serving_graph_suspended"):
                model.__dict__.pop(key, None)
            if self.folded_blocks:
                unfold_tactile_caps(model)
            if self._rope_changed:
                model.video_backbone.dit.set_rope_impl(self._previous_rope_impl)
            self.builder.release()
        finally:
            if model.__dict__.get("_serving_runtime") is self:
                del model.__dict__["_serving_runtime"]
            self.closed = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        state = "closed" if self.closed else "attached"
        return f"ServingRuntime(profile={self.spec.name!r}, {state}, calibration={self.calibration_hash})"


def attach_serving_runtime(
    model_or_engine,
    profile: str = "bf16",
    *,
    calibration_requests: int = 3,
    calibration_fn: Callable[[int], object] | Iterable[Mapping] | None = None,
    offload_bf16: bool = True,
    rope_impl: Optional[str] = None,
    max_text_len: Optional[int] = DEFAULT_MAX_TEXT_LEN,
) -> ServingRuntime:
    """Attach ``profile`` to an eval architecture (or an engine's ``.architecture``).

    ``fp8_static`` needs ``calibration_fn``: ``callable(i)`` running request ``i``, or a list of
    ``generate()`` kwargs; ``calibration_requests`` of them run eagerly through the quantized
    model before the scales are locked.
    """
    model = resolve_architecture(model_or_engine)
    if profile not in PROFILES:
        raise ValueError(f"Unknown serving profile {profile!r}; choose from {sorted(PROFILES)}")
    spec = PROFILES[profile]
    if isinstance(calibration_requests, bool) or not isinstance(calibration_requests, int) or calibration_requests < 1:
        raise ValueError("calibration_requests must be a positive integer")
    if model.training:
        raise ValueError("Set the architecture to eval() before attaching a serving runtime")
    if model.__dict__.get("_serving_runtime") is not None:
        raise ValueError("A serving runtime is already attached; close() it first")
    if getattr(model, "_compiled_mot_run_joint_loop", None) is not None:
        raise ValueError("A torch.compile'd joint loop is installed; GraphedStep must be the only graph mechanism")
    if spec.fp8 == "static" and calibration_fn is None:
        raise ValueError("fp8_static needs calibration_fn (callable(i) or a list of generate() kwargs)")
    runtime = ServingRuntime(model, spec, max_text_len=max_text_len, rope_impl=rope_impl)
    try:
        runtime._attach(offload_bf16=offload_bf16, calibration_fn=calibration_fn,
                        calibration_requests=calibration_requests)
    except Exception:
        runtime.close()
        raise
    return runtime


__all__ = ["PROFILES", "REQUEST_ONLY_KEYS", "ProfileSpec", "ServingRuntime", "attach_serving_runtime",
           "resolve_architecture"]
