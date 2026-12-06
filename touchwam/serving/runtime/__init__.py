"""Native serving runtime acceleration for TouchWAM / Wan joint architectures.

* :mod:`.context` — per-request ``StepContext`` (padded text + proprio, projections, per-block K/V)
* :mod:`.fold` — lossless load-time folding of the tactile VA-read caps
* :mod:`.fp8` — ``Fp8Linear`` Wan FFN projections (``torch._scaled_mm``, SM89+)
* :mod:`.calibrate` — static FP8 activation-scale calibration
* :mod:`.profiles` — ``attach_serving_runtime(model, "bf16" | "fp8_dynamic" | "fp8_static")``
* :mod:`.bench` — paired latency / VRAM / action+tactile error benchmark against ``bf16``
"""

from .calibrate import calibrate_static_fp8
from .context import StepContext, StepContextBuilder
from .fold import fold_tactile_caps, unfold_tactile_caps
from .fp8 import Fp8Linear, quantize_wan_ffn_fp8, verify_fp8_kernel
from .profiles import PROFILES, ServingRuntime, attach_serving_runtime

__all__ = [
    "PROFILES",
    "Fp8Linear",
    "ServingRuntime",
    "StepContext",
    "StepContextBuilder",
    "attach_serving_runtime",
    "calibrate_static_fp8",
    "fold_tactile_caps",
    "quantize_wan_ffn_fp8",
    "unfold_tactile_caps",
    "verify_fp8_kernel",
]
