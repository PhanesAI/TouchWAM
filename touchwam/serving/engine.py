"""Deploy-side inference engine: the deployment adapter around ``architecture.generate``.

``BaseInferenceEngine`` declares the engine interface; ``JointInferenceEngine``
is the production implementation. The engine translates deploy config +
per-request conditions into ``architecture.generate(...)`` arguments, builds
the denoise schedule, and owns server-lifetime caches (prompt embeddings,
VACE context). The actual denoising loop lives on the model side
(``BaseTouchWAMArchitecture.generate``).
"""

import inspect
import logging
import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Optional

import numpy as np
import torch

from touchwam.serving.contract import ActionContract
from touchwam.serving.denoise_schedule import make_schedule, normalize_denoise_config
from touchwam.models.architectures.base import BaseTouchWAMArchitecture

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE = 32


def deploy_state_valid(conditions: dict):
    """Per-dim validity of the raw deploy state, from either wire field; ``None`` = every finite dim is valid.

    Wire-v2 clients send ``state_valid``; older clients (the DexJoCo client marks the absent left arm of
    single-arm tasks this way) send ``state_mask`` (forwarded by the policy as ``proprio_mask``). Both mean
    the same thing and both serving paths (action contract and legacy normalizer) must honour either one:
    an invalid dim is fed as a masked zero, as the training readers feed it. Disagreeing fields are refused.
    """
    import numpy as np

    observation = conditions.get("observation")
    observation = observation if isinstance(observation, dict) else {}
    valid = next((v for v in (conditions.get("state_valid"), observation.get("state_valid")) if v is not None), None)
    mask = next((v for v in (conditions.get("proprio_mask"), observation.get("state_mask")) if v is not None), None)
    if valid is not None and mask is not None:
        a, b = np.asarray(valid, dtype=bool).reshape(-1), np.asarray(mask, dtype=bool).reshape(-1)
        if a.shape != b.shape or not np.array_equal(a, b):
            raise ValueError("state_valid and state_mask disagree; send one per-dim state validity")
    return valid if valid is not None else mask


class BaseInferenceEngine(ABC):
    """Inference engine base class.

    Concrete engines implement ``generate`` which accepts observation
    conditions and produces video frames and/or action trajectories.

    Args:
        cfg: Hydra config.
        architecture: WAM architecture wrapping the action backbone.
        action_backbone: Optional action backbone reference for implementations that still expose one.
    """

    require_architecture = False

    def __init__(self, cfg, architecture: Optional[BaseTouchWAMArchitecture] = None, action_backbone=None):
        if self.require_architecture and architecture is None:
            raise ValueError("architecture is required")
        self.cfg = cfg
        self.architecture = architecture
        self.action_backbone = action_backbone

    @abstractmethod
    def generate(self, conditions: dict) -> dict:
        """Generate video and/or actions from conditions.

        Args:
            conditions: dict with keys like ``prompt``, ``reference_image``,
                ``context_video``, ``seed``, etc.

        Returns:
            dict with ``video`` (Tensor) and ``actions`` (Tensor).
        """
        ...


class _BoundedPromptEmbedCache(OrderedDict):
    """LRU-bounded dict for ``prompt -> inputs_posi``."""

    def __init__(self, maxsize: int = DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE):
        super().__init__()
        self._maxsize = max(1, int(maxsize))
        self._evict_warned = False

    def __getitem__(self, key: Any) -> Any:
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key: Any, value: Any) -> None:
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self._maxsize:
            # ``OrderedDict.popitem`` retrieves the value through ``self[key]``.
            # Since ``__getitem__`` updates recency, that lookup runs after the
            # key has been removed from the ordering map and raises ``KeyError``.
            # Delete through the base implementation to bypass the override.
            evicted_key = next(iter(self))
            super().__delitem__(evicted_key)
            if not self._evict_warned:
                self._evict_warned = True
                logger.warning("prompt_embed_cache exceeded maxsize=%d; evicted %r", self._maxsize, evicted_key)


class JointInferenceEngine(BaseInferenceEngine):
    """Joint video-action inference engine.

    Wraps the package-native joint generation loop through the
    :class:`BaseInferenceEngine` interface.

    Args:
        cfg: Hydra config (must contain ``cfg.inference``).
        architecture: WAM architecture wrapping the action backbone.
        action_backbone: Optional action backbone reference retained for base-class storage.
    """

    require_architecture = True

    def __init__(
        self,
        cfg,
        architecture: Optional[BaseTouchWAMArchitecture] = None,
        action_backbone=None,
    ):
        super().__init__(cfg, architecture=architecture, action_backbone=action_backbone)
        normalize_denoise_config(getattr(cfg, "inference", None))

        self._architecture_generate_accepts_extra_kwargs: Optional[bool] = None
        self._architecture_generate_kwarg_names: Optional[set[str]] = None
        self._architecture_generate_warned_dropped_kwargs: set[tuple[str, tuple[str, ...]]] = set()
        self._init_optimizations()
        self._init_cfg()
        self._bind_action_contract()
        self._prediction_recorder = None
        recording_root = os.environ.get("TOUCHWAM_PREDICTION_ROOT")
        if recording_root:
            from math import gcd
            from touchwam.serving.prediction_recording import PredictionRecorder

            contract = getattr(self.architecture, "tactile_input_contract", {})
            if contract.get("model_version") != "touchwam_regions_v1" or contract.get("codec") != "tactile_intensity_v1":
                raise ValueError("Prediction capture currently requires a regional intensity TouchWAM checkpoint")
            video_stride = int(getattr(getattr(cfg, "dataloader", None), "video_stride", 4))
            self._prediction_recorder = PredictionRecorder(
                recording_root,
                checkpoint=getattr(self.architecture, "repr_contract", {}).get("checkpoint"),
                region_names=contract["region_names"], fps=contract["fps"],
                video_stride=video_stride,
                inference_horizon=int(getattr(cfg.inference, "inference_horizon", 16)),
                observation_stride=gcd(video_stride, int(contract.get("future_stride", 1))),
            )

    @property
    def action_contract(self) -> Optional[ActionContract]:
        """The checkpoint's :class:`ActionContract` (``None``: legacy normalizer serving)."""
        contract = getattr(getattr(self, "architecture", None), "action_contract", None)
        return contract if isinstance(contract, ActionContract) else None

    def _bind_action_contract(self):
        """With a contract the engine owns (un)normalization: detach a legacy normalizer so the
        chunk is never unnormalized twice, and refuse a chunk longer than a step-wise table."""
        contract = self.action_contract
        if contract is None:
            return
        if getattr(self.architecture, "normalizer", None) is not None:
            logger.info("[contract] Detaching the legacy architecture normalizer; the action contract serves raw actions")
            self.architecture.attach_normalizer(None)
        inf_cfg = getattr(self.cfg, "inference", None)
        num_frames = getattr(inf_cfg, "num_frames", None) if inf_cfg is not None else None
        steps = contract.action_table.steps
        if num_frames is not None and steps is not None and int(num_frames) - 1 > steps:
            raise ValueError(f"inference.num_frames={num_frames} generates {int(num_frames) - 1} actions; the "
                             f"checkpoint's step-wise normalization covers {steps}")

    def observe_prediction_input(self, observation):
        recorder = getattr(self, "_prediction_recorder", None)
        if recorder is not None:
            recorder.observe(observation)

    def flush_predictions(self):
        recorder = getattr(self, "_prediction_recorder", None)
        return recorder.flush() if recorder is not None else {"enabled": False}

    def close_predictions(self):
        recorder = getattr(self, "_prediction_recorder", None)
        if recorder is not None:
            recorder.close()

    def _filter_architecture_generate_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Drop deploy-only kwargs the architecture's generate() cannot consume."""

        if getattr(self, "_architecture_generate_kwarg_names", None) is None:
            params = inspect.signature(self.architecture.generate).parameters
            self._architecture_generate_accepts_extra_kwargs = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            self._architecture_generate_kwarg_names = {
                name
                for name, param in params.items()
                if param.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            }
        if self._architecture_generate_accepts_extra_kwargs:
            return kwargs
        accepted = self._architecture_generate_kwarg_names
        dropped = {name: value for name, value in kwargs.items() if name not in accepted}
        meaningful_dropped = tuple(
            sorted(name for name, value in dropped.items() if not self._is_noop_dropped_generate_kwarg(name, value))
        )
        if meaningful_dropped:
            warned = getattr(self, "_architecture_generate_warned_dropped_kwargs", set())
            architecture_name = type(self.architecture).__name__
            warning_key = (architecture_name, meaningful_dropped)
            if warning_key not in warned:
                warned.add(warning_key)
                self._architecture_generate_warned_dropped_kwargs = warned
                logger.warning(
                    "%s.generate does not accept deploy kwarg(s) %s; dropping them for this request. "
                    "Check deploy config for unsupported features such as CFG on specialized architectures.",
                    architecture_name,
                    ", ".join(meaningful_dropped),
                )
        return {name: value for name, value in kwargs.items() if name in accepted}

    @staticmethod
    def _is_noop_dropped_generate_kwarg(name: str, value: Any) -> bool:
        """Return whether dropping an unsupported deploy kwarg preserves default behavior."""

        if name == "cfg_scale":
            try:
                return float(value) == 1.0
            except (TypeError, ValueError):
                return False
        if name == "cfg_merge":
            return value is False
        if name == "decode_video":
            return value is True
        if name == "profile":
            return value is False
        if name == "vace_cache":
            return not bool(value)
        if name == "prompt_embed_cache":
            # None means the cache was disabled by config — dropping it is a no-op.
            return value is None or (
                isinstance(value, _BoundedPromptEmbedCache)
                and len(value) == 0
                and value._maxsize == DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE
            )
        return value is None

    def _init_optimizations(self):
        """Read cfg.optimization and instantiate optimization components."""
        optimization = getattr(self.cfg, "optimization", None)

        # Legacy DiT velocity cache is unsupported by TouchWAM three-stream inference
        self._dit_cache = None
        if optimization and getattr(optimization, "dit_cache", None):
            dc = optimization.dit_cache
            if getattr(dc, "enabled", False):
                raise ValueError("optimization.dit_cache is not supported in TouchWAM; use serving runtime profiles instead")

        # torch.compile — ActionDiT, Video DiT, VAE
        if optimization and getattr(optimization, "compile", None):
            try:
                self.architecture.apply_compile_optimizations(optimization.compile)
            except Exception as e:
                logger.warning("torch.compile optimization failed, continuing without: %s", e)

        # VAE decode skip
        self._decode_video = True
        if optimization:
            self._decode_video = getattr(optimization, "decode_video", True)

        # Profiling
        self._profile = os.environ.get("WAM_PROFILE", "0") == "1"

        # VACE context cache for closed-loop reuse
        self._vace_cache: dict = {}

        # Prompt-keyed text embedding cache (bounded LRU). enabled: false turns
        # it off entirely: the backbones treat a None cache as "never cache".
        cache_enabled = True
        cache_maxsize = DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE
        if optimization is not None:
            cache_cfg = getattr(optimization, "prompt_embed_cache", None)
            if cache_cfg is not None:
                cache_enabled = bool(getattr(cache_cfg, "enabled", True))
                cache_maxsize = int(getattr(cache_cfg, "maxsize", cache_maxsize))
        prompt_embed_file = getattr(optimization, "prompt_embed_file", None) if optimization is not None else None
        preloaded = {}
        if prompt_embed_file:
            if not cache_enabled:
                raise ValueError("prompt_embed_file requires prompt_embed_cache.enabled=true")
            from touchwam.serving.prompt_embeds import load_prompt_embeds

            backbone = self.architecture.video_backbone
            preloaded = load_prompt_embeds(prompt_embed_file).prompt_cache(device=backbone.device, dtype=backbone.dtype)
            # Without a text encoder an evicted prompt could never come back.
            cache_maxsize = max(cache_maxsize, len(preloaded))
        if cache_enabled:
            self._prompt_embed_cache = _BoundedPromptEmbedCache(maxsize=cache_maxsize)
            for prompt, value in preloaded.items():
                self._prompt_embed_cache[prompt] = value
        else:
            self._prompt_embed_cache = None
            logger.info("prompt_embed_cache disabled by config")

    def _init_cfg(self):
        """Resolve Classifier-Free Guidance from cfg.inference (TI2V backbone only; cfg_scale=1.0 is a no-op).

        The uncond embedding is built by the backbone's live encoder
        (``_build_uncond_context`` → ``text_encoder("")``).
        """
        inf_cfg = getattr(self.cfg, "inference", None)
        self._cfg_scale: float = float(getattr(inf_cfg, "cfg_scale", 1.0)) if inf_cfg else 1.0
        self._cfg_merge: bool = bool(getattr(inf_cfg, "cfg_merge", False)) if inf_cfg else False
        if self._cfg_scale < 1.0:
            raise ValueError(f"inference.cfg_scale must be >= 1.0; got {self._cfg_scale}.")
        if self._cfg_scale > 1.0:
            logger.info("CFG enabled: cfg_scale=%.3f cfg_merge=%s", self._cfg_scale, self._cfg_merge)

    @torch.no_grad()
    def generate(self, conditions: dict) -> dict:
        """Generate video and/or actions from conditions.

        Args:
            conditions: dict with keys:
                - prompt (str): text prompt
                - vace_video (list[PIL.Image], optional): VACE conditioning video (Wan2.1-VACE only)
                - first_frame_image (list[PIL.Image], optional): first frame of the
                  observation window; used as TI2V first-frame condition on Wan2.2-TI2V
                  or as VACE spatial reference on Wan2.1-VACE
                - num_frames (int, optional): raw state/action window length;
                  generated action chunk length is ``num_frames - 1``
                - video_num_frames (int, optional): Wan video length after any
                  training-time video_stride sub-sampling; defaults from cfg,
                  then falls back to ``num_frames``
                - height (int, optional): defaults from cfg
                - width (int, optional): defaults from cfg
                - seed (int, optional): random seed, default 42
                - tiled (bool, optional): tiled VAE decoding, default True
                - input_video_latents (Tensor, optional): precomputed video latents
                - denoise_mode (str, optional): "sync" or "async"; "sync" ignores
                  the three async controls below, including any inherited from cfg,
                  so a request can downgrade to the sync trajectory on its own
                - lead_modality (str, optional): "async" only; "action" or "video"
                - variance_shift_alpha (float, optional): "async" only; lead curve shift
                - linear_offset (float, optional): "async" only; lag start delay
                - denoise_steps (int, optional): override num denoising steps

        Returns:
            dict with ``video`` (list of PIL images or None) and ``actions`` (numpy array).
        """
        inf_cfg = self.cfg.inference

        denoise_mode = conditions.get("denoise_mode", getattr(inf_cfg, "denoise_mode", "sync"))
        denoise_steps = conditions.get("denoise_steps", inf_cfg.denoise_steps)
        lead_modality = conditions.get("lead_modality", getattr(inf_cfg, "lead_modality", "video"))
        variance_shift_alpha = conditions.get("variance_shift_alpha", getattr(inf_cfg, "variance_shift_alpha", 1.0))
        linear_offset = conditions.get("linear_offset", getattr(inf_cfg, "linear_offset", 0.0))
        # Single source of truth for each stream's α-shift is the backbone
        # property — ``action_backbone.shift_action`` and
        # ``video_backbone.shift_video`` — set via the model yaml and saved in
        # the checkpoint, so the training sigma buffer (set by
        # ``init_training_schedulers`` via the same properties) and the
        # inference trajectory match. Deploy carries no independent shift knob.
        # ``conditions[...]`` allows a per-request override (smoke tests /
        # ablations). ``getattr`` guards lightweight stub architectures.
        _ab = getattr(self.architecture, "action_backbone", None)
        shift = conditions.get("shift", getattr(_ab, "shift_action", None) if _ab is not None else None)
        if shift is None:
            shift = 5.0
        _vb = getattr(self.architecture, "video_backbone", None)
        shift_video = conditions.get(
            "shift_video",
            getattr(_vb, "shift_video", None) if _vb is not None else None,
        )

        schedule = make_schedule(
            denoise_mode,
            video_scheduler=self.architecture.video_scheduler,
            action_scheduler=self.architecture.action_scheduler,
            num_steps=denoise_steps,
            shift=shift,
            shift_video=shift_video,
            lead=lead_modality,
            alpha=variance_shift_alpha,
            offset=linear_offset,
        )

        # Reset dit cache for each generation
        if self._dit_cache is not None:
            self._dit_cache.reset()

        # Deploy proprio: array-like in, normalized model-space tensor out.
        contract = self.action_contract
        state = conditions.get("proprio")
        if state is None:
            observation = conditions.get("observation") or {}
            state = observation.get("state") if isinstance(observation, dict) else None
        state_valid = deploy_state_valid(conditions)
        proprio = state
        anchor_raw = None
        history = getattr(self.architecture, "proprio_history_spec", None)
        if history and state is not None:
            # A proprio-history checkpoint receives 1 + lags raw state rows (current state first, flattened by
            # the client); each row is normalized like the single state, the chunk anchor is the current row.
            flat = np.asarray(state, dtype=np.float64).reshape(-1)
            if flat.size % (1 + history["lags"]):
                raise ValueError(f"proprio history needs {1 + history['lags']} state rows, got {flat.size} values")
            state = proprio = flat.reshape(1 + history["lags"], -1)
            if state_valid is not None:
                # One validity per state dim (applied to every row) or one per sent value (rows flattened).
                sv = np.asarray(state_valid, dtype=bool).reshape(-1)
                if sv.size == state.size:
                    state_valid = sv.reshape(state.shape)
                elif sv.size == state.shape[1]:
                    state_valid = np.broadcast_to(sv, state.shape)
                else:
                    raise ValueError(f"state validity has {sv.size} entries for {state.shape[0]} rows of "
                                     f"{state.shape[1]} state dims")
        if contract is not None:
            if state is not None and history:
                rows_valid = [None] * len(state) if state_valid is None else list(state_valid)
                proprio = torch.from_numpy(np.stack([contract.to_model_proprio(row, v)[0]
                                                     for row, v in zip(state, rows_valid)]))
                anchor_raw = contract.anchor_from_state(state[0], rows_valid[0])
            elif state is not None:
                proprio = torch.from_numpy(contract.to_model_proprio(state, state_valid)[0])
                anchor_raw = contract.anchor_from_state(state, state_valid)
            elif contract.is_relative:
                raise ValueError("this checkpoint predicts chunk-relative actions; send the robot state (the anchor)")
        elif proprio is not None:
            if state_valid is not None:
                proprio = self.architecture.normalize_deploy_proprio(proprio, state_mask=state_valid)
            else:
                proprio = self.architecture.normalize_deploy_proprio(proprio)

        action_num_frames = int(conditions.get("num_frames", getattr(inf_cfg, "num_frames", 49)))
        video_num_frames = int(
            conditions.get(
                "video_num_frames",
                getattr(inf_cfg, "video_num_frames", action_num_frames),
            )
        )

        tactile_kwargs = {}
        observation = conditions.get("observation") or {}
        if "tactile_surface_ids" in conditions or "tactile_surface_ids" in observation:
            raise ValueError("surface_id was removed; compose native sensors into unique regions")
        for key in ("tactile_maps", "tactile_valid", "tactile_region_ids", "tactile_layout_present",
                    "tactile_query_mask", "tactile_spatial_valid", "tactile_sensor_ids",
                    "tactile_palm_mode", "tactile_codec", "tactile_observation_maps",
                    "tactile_observation_spatial_valid", "tactile_encoder_ids", "future_tactile_times_s"):
            value = conditions.get(key, observation.get(key))
            if value is not None:
                tactile_kwargs[key] = value
        if tactile_kwargs and not hasattr(self.architecture, "tactile_spec"):
            raise ValueError("Tactile inputs require a TouchWAM checkpoint")

        contract_kwargs = {}
        if contract is not None:
            contract_kwargs["active_action_mask"] = torch.as_tensor(contract.action_active_mask)
            contract_kwargs["unnormalize"] = False
        prefix = conditions.get("action_prefix")
        prefix_length = int(conditions.get("prefix_length") or 0)
        if prefix is not None:
            prefix = np.asarray(prefix, np.float32)
            horizon = action_num_frames - 1
            if prefix.ndim != 2 or prefix.shape[0] != prefix_length or not 0 < prefix_length < horizon:
                raise ValueError(f"action_prefix must be [prefix_length, D] with 0 < prefix_length < {horizon}")
            full = np.zeros((1, horizon, prefix.shape[1]), np.float32)
            full[0, :prefix_length] = prefix
            contract_kwargs.update(action_prefix=torch.from_numpy(full), prefix_length=prefix_length)

        generate_kwargs = self._filter_architecture_generate_kwargs(
            {
                "schedule": schedule,
                "prompt": conditions.get("prompt", ""),
                **tactile_kwargs,
                "vace_video": conditions.get("vace_video", None),
                "first_frame_image": conditions.get("first_frame_image", None),
                "num_frames": video_num_frames,
                "action_num_frames": action_num_frames,
                "height": conditions.get("height", getattr(inf_cfg, "height", 384)),
                "width": conditions.get("width", getattr(inf_cfg, "width", 320)),
                "seed": conditions.get("seed", 42),
                "tiled": conditions.get("tiled", True),
                "input_video_latents": conditions.get("input_video_latents", None),
                "num_inference_steps": denoise_steps,
                "shift": shift,
                "dit_cache": self._dit_cache,
                "decode_video": self._decode_video,
                "profile": self._profile,
                "vace_cache": self._vace_cache,
                "prompt_embed_cache": self._prompt_embed_cache,
                "proprio": proprio,
                "cfg_scale": self._cfg_scale,
                "cfg_merge": self._cfg_merge,
                **contract_kwargs,
            }
        )
        supports_rtc = getattr(self.architecture, "supports_rtc_action_prefix", False) or (
            "action_prefix" in self._architecture_generate_kwarg_names
        )
        if "action_prefix" in contract_kwargs and not supports_rtc:
            raise ValueError(f"{type(self.architecture).__name__}.generate does not take an RTC action_prefix")
        recorder = getattr(self, "_prediction_recorder", None)
        recording = recorder is not None and recorder.context(observation) is not None
        if recording:
            generate_kwargs["return_video_latents"] = True
        result = self.architecture.generate(**generate_kwargs)
        if contract is not None and result.get("actions") is not None:
            result = self._decode_actions(contract, result, anchor_raw)
        if recording:
            recorder.prediction(observation, result)
            # Latents belong to the recorder, not to the action/tactile buffer.
            result.pop("video_latents", None)

        # Attach optimization stats if profiling
        if self._profile and self._dit_cache is not None:
            result["dit_cache_stats"] = self._dit_cache.stats

        return result

    @staticmethod
    def _decode_actions(contract: ActionContract, result: dict, anchor_raw) -> dict:
        """Model chunk -> raw actions, composed ONCE against this request's state (the chunk anchor)."""
        normalized = result["actions"]
        if hasattr(normalized, "detach"):
            normalized = normalized.detach().float().cpu().numpy()
        normalized = np.asarray(normalized, np.float32)
        actions_model, actions_abs = contract.from_model(normalized, anchor_raw, output_space="absolute")
        result = dict(result)
        result.update(actions=actions_abs, actions_abs=actions_abs, actions_model=actions_model,
                      actions_normalized=normalized, anchor_raw=anchor_raw, contract_sha=contract.contract_sha,
                      action_space="absolute")
        return result
