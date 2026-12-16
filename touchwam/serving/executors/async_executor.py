"""Asynchronous inference executor: threaded prefetch overlapping inference with execution.

"Async" is the DreamZero sense (depth-1 background prefetch), not asyncio —
``predict_action`` is synchronous and blocking, same interface as
:class:`SyncInferenceExecutor`. Also hosts :class:`ExecutionConfig` and its
normalize / resolve / CLI helpers (executor-selection config lives next to
its consumer).

Timeline of one prefetch (``d`` = ``inference_delay_steps``)::

    t1 = launch step: the plan in execution has <= d actions left before its horizon.
         The request's state is the anchor of the NEW chunk.  With real-time chunking (RTC),
         the d actions that will run while the model thinks are passed as a frozen prefix:
         contract.to_model_prefix(plan.actions_abs[offset : offset + d], anchor = state(t1)).
    result ready, elapsed = now - t1:
         elapsed <  d   hold: keep executing the old plan until elapsed == d (end of the prefix)
         elapsed == d   switch, skipping the d actions already executed
         elapsed >  d   deadline miss (warning); switch skipping ``elapsed`` actions
    old plan exhausted before the result (offset + elapsed >= its length): block, then switch.

The new plan is composed once, at creation, against ``state(t1)`` -- never against the state
of the step that adopts it.
"""

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Integral
from typing import Optional

import numpy as np
import torch

from touchwam.serving.contract import ActionContract, ChunkPlan, PlanStep
from touchwam.serving.engine import BaseInferenceEngine

logger = logging.getLogger(__name__)

VALID_EXECUTION_MODES = ("sync", "async")
EXECUTION_CLI_NUMERIC_OVERRIDES = ("inference_horizon", "inference_delay_steps")


@dataclass(frozen=True)
class ExecutionConfig:
    """Normalized inference executor config."""

    mode: str = "sync"
    inference_horizon: Optional[int] = None
    inference_delay_steps: Optional[int] = None
    rtc: bool = False

    @property
    def enabled(self) -> bool:
        """True when the async executor is selected."""
        return self.mode == "async"


def _select(cfg, path: str, default=None):
    if cfg is None:
        return default
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.select(cfg, path, default=default)
    except ImportError:
        pass

    cur = cfg
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(part, default)
        else:
            cur = getattr(cur, part, default)
    return cur


def _coerce_optional_int(value, name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped.lstrip("+-").isdigit():
            return int(stripped)
    raise ValueError(f"{name} must be an integer, got {value!r}")


def normalize_execution_config(exec_cfg=None) -> ExecutionConfig:
    """Normalize into :class:`ExecutionConfig`; only "sync"/"async" are accepted."""
    if exec_cfg is None:
        return ExecutionConfig()

    mode = _select(exec_cfg, "mode", default=None)
    mode = "sync" if mode is None else str(mode).strip().lower()
    if mode not in VALID_EXECUTION_MODES:
        raise ValueError(f"Unsupported inference mode {mode!r}; expected one of {VALID_EXECUTION_MODES}")

    inference_horizon = _select(exec_cfg, "inference_horizon", default=None)
    inference_delay_steps = _select(exec_cfg, "inference_delay_steps", default=None)

    inference_horizon = _coerce_optional_int(inference_horizon, "inference_horizon")
    inference_delay_steps = _coerce_optional_int(inference_delay_steps, "inference_delay_steps")

    if inference_horizon is not None and inference_horizon <= 0:
        raise ValueError("inference_horizon must be positive")

    if mode == "sync" and inference_delay_steps is not None:
        raise ValueError("inference_delay_steps requires inference_mode='async'")

    rtc = _select(exec_cfg, "rtc", default=False)
    if rtc is None:
        rtc = False
    if isinstance(rtc, str):
        if rtc.strip().lower() not in ("true", "false"):
            raise ValueError(f"rtc must be a boolean, got {rtc!r}")
        rtc = rtc.strip().lower() == "true"
    if not isinstance(rtc, bool):
        raise ValueError(f"rtc must be a boolean, got {rtc!r}")
    if rtc and mode != "async":
        raise ValueError("real-time chunking (inference.rtc.enabled) requires inference_mode='async'")

    if mode == "async":
        if inference_delay_steps is not None and inference_delay_steps < 0:
            raise ValueError("inference_delay_steps must be non-negative")
        if (
            inference_horizon is not None
            and inference_delay_steps is not None
            and inference_delay_steps >= inference_horizon
        ):
            raise ValueError("inference_delay_steps must be < inference_horizon")

    return ExecutionConfig(
        mode=mode,
        inference_horizon=inference_horizon,
        inference_delay_steps=inference_delay_steps,
        rtc=rtc,
    )


def _arg_value(args, name: str, default=None):
    if isinstance(args, dict):
        return args.get(name, default)
    return getattr(args, name, default)


def apply_execution_cli_overrides(root_cfg, args):
    """Apply inference executor CLI flags to ``cfg.inference`` and validate."""
    from omegaconf import OmegaConf

    inference_mode = _arg_value(args, "inference_mode")
    mode = None
    if inference_mode is not None:
        mode = str(inference_mode).strip().lower()
        if mode not in VALID_EXECUTION_MODES:
            raise ValueError(f"Unsupported inference mode {mode!r}; expected one of {VALID_EXECUTION_MODES}")
        OmegaConf.update(root_cfg, "inference.inference_mode", mode, merge=False)

    inference_horizon = _arg_value(args, "inference_horizon")
    inference_delay_steps = _arg_value(args, "inference_delay_steps")

    # The horizon controls chunk execution in both modes. Only the prefetch
    # delay belongs to the async executor.
    if inference_delay_steps is not None:
        effective_mode = str(_select(root_cfg, "inference.inference_mode", default="sync") or "sync").strip().lower()
        if effective_mode != "async":
            raise ValueError(
                "--inference-delay-steps requires --inference-mode async or inference.inference_mode=async"
            )

    if inference_horizon is not None:
        OmegaConf.update(root_cfg, "inference.inference_horizon", inference_horizon, merge=False)

    if inference_delay_steps is not None:
        OmegaConf.update(root_cfg, "inference.inference_delay_steps", inference_delay_steps, merge=False)

    if mode == "sync":
        # Keep the mode-independent horizon, but clear the async-only delay so
        # an async-tuned yaml can switch to sync with one flag.
        OmegaConf.update(root_cfg, "inference.inference_delay_steps", None, merge=False)
        if _select(root_cfg, "inference.rtc", default=None) is not None:
            OmegaConf.update(root_cfg, "inference.rtc.enabled", False, merge=False)

    if inference_mode is not None or inference_horizon is not None or inference_delay_steps is not None:
        resolve_execution_config(root_cfg)

    return root_cfg


def resolve_execution_config(root_cfg) -> ExecutionConfig:
    """Resolve executor settings from the inference config."""
    exec_cfg = {
        "mode": _select(root_cfg, "inference.inference_mode", default=None),
        "inference_horizon": _select(root_cfg, "inference.inference_horizon", default=None),
        "inference_delay_steps": _select(root_cfg, "inference.inference_delay_steps", default=None),
        "rtc": _select(root_cfg, "inference.rtc.enabled", default=False),
    }
    return normalize_execution_config(exec_cfg)


@dataclass
class _Pending:
    future: Future
    launch_step: int
    launch_offset: int
    delay: int
    prefix_length: int


class AsyncInferenceExecutor:
    """Asynchronous inference executor with a single background worker.

    Args:
        engine: Inference engine to run.
        inference_horizon: Number of actions to execute from each generated
            chunk before switching to a fresh chunk. ``None`` means use the
            generated action horizon.
        inference_delay_steps: Expected inference latency expressed in action
            steps. ``None`` chooses a conservative auto threshold of half the
            resolved inference horizon.
        rtc: Real-time chunking: freeze the actions executed during inference as
            the new chunk's prefix (needs an engine with an action contract), and
            keep the old plan's tail past its horizon as a reserve for a late result.
    """

    def __init__(
        self,
        engine: BaseInferenceEngine,
        inference_horizon: Optional[int] = None,
        inference_delay_steps: Optional[int] = None,
        rtc: bool = False,
    ):
        self.engine = engine
        if inference_horizon is not None and inference_horizon <= 0:
            raise ValueError("inference_horizon must be positive")
        if inference_delay_steps is not None and inference_delay_steps < 0:
            raise ValueError("inference_delay_steps must be non-negative")

        self.inference_horizon = inference_horizon
        self.inference_delay_steps = inference_delay_steps
        self.rtc = bool(rtc)
        self._background_enabled = True

        self._executor = ThreadPoolExecutor(max_workers=1)
        self._plan: Optional[ChunkPlan] = None
        self._cursor = 0
        self._nominal_end = 0
        self._end = 0
        self._pending: Optional[_Pending] = None
        self._last_conditions: Optional[dict] = None
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._action_horizon: Optional[int] = None
        self._resolved_inference_horizon: Optional[int] = inference_horizon
        self._resolved_inference_delay_steps: Optional[int] = inference_delay_steps
        self._current_step = 0
        self._last_skip_steps = 0
        self._deadline_misses = 0
        self._held_adoptions = 0
        self.last_steps: list = []

        self._num_sync_inferences = 0
        self._num_background_inferences = 0

    # ----- compatibility views -----
    @property
    def _action_buffer(self) -> tuple:
        """Actions left in the plan in execution (up to its end)."""
        if self._plan is None:
            return ()
        return tuple(self._plan.actions_abs[self._cursor:self._end])

    @property
    def _pending_future(self) -> Optional[Future]:
        return None if self._pending is None else self._pending.future

    @property
    def _pending_start_step(self) -> Optional[int]:
        return None if self._pending is None else self._pending.launch_step

    @property
    def plan(self) -> Optional[ChunkPlan]:
        return self._plan

    # ----- stepping -----
    def predict_action(self, conditions: dict) -> np.ndarray:
        """Get the next action, starting the next chunk before this horizon ends."""
        return self.predict_step(conditions).action

    def predict_step(self, conditions: dict) -> PlanStep:
        self._last_conditions = conditions

        with self._lock:
            self._adopt_if_ready()
            if self._cursor >= self._end:
                self._refill_buffer(conditions)

            if self._cursor >= self._end:
                raise RuntimeError("Failed to generate actions")

            self._maybe_start_async_inference(conditions)
            step = PlanStep(self._plan, self._cursor)
            self._cursor += 1
            self._current_step += 1

        self.last_steps = [step]
        return step

    def _adopt_if_ready(self):
        """Switch to a finished result once its prefix has been executed (elapsed >= d)."""
        pending = self._pending
        if pending is None or not pending.future.done():
            return
        if self._current_step - pending.launch_step >= pending.delay:
            self._adopt_pending_result()
        elif self._cursor < self._end:
            self._held_adoptions += 1

    def _refill_buffer(self, conditions: dict):
        """Fill the action buffer, waiting for pending inference if needed."""
        if self._pending is not None:
            self._adopt_pending_result()
        else:
            self._generate_now(conditions)

    def _generate_now(self, conditions: dict):
        with torch.no_grad():
            result = self.engine.generate(conditions)
        self._record_sync_inference()
        self._unpack_result(result, created_step=self._current_step)

    def _adopt_pending_result(self):
        """Adopt a pending result and skip actions made stale by elapsed steps."""
        pending = self._pending
        if pending is None:
            return
        try:
            result = pending.future.result()
        finally:
            self._pending = None
        skip_steps = max(0, self._current_step - pending.launch_step)
        if skip_steps > pending.delay:
            self._deadline_misses += 1
            logger.warning(
                "Async inference missed its deadline: ready after %d steps, budget %d (launched at step %d, "
                "offset %d of the old plan); skipping %d actions of the new chunk",
                skip_steps, pending.delay, pending.launch_step, pending.launch_offset, skip_steps)
        self._unpack_result(result, skip_steps=skip_steps, created_step=pending.launch_step)

    def _unpack_result(self, result: dict, skip_steps: int = 0, created_step: Optional[int] = None):
        """Make the inference result the plan in execution, starting at ``skip_steps``."""
        plan = ChunkPlan.from_result(result, created_step=self._current_step if created_step is None else created_step)
        action_horizon = plan.horizon

        inference_horizon = self._resolve_inference_horizon(action_horizon)
        inference_delay_steps = self._resolve_inference_delay_steps(inference_horizon)

        self._action_horizon = action_horizon
        self._resolved_inference_horizon = inference_horizon
        self._resolved_inference_delay_steps = inference_delay_steps
        self._last_skip_steps = int(skip_steps)
        start = int(skip_steps)
        nominal_end = min(action_horizon, start + inference_horizon)
        if start >= action_horizon:
            if self._last_conditions is None:
                raise RuntimeError(f"Async inference result is stale: skip_steps={start}, action_horizon={action_horizon}")
            logger.warning("Async inference result is stale (skip_steps=%d >= horizon %d); replanning synchronously",
                           start, action_horizon)
            self._generate_now(self._last_conditions)
            return
        self._plan = plan
        self._cursor = start
        self._nominal_end = nominal_end
        # RTC keeps the tail past the horizon as a reserve: a late result does not stall the robot
        # while the old plan still has actions (they stay anchored to the old request's state).
        self._end = action_horizon if self.rtc else nominal_end

    def _resolve_inference_horizon(self, action_horizon: int) -> int:
        inference_horizon = self.inference_horizon if self.inference_horizon is not None else action_horizon
        if inference_horizon > action_horizon:
            raise ValueError(f"inference_horizon ({inference_horizon}) must be <= action horizon ({action_horizon})")
        return inference_horizon

    def _resolve_inference_delay_steps(self, inference_horizon: int) -> int:
        if self.inference_delay_steps is None:
            return max(0, inference_horizon // 2)
        if self.inference_delay_steps >= inference_horizon:
            raise ValueError("inference_delay_steps must be < inference_horizon")
        return self.inference_delay_steps

    def _maybe_start_async_inference(self, conditions: dict):
        if not self._background_enabled or self._pending is not None:
            return
        if self._resolved_inference_delay_steps is None:
            return
        lead_time_steps = self._resolved_inference_delay_steps
        if self._nominal_end - self._cursor <= lead_time_steps:
            self._start_async_inference(conditions)

    def _rtc_prefix(self, conditions: dict, delay: int):
        """The actions that run during inference, re-anchored to this request's state, in model space."""
        plan = self._plan
        n = min(delay, plan.horizon - self._cursor)
        if n <= 0:
            return None
        contract = getattr(self.engine, "action_contract", None)
        if not isinstance(contract, ActionContract):
            raise ValueError("real-time chunking needs an engine with an action contract")
        repr_contract = getattr(getattr(self.engine, "architecture", None), "repr_contract", None) or {}
        if not contract.is_relative and repr_contract.get("action_space") == "chunk_relative":
            # The checkpoint predicts chunk-relative targets but its contract describes them as absolute
            # (e.g. DexJoCo phase 2, action_space=relative): the executed prefix would be fed back without
            # re-anchoring and clipped with the wrong table. Refuse instead of conditioning on wrong values.
            raise ValueError("real-time chunking needs a chunk_relative action contract for this checkpoint; "
                             "its contract is absolute while it predicts chunk-relative actions")
        observation = conditions.get("observation") or {}
        state = conditions.get("proprio")
        if state is None:
            state = observation.get("state")
        from touchwam.serving.engine import deploy_state_valid

        state_valid = deploy_state_valid(conditions)
        anchor = None
        if contract.is_relative:
            if state is None:
                raise ValueError("RTC with a chunk-relative contract needs the robot state of the launch step")
            anchor = contract.anchor_from_state(state, state_valid)
        return contract.to_model_prefix(plan.actions_abs[self._cursor:self._cursor + n], anchor)

    def _start_async_inference(self, conditions: dict):
        """Start inference in the background thread pool."""
        delay = int(self._resolved_inference_delay_steps)
        request = conditions
        prefix_length = 0
        if self.rtc and delay > 0:
            prefix = self._rtc_prefix(conditions, delay)
            if prefix is not None:
                prefix_length = int(len(prefix))
                request = dict(conditions, action_prefix=prefix, prefix_length=prefix_length)

        def _infer():
            with torch.no_grad():
                result = self.engine.generate(request)
            self._record_background_inference()
            return result

        self._pending = _Pending(future=self._executor.submit(_infer), launch_step=self._current_step,
                                 launch_offset=self._cursor, delay=delay, prefix_length=prefix_length)

    def _record_sync_inference(self):
        with self._stats_lock:
            self._num_sync_inferences += 1

    def _record_background_inference(self):
        with self._stats_lock:
            self._num_background_inferences += 1

    def reset(self):
        """Clear buffers and cancel pending inference. Call between episodes."""
        with self._lock:
            self._plan = None
            self._cursor = self._nominal_end = self._end = 0
            if self._pending is not None:
                future = self._pending.future
                self._pending = None
                if not future.cancel():
                    try:
                        future.result()
                    except Exception as exc:
                        logger.debug("Discarding failed async inference during reset: %s", exc)
            self._last_conditions = None
            self._current_step = 0
            self._last_skip_steps = 0
            self.last_steps = []

    def shutdown(self):
        """Clean up the thread pool."""
        self.reset()
        self._executor.shutdown(wait=True)

    @property
    def stats(self) -> dict:
        """Return scheduling statistics."""
        with self._lock:
            buffer_size = max(0, self._end - self._cursor) if self._plan is not None else 0
            pending = self._pending is not None
            pending_start_step = None if self._pending is None else self._pending.launch_step
            current_step = self._current_step
            action_horizon = self._action_horizon
            inference_horizon = self._resolved_inference_horizon
            inference_delay_steps = self.inference_delay_steps
            resolved_inference_delay_steps = self._resolved_inference_delay_steps
            last_skip_steps = self._last_skip_steps
            deadline_misses = self._deadline_misses
            chunk_id = None if self._plan is None else self._plan.chunk_id
        with self._stats_lock:
            num_sync_inferences = self._num_sync_inferences
            num_background_inferences = self._num_background_inferences
        return {
            "num_inferences": num_sync_inferences + num_background_inferences,
            "num_sync_inferences": num_sync_inferences,
            "num_background_inferences": num_background_inferences,
            "buffer_size": buffer_size,
            "pending": pending,
            "pending_start_step": pending_start_step,
            "current_step": current_step,
            "action_horizon": action_horizon,
            "inference_horizon": inference_horizon,
            "inference_delay_steps": inference_delay_steps,
            "resolved_inference_delay_steps": resolved_inference_delay_steps,
            "lead_time_steps": resolved_inference_delay_steps,
            "last_skip_steps": last_skip_steps,
            "deadline_misses": deadline_misses,
            "rtc": self.rtc,
            "chunk_id": chunk_id,
        }
