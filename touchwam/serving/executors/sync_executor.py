"""Synchronous inference executor: buffer-and-replan over engine chunks.

The default execution mode. Generates an action chunk when the executable
buffer runs out and returns one action per control step. If
``inference_horizon`` is shorter than the generated chunk, the unused tail is
discarded rather than mixed into later predictions.

Every chunk becomes a :class:`~touchwam.serving.contract.ChunkPlan` when it is
generated (its absolute actions were composed against the state of the request
that produced it); the buffer holds :class:`PlanStep` entries (plan + index),
so callers can report the chunk id / offset or the model-space actions of what
they execute.

Mirrors :class:`AsyncInferenceExecutor`'s interface
(``predict_action(conditions)`` / ``reset()`` / ``shutdown()``) so
:class:`~touchwam.serving.policy.TouchWAMPolicy` can pick either executor at
construction time.
"""

from collections import deque
from typing import Optional
from uuid import uuid4

import numpy as np

from touchwam.serving.contract import ChunkPlan, PlanStep
from touchwam.serving.engine import BaseInferenceEngine


class SyncInferenceExecutor:
    """Receding-horizon execution of engine-generated action chunks.

    Args:
        engine: Inference engine that generates action chunks.
        inference_horizon: Number of actions to execute before re-generating.
            ``None`` means consume the full chunk (greedy).
    """

    def __init__(
        self,
        engine: BaseInferenceEngine,
        inference_horizon: Optional[int] = None,
    ):
        self.engine = engine
        if inference_horizon is not None and inference_horizon <= 0:
            raise ValueError("inference_horizon must be positive")
        self.inference_horizon = inference_horizon

        self._action_buffer: deque = deque()
        self.tactile_prediction = None
        self._chunk_action_index = -1
        self._step = 0
        self.plan: Optional[ChunkPlan] = None
        self.last_steps: list = []

    def predict_action(self, conditions: dict) -> np.ndarray:
        """Pop the next action, regenerating after the configured horizon."""
        return self.predict_step(conditions).action

    def predict_step(self, conditions: dict) -> PlanStep:
        """Like :meth:`predict_action`, returning the plan and index of the action."""
        if len(self._action_buffer) == 0:
            self._generate_and_enqueue(conditions)

        step = self._action_buffer.popleft()
        self._chunk_action_index += 1
        self._step += 1
        if self.tactile_prediction is not None:
            self.tactile_prediction["action_index"] = self._chunk_action_index
        self.last_steps = [step]
        return step

    def predict_chunk(self, conditions: dict) -> np.ndarray:
        """Return every action still to be executed and leave the buffer empty.

        A caller that executes the chunk itself (a simulator that only observes at chunk
        boundaries) gets the same actions ``predict_action`` would hand out one by one:
        inference runs only when nothing is buffered, and the next call infers again.
        """
        return np.stack([np.asarray(step.action) for step in self.predict_chunk_steps(conditions)])

    def predict_chunk_steps(self, conditions: dict) -> list:
        if len(self._action_buffer) == 0:
            self._generate_and_enqueue(conditions)
        steps = list(self._action_buffer)
        self._chunk_action_index += len(steps)
        self._step += len(steps)
        self._action_buffer.clear()
        if self.tactile_prediction is not None:
            self.tactile_prediction["action_index"] = self._chunk_action_index
        self.last_steps = steps
        return steps

    def _generate_and_enqueue(self, conditions: dict):
        """Run inference and keep only the executable action horizon."""
        result = self.engine.generate(conditions)
        plan = ChunkPlan.from_result(result, created_step=self._step)
        chunk_len = plan.horizon

        inference_horizon = self.inference_horizon if self.inference_horizon is not None else chunk_len
        if inference_horizon > chunk_len:
            raise ValueError(f"inference_horizon ({inference_horizon}) must be <= action horizon ({chunk_len})")

        self.plan = plan
        self._action_buffer.clear()
        self._action_buffer.extend(PlanStep(plan, i) for i in range(inference_horizon))
        self._chunk_action_index = -1
        tactile = {key: value for key, value in result.items()
                   if key.startswith(("future_tactile_", "tactile_"))}
        self.tactile_prediction = None
        if tactile:
            self.tactile_prediction = dict(
                prediction_id=uuid4().hex,
                observation_timestamp_s=(conditions.get("observation") or {}).get("timestamp_s"),
                **tactile,
            )

    def reset(self):
        """Clear state between episodes."""
        self._action_buffer.clear()
        self.tactile_prediction = None
        self._chunk_action_index = -1
        self._step = 0
        self.plan = None
        self.last_steps = []

    def shutdown(self):
        """No background resources; present for executor-interface symmetry."""
