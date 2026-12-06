"""WAM policy facade: one obs→action entry point over the two executors.

``TouchWAMPolicy`` is the seam between the server (which hands it preprocessed
observations) and the execution mechanism (which schedules engine calls):

- sync mode (default): :class:`SyncInferenceExecutor` — blocking
  buffer-and-replan with a bounded execution horizon.
- async mode: :class:`AsyncInferenceExecutor` — double-buffered background
  inference overlapping generation with execution.

The executor is chosen once at construction from the normalized async
config; per-step dispatch is plain delegation.
"""

import numpy as np

from touchwam.serving.contract import OUTPUT_SPACES, ActionContract
from touchwam.serving.engine import BaseInferenceEngine
from touchwam.serving.executors import (
    AsyncInferenceExecutor,
    SyncInferenceExecutor,
    normalize_execution_config,
)


class TouchWAMPolicy:
    """Unified policy facade over the sync / async execution mechanisms.

    Args:
        engine: Inference engine that generates action chunks.
        cfg: Root config, retained for policy-level consumers.
        execution_config: ExecutionConfig-like. ``inference_horizon`` applies
            to both modes; ``inference_delay_steps`` applies only to async.
    """

    def __init__(self, engine: BaseInferenceEngine, cfg, execution_config=None):
        self.cfg = cfg
        self.engine = engine

        self._execution_config = normalize_execution_config(execution_config)
        self._async = self._execution_config.enabled
        if self._async:
            if self._execution_config.rtc and self.action_contract is None:
                raise ValueError("real-time chunking (inference.rtc.enabled) needs a checkpoint served through an "
                                 "action contract")
            self._executor = AsyncInferenceExecutor(
                engine=engine,
                inference_horizon=self._execution_config.inference_horizon,
                inference_delay_steps=self._execution_config.inference_delay_steps,
                rtc=self._execution_config.rtc,
            )
        else:
            self._executor = SyncInferenceExecutor(
                engine=engine,
                inference_horizon=self._execution_config.inference_horizon,
            )

    def predict_action(self, obs: dict) -> np.ndarray:
        """Return the next action for the given (already preprocessed) observation.

        The final legality projection for two-point command dims
        (``architecture.binary_command_dims``, from the CKPT's dataloader.binary_action_dims) runs
        HERE — after all executor arithmetic. The normalizer already emits exact ±1 for those dims,
        and this final boundary also protects engines or checkpoints that emit
        values between the two legal commands. Threshold 0.5 preserves the
        downstream command contract for the WS server and direct consumers.
        """
        return self._project(self._executor.predict_action(self._build_conditions(obs)))

    def predict_chunk(self, obs: dict) -> np.ndarray:
        """Return all actions up to the next replan, shape ``(steps, action_dim)``.

        Same actions and same replanning points as calling ``predict_action`` once per step;
        the caller executes them and sends its next observation when they run out.
        """
        if self._async:
            raise ValueError("Chunk responses require synchronous execution")
        return self._project(self._executor.predict_chunk(self._build_conditions(obs)))

    @property
    def action_contract(self):
        contract = getattr(self.engine, "action_contract", None)
        return contract if isinstance(contract, ActionContract) else None

    @property
    def served_action_space(self) -> str:
        """Default output space bound at load time from the training cfg (``repr_contract``)."""
        repr_contract = getattr(getattr(self.engine, "architecture", None), "repr_contract", None) or {}
        return repr_contract.get("action_space", "absolute")

    def predict(self, obs: dict, *, take_chunk: bool = False, output_space: str = "absolute") -> dict:
        """Wire-level prediction: the next action (or the chunk up to the next replan) plus its provenance.

        ``output_space="absolute"`` returns the actions composed at chunk creation (the default and the
        only space of a legacy checkpoint); ``"model"`` returns the unnormalized actions in the
        checkpoint's representation (relative pose blocks of a ``chunk_relative`` contract).
        """
        if output_space not in OUTPUT_SPACES:
            raise ValueError(f"output_space must be one of {OUTPUT_SPACES}, got {output_space!r}")
        conditions = self._build_conditions(obs)
        if take_chunk:
            if self._async:
                raise ValueError("Chunk responses require synchronous execution")
            steps = self._executor.predict_chunk_steps(conditions)
        else:
            steps = [self._executor.predict_step(conditions)]
        plan = steps[0].plan
        actions = self._project(np.stack([np.asarray(plan.actions(output_space)[s.index]) for s in steps]))
        contract = self.action_contract
        if contract is not None and contract.is_relative:
            # The server composed the chunk; "model" asks for the uncomposed relative targets.
            space = contract.representation if output_space == "model" else "absolute"
        else:
            # Nothing is composed here: report what the checkpoint predicts (e.g. chunk-relative
            # eef_base_delta / DexJoCo relative EEF) so a client never executes deltas as poses.
            space = self.served_action_space
        return {
            "action": actions[0],
            "actions": actions if take_chunk else None,
            "action_space": space,
            "chunk_id": plan.chunk_id,
            "chunk_offset": int(steps[0].index),
            "contract_sha": None if contract is None else contract.contract_sha,
        }

    def _project(self, action) -> np.ndarray:
        dims = getattr(getattr(self.engine, "architecture", None), "binary_command_dims", ()) or ()
        if dims:
            action = np.array(action)
            for d in dims:
                if d >= action.shape[-1]:
                    raise ValueError(
                        f"binary_command_dims includes {d} but the action is {action.shape[-1]}-D; "
                        "the ckpt config and the served action width disagree."
                    )
                action[..., d] = np.where(action[..., d] > 0.5, 1.0, -1.0)
        return action

    def reset(self):
        """Clear executor state between episodes."""
        self._executor.reset()

    def get_tactile_prediction(self):
        """Maps from the same sync plan as the returned action, including its index."""
        if self._async:
            raise ValueError("Tactile prediction responses currently require synchronous execution")
        return self._executor.tactile_prediction

    def shutdown(self):
        """Release executor resources (background threads in async mode)."""
        self._executor.shutdown()

    def _build_conditions(self, obs: dict) -> dict:
        """Assemble inference conditions from the current observation.

        Populates the engine-facing fields (``first_frame_image``,
        ``prompt``) from the server-preprocessed observation so the
        pipeline receives images without any further client-side work.
        """
        conditions = {
            "observation": obs,
        }
        img = obs.get("image")
        if img is not None:
            # Single first frame — pipeline expects list[PIL.Image]
            conditions["first_frame_image"] = [img]
        if obs.get("prompt"):
            conditions["prompt"] = obs["prompt"]
        if "state" in obs and obs["state"] is not None:
            conditions["proprio"] = obs["state"]
            if obs.get("state_valid") is not None:
                conditions["state_valid"] = obs["state_valid"]
        if "state_mask" in obs and obs["state_mask"] is not None:
            conditions["proprio_mask"] = obs["state_mask"]
        return conditions
