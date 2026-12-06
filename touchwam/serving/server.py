"""WebSocket policy server for real-time robot deployment.

Provides a network-accessible policy server that wraps TouchWAMPolicy with
receding-horizon execution. Robot controllers connect over a single
persistent WebSocket.

The client is thin on purpose: it sends per-camera lossless PNGs plus the
task prompt. Image composition and resize happen server-side, driven by the
saved training config (``cfg.dataloader.multiview`` / ``camera_layout`` /
``height`` / ``width``). The server is prompt-agnostic — it forwards the prompt
to the model verbatim; each benchmark client owns whatever prompt template its
checkpoints were trained with.

Protocol (unified — same shape for single-view and multi-view checkpoints):
    Client → {
        "type": "obs",
        "images": {
            "head_camera":        <base64_png>,       # required; carries the view
                                                      # training's target_camera referred to
            "left_wrist_camera":  <base64_png>|null,  # optional
            "right_wrist_camera": <base64_png>|null   # optional
        },
        "prompt": "<prompt fed to the model verbatim>",
        "state":  [floats],                            # optional proprio (raw)
        # wire v2 (all optional, additive):
        "protocol_version": 2,
        "state_valid":  [bools],                       # per raw state dim; invalid -> masked, NaN anchor
        "output_space": "absolute" | "model",          # default absolute; "model" needs protocol_version >= 2
        "contract_sha": "<sha256>"                     # refuse unless it equals the server's contract
    }

Server-side behavior:
- ``multiview=False``: ignores wrist fields, crop+resize ``head_camera``.
- ``multiview=True``:  black-fills missing/None wrists, then composes the
  L-shape layout defined by ``camera_layout``.
- ``prompt`` is forwarded to the model verbatim (no server-side wrapping).

Messages:
    obs   → {"type": "action", "action": [floats], "step": int, "latency_ms": float,
             "action_space": "absolute" | "chunk_relative", "chunk_id": str, "chunk_offset": int,
             "contract_sha": str | null}
    reset → {"type": "reset_ack"}
    ping  → {"type": "pong", "protocol_version": 2, "action_contract": {...} | null, ...}
    error → {"type": "error", "code": str, "message": "<what went wrong>"}

Actions are absolute raw targets by default: a chunk-relative checkpoint's chunk is composed once, when
it is generated, against the ``state`` of the request that produced it (the chunk anchor).
Checkpoints served without a ``chunk_relative`` action contract (e.g. DexJoCo phase-2 relative EEF,
UniVTAC ``eef_base_delta``) are not composed on the server: their responses and the PONG carry
``"action_space": "chunk_relative"`` and the client composes the chunk against its anchor state.

Usage:
    server = PolicyServer(engine, cfg)
    server.run(host="0.0.0.0", port=8848)
"""

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from touchwam.serving.obs_preprocess import ObsPreprocessor, ObsValidationError

logger = logging.getLogger(__name__)

# --- WebSocket message protocol (single source of truth for the server) ---
# Benchmark clients keep their own mirror in benchmarks/utils/transport.py;
# these string values are a frozen wire contract and must never change.
# Client -> server
OBS = "obs"
RESET = "reset"
PING = "ping"
# Server -> client
ACTION = "action"
RESET_ACK = "reset_ack"
PONG = "pong"
ERROR = "error"
# Error codes (the "code" field of an ERROR message)
ERR_UNKNOWN_TYPE = "unknown_message_type"
ERR_OBS_VALIDATION = "obs_validation_error"
ERR_INTERNAL = "internal_error"
ERR_PROTOCOL = "protocol_error"
ERR_CONTRACT_MISMATCH = "contract_mismatch"
PROTOCOL_VERSION = 2

# Cap for a single obs message. A multi-camera base64 frame can exceed the
# 1 MB websockets default, so lift it for the obs stream.
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


class WireContractError(ValueError):
    """A request the wire contract refuses (protocol too old for the request, contract mismatch)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _infer_video_num_frames(dl) -> int:
    """Return the video frame count seen by Wan after dataloader sub-sampling."""
    from omegaconf import OmegaConf

    raw_frames = int(OmegaConf.select(dl, "num_frames", default=33))
    # These native readers sample 9 RGB frames from 33 raw rows internally;
    # their saved configs may omit the generic video_stride field.
    native_bench2dex = OmegaConf.select(dl, "type") in ("bench2dex_touchwam_native", "bench2dex_touchwam_phase2", "bench2dex_exec_va", "dexjoco_phase2")
    video_stride = int(OmegaConf.select(dl, "video_stride", default=4 if native_bench2dex else 1) or 1)
    if video_stride <= 0:
        video_stride = 1
    return (raw_frames - 1) // video_stride + 1


def _normalize_compile_enabled_in_cfg(cfg) -> None:
    """Keep package and script entrypoints aligned on compile-enabled validation."""
    from omegaconf import OmegaConf

    from touchwam.models.compile_options import compile_enabled, normalize_compile_enabled

    enabled = OmegaConf.select(cfg, "optimization.compile.enabled", default=None)
    if enabled is not None:
        OmegaConf.update(cfg, "optimization.compile.enabled", normalize_compile_enabled(enabled), merge=False)
        return
    compile_cfg = OmegaConf.select(cfg, "optimization.compile", default=None)
    if compile_cfg is not None:
        OmegaConf.update(cfg, "optimization.compile.enabled", compile_enabled(compile_cfg, strict=True), merge=False)


def _apply_compile_enabled_override(cfg, compile_enabled: Optional[bool]) -> None:
    """Apply a CLI compile-enabled override, then normalize the config."""
    from omegaconf import OmegaConf

    if compile_enabled is not None:
        OmegaConf.update(cfg, "optimization.compile.enabled", compile_enabled, merge=False)
    _normalize_compile_enabled_in_cfg(cfg)


def _normalize_compile_enabled_arg(value: str) -> bool:
    from touchwam.models.compile_options import normalize_compile_enabled

    try:
        return normalize_compile_enabled(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


class PolicyServer:
    """WebSocket policy server for WAM deployment.

    Args:
        engine: Inference engine (BaseInferenceEngine).
        cfg: Config with policy and server settings.
    """

    def __init__(self, engine, cfg, readiness_token: str | None = None):
        self.engine = engine
        self.cfg = cfg
        self.readiness_token = readiness_token

        # Lazy imports at init time to validate availability
        self._policy = None
        self._request_count = 0
        self._total_latency = 0.0

    def _init_policy(self):
        """Initialize the receding-horizon policy."""
        if self._policy is not None:
            return

        from touchwam.serving.executors import resolve_execution_config
        from touchwam.serving.policy import TouchWAMPolicy

        execution_config = resolve_execution_config(self.cfg)
        self._policy = TouchWAMPolicy(
            engine=self.engine,
            cfg=self.cfg,
            execution_config=execution_config,
        )

        # Resolve obs preprocessing config from the saved checkpoint cfg so every
        # predict() validates + preprocesses without re-reading it per request.
        self._obs_preprocessor = ObsPreprocessor.from_cfg(self.cfg, self.engine)
        d = self._obs_preprocessor
        logger.info(
            "[obs] View config: multiview=%s, camera_layout=%s, canvas=%dx%d",
            d.multiview,
            d.camera_layout if d.multiview else "[unused]",
            d.img_height,
            d.img_width,
        )

    def _ckpt_contract(self) -> dict:
        """Representation-contract fields advertised in the PONG for client-side validation.

        Source is ``architecture.repr_contract`` — bound by ``load_model`` to the TRAINING cfg
        BEFORE ``merge_deploy_cfg`` (where deploy overrides win). Reading the merged ``self.cfg``
        here would let a deploy yaml carrying stray ``dataloader.*`` keys make the PONG advertise
        values the architecture isn't using (its normalizer/binary dims were built from the
        training cfg) — re-opening exactly the silent mismatch the handshake exists to kill.
        Engines without an architecture (or pre-contract load paths) advertise nothing — clients
        then apply their old-server compatibility rules.
        """
        contract = getattr(getattr(self.engine, "architecture", None), "repr_contract", None)
        result = dict(contract) if contract else {}
        tactile = getattr(getattr(self.engine, "architecture", None), "tactile_input_contract", None)
        if tactile is not None:
            result["tactile"] = tactile
        return result

    def _pong_payload(self) -> dict:
        """Return checkpoint compatibility plus optional launch ownership."""

        result = self._ckpt_contract()
        if self.readiness_token is not None:
            result["readiness_token"] = self.readiness_token
        return result

    def _action_contract(self):
        from touchwam.serving.contract import ActionContract

        contract = getattr(getattr(self, "engine", None), "action_contract", None)
        if contract is None:
            contract = getattr(getattr(getattr(self, "engine", None), "architecture", None), "action_contract", None)
        return contract if isinstance(contract, ActionContract) else None

    def _pong_message(self) -> dict:
        """PONG: checkpoint contract, wire protocol version and the action-contract summary."""
        contract = self._action_contract()
        return {"type": PONG, **self._pong_payload(), "protocol_version": PROTOCOL_VERSION,
                "action_contract": None if contract is None else contract.public_summary()}

    def _wire_request(self, obs: dict) -> tuple:
        """Validate the wire-v2 fields; return ``(obs without them, output_space)``.

        Hard gates: a non-absolute output needs a client that declared protocol_version >= 2; a client
        that names a contract digest must name the server's; a contract that requires per-dim state
        validity refuses a request without it.
        """
        obs = dict(obs)
        version = obs.pop("protocol_version", 1)
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise WireContractError(ERR_PROTOCOL, f"protocol_version must be a positive integer, got {version!r}")
        output_space = obs.pop("output_space", "absolute")
        if output_space not in ("absolute", "model"):
            raise WireContractError(ERR_PROTOCOL, f"output_space must be 'absolute' or 'model', got {output_space!r}")
        if output_space != "absolute" and version < 2:
            raise WireContractError(ERR_PROTOCOL, f"output_space={output_space!r} requires protocol_version >= 2; "
                                    "a v1 client only receives absolute actions")
        contract = self._action_contract()
        if version < 2 and contract is not None and contract.is_relative:
            raise WireContractError(
                ERR_PROTOCOL,
                "this checkpoint predicts chunk-relative actions; a legacy v1 client would double-apply "
                "relative actions on top of server-composed absolute actions. Upgrade the client to "
                "protocol_version >= 2 and declare output_space ('absolute' or 'model') and contract_sha",
            )
        client_sha = obs.pop("contract_sha", None)
        server_sha = None if contract is None else contract.contract_sha
        if client_sha is not None and client_sha != server_sha:
            raise WireContractError(ERR_CONTRACT_MISMATCH, f"client expects action contract {client_sha}, this server "
                                    f"serves {server_sha}; refusing to send actions under another contract")
        valid = obs.get("state_valid")
        if valid is not None:
            arr = np.asarray(valid)
            if arr.ndim != 1 or arr.dtype.kind not in "bi" or (arr.dtype.kind == "i" and not np.isin(arr, (0, 1)).all()):
                raise WireContractError(ERR_PROTOCOL, "state_valid must be a flat list of booleans")
            obs["state_valid"] = arr.astype(bool)
        elif contract is not None and contract.state_valid_required and obs.get("state") is not None:
            raise WireContractError(ERR_PROTOCOL, "this checkpoint's action contract requires state_valid with the state")
        return obs, output_space

    def predict(self, obs: dict) -> dict:
        """Synchronous prediction for a single observation.

        Args:
            obs: Observation dict with ``images`` (dict of camera name →
                base64 image / bytes / PIL.Image, with ``head_camera`` required
                and ``left_wrist_camera`` / ``right_wrist_camera`` optional),
                the ``prompt`` (str, forwarded to the model verbatim), and
                optional ``state`` (list of floats). Server does all image
                preprocessing internally; prompt wrapping is the client's job.

        Returns:
            dict with "action" (list of floats in physical units),
            "step", "latency_ms". With ``take_chunk: true`` in the observation the
            response also carries "actions": every action up to the next replan, which
            the client executes itself before sending another observation.
        """
        self._init_policy()
        t0 = time.monotonic()
        # Wire gates run before anything advances the executor.
        obs, output_space = self._wire_request(obs)

        take_chunk = obs.get("take_chunk", False)
        if not isinstance(take_chunk, bool):
            raise ValueError("take_chunk must be boolean")
        if take_chunk:
            obs = {key: value for key, value in obs.items() if key != "take_chunk"}

        include_tactile = obs.get("include_tactile", False)
        if not isinstance(include_tactile, bool):
            raise ValueError("include_tactile must be boolean")
        if include_tactile:
            # Validate support before advancing the action executor.
            self._policy.get_tactile_prediction()

        if "bench2dex_tactile_v1" in obs:
            from touchwam.tactile.bench2dex_online import unpack_observation

            obs = dict(obs)
            packet = obs.pop("bench2dex_tactile_v1")
            fields = unpack_observation(packet, self._ckpt_contract().get("tactile", {}))
            if any(k.startswith("tactile_") for k in obs):
                raise ValueError("Do not mix native Bench2Dex packets with explicit tactile fields")
            obs.update(fields)
        if "dexjoco_tactile_v1" in obs:
            from touchwam.dexjoco_tactile import unpack_dexjoco_tactile_packet

            obs = dict(obs)
            packet = obs.pop("dexjoco_tactile_v1")
            fields = unpack_dexjoco_tactile_packet(packet, self._ckpt_contract().get("tactile", {}))
            if any(k.startswith("tactile_") for k in obs):
                raise ValueError("Do not mix native DexJoCo tactile packets with explicit tactile fields")
            obs.update(fields)
        obs = self._obs_preprocessor.preprocess(obs)
        observe = getattr(getattr(self, "engine", None), "observe_prediction_input", None)
        if observe is not None:
            observe(obs)
        if take_chunk and include_tactile:
            raise ValueError("take_chunk cannot be combined with include_tactile")
        prediction = self._policy.predict(obs, take_chunk=take_chunk, output_space=output_space)

        latency_ms = (time.monotonic() - t0) * 1000
        self._request_count += 1
        self._total_latency += latency_ms

        response = {
            "action": np.asarray(prediction["action"]).tolist(),
            "step": self._request_count,
            "latency_ms": round(latency_ms, 2),
            "action_space": prediction["action_space"],
            "chunk_id": prediction["chunk_id"],
            "chunk_offset": int(prediction["chunk_offset"]),
            "contract_sha": prediction["contract_sha"],
        }
        if take_chunk:
            response["actions"] = np.asarray(prediction["actions"]).tolist()
        if include_tactile:
            prediction = self._policy.get_tactile_prediction()
            response["tactile"] = None if prediction is None else {
                key: value.tolist() if hasattr(value, "tolist") else value
                for key, value in prediction.items()
            }
        return response

    def reset(self):
        """Reset policy state."""
        flush = getattr(getattr(self, "engine", None), "flush_predictions", None)
        if flush is not None:
            flush()
        if self._policy is not None:
            self._policy.reset()
        self._request_count = 0
        if (getattr(self, "cfg", None) or {}).get("optimization", {}).get("release_cuda_cache_on_reset", False):
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._total_latency = 0.0

    def shutdown(self):
        """Clean up async resources."""
        if self._policy is not None:
            self._policy.shutdown()

    def run(self, host: str = "0.0.0.0", port: int = 8848):
        """Start the WebSocket policy server.

        One persistent listener accepts obs / reset / ping messages up to
        ``MAX_MESSAGE_BYTES`` so multi-camera payloads above the 1 MB default
        aren't rejected.
        """
        try:
            import websockets
        except ImportError:
            raise ImportError("Server dependency required. Install with:\n  pip install websockets")

        self._init_policy()

        async def ws_handler(websocket):
            """Handle WebSocket connections."""
            logger.info("Client connected: %s", websocket.remote_address)
            try:
                async for message in websocket:
                    try:
                        data = json.loads(message)
                        msg_type = data.get("type", OBS)

                        if msg_type == RESET:
                            self.reset()
                            await websocket.send(json.dumps({"type": RESET_ACK}))
                        elif msg_type == OBS:
                            result = self.predict(data)
                            result["type"] = ACTION
                            await websocket.send(json.dumps(result))
                        elif msg_type == PING:
                            await websocket.send(json.dumps(self._pong_message()))
                        elif msg_type == "flush_predictions":
                            result = self.engine.flush_predictions()
                            await websocket.send(json.dumps({"type": "predictions_flushed", **result}))
                        else:
                            await websocket.send(
                                json.dumps(
                                    {
                                        "type": ERROR,
                                        "code": ERR_UNKNOWN_TYPE,
                                        "message": f"Unknown message type: {msg_type}",
                                    }
                                )
                            )
                    except WireContractError as e:
                        logger.info("[wire] refused: %s", e)
                        await websocket.send(json.dumps({"type": ERROR, "code": e.code, "message": str(e)}))
                    except ObsValidationError as e:
                        # Client-side mistake: bad payload shape / missing cameras / bad base64.
                        # Logged at INFO so it doesn't look like a server crash.
                        logger.info("[obs] validation failed: %s", e)
                        await websocket.send(
                            json.dumps(
                                {
                                    "type": ERROR,
                                    "code": ERR_OBS_VALIDATION,
                                    "message": str(e),
                                }
                            )
                        )
                    except Exception as e:
                        logger.exception("Error processing message")
                        await websocket.send(
                            json.dumps(
                                {
                                    "type": ERROR,
                                    "code": ERR_INTERNAL,
                                    "message": str(e),
                                }
                            )
                        )
            except websockets.exceptions.ConnectionClosed:
                logger.info("Client disconnected")

        async def serve():
            # ping_interval=None: slow inference (notably torch.compile warmup on
            # the first request) blocks this event loop past the 20s default ping
            # deadline; keepalive pings would drop the connection mid-inference.
            async with websockets.serve(ws_handler, host, port, max_size=MAX_MESSAGE_BYTES, ping_interval=None):
                logger.info("WebSocket server started on ws://%s:%d", host, port)
                await asyncio.Future()  # run forever

        logger.info("Starting PolicyServer: ws://%s:%d", host, port)
        try:
            asyncio.run(serve())
        finally:
            close = getattr(getattr(self, "engine", None), "close_predictions", None)
            if close is not None:
                close()


def merge_deploy_cfg(training_cfg, deploy_cfg):
    """Fill inference frame/resolution fallbacks from the training dataloader,
    then merge deploy overrides on top of the training config (deploy wins).

    ``inference.num_frames`` stays the raw action/state window (actions returned
    = num_frames - 1); ``inference.video_num_frames`` is the Wan video length
    after ``dataloader.video_stride`` sub-sampling.
    """
    from omegaconf import OmegaConf

    deploy_cfg = deploy_cfg if deploy_cfg is not None else OmegaConf.create({})
    dl = OmegaConf.select(training_cfg, "dataloader", default=None)
    if dl is not None:
        inf = OmegaConf.select(deploy_cfg, "inference", default=OmegaConf.create({}))
        if OmegaConf.select(inf, "num_frames", default=None) is None:
            OmegaConf.update(inf, "num_frames", OmegaConf.select(dl, "num_frames", default=33), merge=False)
        if OmegaConf.select(inf, "video_num_frames", default=None) is None:
            OmegaConf.update(inf, "video_num_frames", _infer_video_num_frames(dl), merge=False)
        if OmegaConf.select(inf, "height", default=None) is None:
            OmegaConf.update(inf, "height", OmegaConf.select(dl, "height", default=384), merge=False)
        if OmegaConf.select(inf, "width", default=None) is None:
            OmegaConf.update(inf, "width", OmegaConf.select(dl, "width", default=320), merge=False)
        OmegaConf.update(deploy_cfg, "inference", inf, merge=True)
    return OmegaConf.merge(training_cfg, deploy_cfg)


def build_server_from_config(
    cfg,
    ckpt_dir: str,
    device: str = "cuda",
    ckpt_name: Optional[str] = None,
    readiness_token: str | None = None,
):
    """Build a PolicyServer from a self-contained checkpoint directory.

    Single construction path shared by both entrypoints (``scripts/deploy.py``
    and ``touchwam-serve``): load the checkpoint (``config.yaml`` +
    ``checkpoint_step_*.safetensors``), merge deploy-side overrides on top via
    :func:`merge_deploy_cfg`, build the engine, and wrap it in a PolicyServer.
    """
    from omegaconf import OmegaConf

    from touchwam.serving import JointInferenceEngine
    from touchwam.serving.model_loader import load_from_checkpoint_dir

    deploy_cfg = cfg if cfg is not None else OmegaConf.create({})
    _validate_inference_config(deploy_cfg)
    _normalize_compile_enabled_in_cfg(deploy_cfg)
    source = OmegaConf.select(deploy_cfg, "normalization_source", default=None)
    loader_kwargs = {"normalization_source": source} if source is not None else {}
    for key in ("statistics_group", "embodiment", "action_contract"):
        value = OmegaConf.select(deploy_cfg, key, default=None)
        if value is not None:
            loader_kwargs[key] = OmegaConf.to_container(value) if OmegaConf.is_config(value) else value
    prompt_embed_file = OmegaConf.select(deploy_cfg, "optimization.prompt_embed_file", default=None)
    if prompt_embed_file is not None:
        from touchwam.serving.prompt_embeds import resolve_prompt_embed_path

        OmegaConf.update(
            deploy_cfg,
            "optimization.prompt_embed_file",
            str(resolve_prompt_embed_path(prompt_embed_file, ckpt_dir)),
        )
    for option in ("text_encoder_device", "offload_vae_decoder", "prompt_embed_file"):
        value = OmegaConf.select(deploy_cfg, "optimization." + option, default=None)
        if value is not None:
            loader_kwargs[option] = value
    training_cfg, architecture = load_from_checkpoint_dir(ckpt_dir, device=device, ckpt_name=ckpt_name, **loader_kwargs)
    merged = merge_deploy_cfg(training_cfg, deploy_cfg)
    engine = JointInferenceEngine(cfg=merged, architecture=architecture)
    return PolicyServer(engine=engine, cfg=merged, readiness_token=readiness_token)


_HALF_PRECISION_CUDA_ONLY = " (CUDA fp16/bf16 only; torch_sdpa otherwise)"
_CUDA_ONLY = " (CUDA only; torch_sdpa otherwise)"

# Backends that run their fused kernel only for some inputs and quietly fall back to SDPA for the
# rest, keyed by the restriction to report. The two subsystems spell them differently -- the Wan
# paths use the ATTENTION_IMPLEMENTATION spelling, the ActionDiT closures are named after their
# _BACKEND_MAP key (see touchwam/models/action_backbone/components.py) -- and the two namespaces are
# kept apart deliberately: ATTENTION_IMPLEMENTATION is an open set, so one flat table would let
# "_flash2" arrive through the env var and be annotated as though it were a real Wan backend.
_WAN_BACKENDS = {
    "flash_attention_3": _HALF_PRECISION_CUDA_ONLY,
    "flash_attention_2": _HALF_PRECISION_CUDA_ONLY,
    "sage_attention": _HALF_PRECISION_CUDA_ONLY,
    "xformers": _CUDA_ONLY,
}
_ACTION_BACKENDS = {
    "_flash3": _HALF_PRECISION_CUDA_ONLY,
    "_flash2": _HALF_PRECISION_CUDA_ONLY,
    "_sage": _HALF_PRECISION_CUDA_ONLY,
    "_xformers": _CUDA_ONLY,
}


def _qualify_backend(name: str, known: dict) -> str:
    """Annotate a backend name with the inputs its fused kernel actually serves.

    ``known`` is the table for the calling subsystem's namespace, so a name is only
    annotated where it means something. Anything unlisted is reported as-is: that
    covers plain SDPA, which has no restriction to report, and any unrecognized
    DIFFSYNTH_ATTENTION_IMPLEMENTATION value, which attention_forward also runs as
    plain SDPA — neither should be labelled with a restriction it does not have.
    """
    return f"{name}{known[name]}" if name in known else name


def _log_attention_backends(logger):
    """Log which attention backend is active for each subsystem.

    Not a pure logger call: imports below trigger flash/sage availability
    probes; invoke only after the heavy imports have already been paid for.
    """
    lines = ["Attention backend diagnostics:"]

    # --- ActionDiT backend (components.py, lazy, env: WAM_ATTENTION_IMPL) ---
    try:
        from touchwam.models.action_backbone.components import get_attention_fn

        fn = get_attention_fn()
        name = fn.__name__ if hasattr(fn, "__name__") else repr(fn)
        lines.append(f"  ActionDiT          : {_qualify_backend(name, _ACTION_BACKENDS)}")
    except Exception as e:
        lines.append(f"  ActionDiT          : ERROR ({e})")

    # --- Video DiT backend (Wan first-class path, checked at import time, no env var) ---
    try:
        import touchwam.third_party.wan.models.dit as _vdit

        lines.append(f"  Video DiT          : {_qualify_backend(_vdit.fused_backend_name(), _WAN_BACKENDS)}")
    except Exception as e:
        lines.append(f"  Video DiT          : ERROR ({e})")

    # --- Wan shared core backend (attention.py, env: DIFFSYNTH_ATTENTION_IMPLEMENTATION) ---
    try:
        from touchwam.third_party.wan.shared.core.attention.attention import ATTENTION_IMPLEMENTATION

        lines.append(f"  Wan shared core    : {_qualify_backend(ATTENTION_IMPLEMENTATION, _WAN_BACKENDS)}")
    except Exception as e:
        lines.append(f"  Wan shared core    : ERROR ({e})")

    logger.info("\n".join(lines))


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start the TouchWAM policy server. Base config from configs/deploy.yaml; CLI overrides it."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config. Defaults to configs/deploy.yaml from the repo root.",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default=None,
        help="Checkpoint directory (config.yaml + checkpoint_step_*.safetensors). "
        "Falls back to checkpoint_path in the deploy yaml.",
    )
    parser.add_argument(
        "--ckpt-name",
        type=str,
        default=None,
        help="Specific checkpoint filename (default: latest checkpoint_step_*.safetensors)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device (default: device from the deploy yaml, else cuda).",
    )
    parser.add_argument("--normalization-source", type=str, default=None,
                        help="Robot source name from a mixture checkpoint, e.g. agibot or sharpa.")
    parser.add_argument("--statistics-group", type=str, default=None,
                        help="Statistics group (robot_type@fps, or '*') of a multi-group checkpoint; overrides the "
                             "refusal of an embodiment the checkpoint has no group for.")
    parser.add_argument("--embodiment", type=str, default=None,
                        help="robot_type@fps of the served robot; selects its statistics group (unseen -> refused).")
    parser.add_argument("--action-contract", choices=("auto", "required", "off"), default=None,
                        help="Serve through the checkpoint's action contract (auto), require it, or use the legacy "
                             "normalizer for absolute checkpoints (off).")
    parser.add_argument("--host", type=str, default=None, help="WebSocket bind host override.")
    parser.add_argument("--port", type=int, default=None, help="WebSocket port override.")
    parser.add_argument("--readiness-token", help=argparse.SUPPRESS)
    parser.add_argument(
        "--denoise-steps",
        type=int,
        default=None,
        dest="denoise_steps",
        help="Override inference.denoise_steps",
    )
    parser.add_argument(
        "--denoise-mode",
        type=str,
        choices=["sync", "async"],
        default=None,
        dest="denoise_mode",
        help="Override inference.denoise_mode trajectory (separate from inference_mode).",
    )
    parser.add_argument(
        "--lead-modality",
        type=str,
        choices=["action", "video"],
        default=None,
        dest="lead_modality",
        help="Override inference.lead_modality (async denoising only).",
    )
    parser.add_argument(
        "--variance-shift-alpha",
        type=float,
        default=None,
        dest="variance_shift_alpha",
        help="Override inference.variance_shift_alpha (async denoising only, >= 1).",
    )
    parser.add_argument(
        "--linear-offset",
        type=float,
        default=None,
        dest="linear_offset",
        help="Override inference.linear_offset (async denoising only, 0 <= value < 1).",
    )
    parser.add_argument(
        "--compile-enabled",
        type=_normalize_compile_enabled_arg,
        default=None,
        help="Enable architecture-specific compile fast paths: true or false.",
    )
    parser.add_argument(
        "--inference-mode",
        choices=("sync", "async"),
        default=None,
        dest="inference_mode",
        help="Override inference.inference_mode executor (separate from denoise_mode).",
    )
    parser.add_argument(
        "--inference-horizon",
        type=int,
        default=None,
        dest="inference_horizon",
        help="Override inference.inference_horizon (actions executed per generated chunk in both modes).",
    )
    parser.add_argument(
        "--inference-delay-steps",
        type=int,
        default=None,
        dest="inference_delay_steps",
        help="Override inference.inference_delay_steps (async only).",
    )
    parser.add_argument(
        "--profile",
        choices=("none", "bf16", "fp8_dynamic", "fp8_static"),
        default=None,
        help="Serving acceleration profile (none, bf16, fp8_dynamic, fp8_static).",
    )
    parser.add_argument(
        "--calibration-requests",
        type=int,
        default=3,
        help="Warmup calibration requests for fp8_static profile (default: 3).",
    )
    parser.add_argument(
        "--rope-impl",
        choices=("fp64", "fp32"),
        default=None,
        help="Optional per-model RoPE precision override when a serving profile is attached.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Additional OmegaConf dotlist overrides, e.g. inference.denoise_steps=10",
    )
    return parser


def _apply_execution_cli_overrides(cfg, args):
    """Apply inference executor CLI flags to the deploy config."""
    from touchwam.serving.executors import apply_execution_cli_overrides

    return apply_execution_cli_overrides(cfg, args)


def _validate_denoise_config(cfg):
    """Validate denoising settings and warn when ``async`` is a no-op."""
    from omegaconf import OmegaConf

    from touchwam.serving.denoise_schedule import denoise_async_is_noop, normalize_denoise_config

    resolved = normalize_denoise_config(OmegaConf.select(cfg, "inference", default=None))
    if denoise_async_is_noop(resolved):
        logger.warning(
            "inference.denoise_mode='async' with variance_shift_alpha=%s and linear_offset=%s "
            "reproduces the sync trajectory bit-for-bit; set variance_shift_alpha > 1 and/or "
            "linear_offset > 0 for the schedule to actually shift.",
            resolved.variance_shift_alpha,
            resolved.linear_offset,
        )
    return resolved


def _validate_inference_config(cfg):
    """Validate denoising and executor settings before model loading."""
    from touchwam.serving.executors import resolve_execution_config

    _validate_denoise_config(cfg)
    resolve_execution_config(cfg)


def _load_deploy_yaml(config_path: Optional[str] = None):
    """Load the deploy yaml (Hydra defaults list stripped) as the base config."""
    from omegaconf import OmegaConf

    project_root = Path(__file__).resolve().parent.parent.parent
    if config_path:
        path = Path(config_path)
    else:
        repo_path = project_root / "configs" / "deploy.yaml"
        pkg_path = Path(__file__).resolve().parent / "default_deploy.yaml"
        path = repo_path if repo_path.is_file() else pkg_path
    cfg = OmegaConf.load(path)
    if "defaults" in cfg:
        OmegaConf.update(cfg, "defaults", OmegaConf.create([]), merge=False)
    return cfg


def _apply_inference_overrides(cfg, args):
    """Apply denoising CLI flags and validate the resulting config."""
    from omegaconf import OmegaConf

    from touchwam.serving.denoise_schedule import DenoiseConfig

    if args.denoise_steps is not None:
        OmegaConf.update(cfg, "inference.denoise_steps", args.denoise_steps, merge=False)
    if args.denoise_mode is not None:
        OmegaConf.update(cfg, "inference.denoise_mode", args.denoise_mode, merge=False)

    defaults = DenoiseConfig()
    async_controls = (
        ("lead_modality", "--lead-modality", defaults.lead_modality),
        ("variance_shift_alpha", "--variance-shift-alpha", defaults.variance_shift_alpha),
        ("linear_offset", "--linear-offset", defaults.linear_offset),
    )
    mode = str(OmegaConf.select(cfg, "inference.denoise_mode", default=defaults.denoise_mode)).strip().lower()
    # Compare against the default instead of testing flag presence, so the CLI
    # is no stricter than the identical value written in the yaml — the flags
    # stay safe to emit unconditionally from a wrapper script.
    conflicting = [flag for name, flag, default in async_controls if getattr(args, name, None) not in (None, default)]
    if conflicting and mode != "async":
        verb = "requires" if len(conflicting) == 1 else "require"
        raise ValueError(f"{', '.join(conflicting)} {verb} --denoise-mode async or inference.denoise_mode=async")

    for name, _flag, _default in async_controls:
        value = getattr(args, name, None)
        if value is not None:
            OmegaConf.update(cfg, f"inference.{name}", value, merge=False)

    if args.denoise_mode == "sync":
        # An explicit switch down to sync resets its dependents rather than
        # erroring on values the yaml already holds: running the sync baseline
        # against an async-tuned deploy is the A/B people ask for most, and
        # `--denoise-mode` is documented as a same-name override of the yaml.
        for name, _flag, default in async_controls:
            OmegaConf.update(cfg, f"inference.{name}", default, merge=False)

    _validate_denoise_config(cfg)
    return cfg


def resolve_deploy_args(args):
    """Resolve native deploy config and checkpoint without loading a model."""
    from omegaconf import OmegaConf

    cfg = _load_deploy_yaml(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    if getattr(args, "normalization_source", None) is not None:
        OmegaConf.update(cfg, "normalization_source", args.normalization_source, force_add=True)
    for name in ("statistics_group", "embodiment", "action_contract"):
        if getattr(args, name, None) is not None:
            OmegaConf.update(cfg, name, getattr(args, name), force_add=True)

    cfg = _apply_inference_overrides(cfg, args)
    cfg = _apply_execution_cli_overrides(cfg, args)
    _validate_inference_config(cfg)
    _apply_compile_enabled_override(cfg, args.compile_enabled)

    # Checkpoint dir: CLI --ckpt-dir > checkpoint_path in the deploy yaml.
    ckpt_dir = args.ckpt_dir
    if ckpt_dir is None:
        yaml_ckpt = OmegaConf.select(cfg, "checkpoint_path", default=None)
        if yaml_ckpt:
            ckpt_dir = str(yaml_ckpt)
            logging.getLogger("deploy").info("Using checkpoint from deploy yaml: %s", ckpt_dir)
        else:
            raise ValueError("--ckpt-dir is required (or set checkpoint_path in the deploy yaml)")

    return cfg, ckpt_dir


def _build_static_fp8_calibration_fn(engine):
    """Build a deterministic calibration runner for ``--profile fp8_static`` on ``server.py``."""
    from PIL import Image

    inf_cfg = getattr(engine.cfg, "inference", None)
    height = int(getattr(inf_cfg, "height", 384) or 384)
    width = int(getattr(inf_cfg, "width", 320) or 320)
    num_frames = int(getattr(inf_cfg, "num_frames", 33) or 33)
    video_num_frames = int(getattr(inf_cfg, "video_num_frames", num_frames) or num_frames)
    denoise_steps = max(1, int(getattr(inf_cfg, "denoise_steps", 4) or 4))

    arch = engine.architecture
    contract = getattr(engine, "action_contract", None)
    tactile_contract = getattr(arch, "tactile_input_contract", None) or {}
    tactile_spec = getattr(arch, "tactile_spec", None)
    # Preloaded prompt embed caches (e.g. Bench2Dex where text_encoder was released) only know
    # their cached prompt strings; reuse them so calibration never fails on an unknown prompt.
    cached_prompts = list(getattr(engine, "_prompt_embed_cache", None) or ())

    def _run_calibration_request(idx: int):
        rng = np.random.default_rng(10_000 + int(idx))
        frame = Image.fromarray(rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8))
        prompt = cached_prompts[int(idx) % len(cached_prompts)] if cached_prompts else f"calibration request {idx}"
        conditions: dict = {
            "prompt": prompt,
            "first_frame_image": [frame],
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "video_num_frames": video_num_frames,
            "denoise_steps": denoise_steps,
            "denoise_mode": "sync",
            "seed": 42 + int(idx),
        }
        if contract is not None:
            state = np.zeros(contract.state_raw_dim, dtype=np.float32)
            # Fill valid identity rotations for any relative pose blocks so SE(3) stays well-conditioned.
            for b in getattr(contract, "anchor_blocks", ()) or ():
                if b + 9 <= state.shape[0]:
                    state[b + 3 : b + 9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            conditions["proprio"] = state
            if contract.state_valid_required:
                conditions["state_valid"] = np.ones(contract.state_raw_dim, dtype=bool)
        elif getattr(arch, "uses_proprioception", False) or getattr(arch, "use_proprioception", False):
            state_dim = int(getattr(arch, "state_dim", getattr(arch, "action_dim", 0)) or 0)
            if state_dim > 0:
                conditions["proprio"] = np.zeros(state_dim, dtype=np.float32)

        if tactile_spec is not None:
            import torch

            region_names = list(tactile_contract.get("region_names") or tactile_spec.get("region_names") or ())
            n_regions = len(region_names)
            if n_regions > 0:
                history_frames = int(tactile_spec.get("history", tactile_spec.get("history_frames", 2)))
                if hasattr(arch, "touch_v2") and hasattr(arch, "_codec_name"):
                    codec = arch.touch_v2.get_codec(arch._codec_name())
                    channels = int(codec.channels)
                    map_size = int(codec.map_size)
                else:
                    channels = int(tactile_spec.get("channels", 1))
                    map_size = int(tactile_spec.get("map_size", 8))

                conditions["tactile_maps"] = torch.zeros(
                    (1, history_frames, n_regions, channels, map_size, map_size), dtype=torch.float32
                )
                conditions["tactile_valid"] = torch.ones((1, history_frames, n_regions), dtype=torch.bool)
                conditions["tactile_layout_present"] = torch.ones((1, n_regions), dtype=torch.bool)
                region_ids = tactile_contract.get("region_ids")
                if region_ids is not None:
                    conditions["tactile_region_ids"] = torch.tensor([list(region_ids)], dtype=torch.long)
                else:
                    conditions["tactile_region_ids"] = torch.arange(n_regions, dtype=torch.long).unsqueeze(0)

                obs_enc = tactile_spec.get("observation_encoder")
                if obs_enc:
                    sensors = list(obs_enc.get("sensors") or ())
                    chosen_encoder_idx = 0

                    if obs_enc.get("kind") == "unified_tactile_v1":
                        # Prefer a sensor with finite latent statistics if the encoder is attached.
                        obs_mod = getattr(getattr(arch, "touch_v2", None), "observation_encoder", None)
                        latent_mean = getattr(obs_mod, "latent_mean", None)
                        if latent_mean is not None:
                            for idx_s in range(len(sensors)):
                                if bool(torch.isfinite(latent_mean[idx_s]).all()):
                                    chosen_encoder_idx = idx_s
                                    break
                        sensor = sensors[chosen_encoder_idx] if sensors else {}
                        if sensor.get("kind") == "points":
                            from touchwam.tactile_encoder.model import ELEMENT_CHANNELS

                            obs_c, obs_h, obs_w = len(ELEMENT_CHANNELS), 1, 1
                        elif sensor.get("kind") == "matrix" and sensor.get("input_shape"):
                            obs_h, obs_w = (int(sensor["input_shape"][0]), int(sensor["input_shape"][1]))
                            obs_c = 1
                        else:
                            from touchwam.tactile_encoder.model import IMAGE_SIZE

                            obs_h = obs_w = int(obs_enc.get("image_size", IMAGE_SIZE))
                            obs_c = 3 if sensor.get("input_representation") == "rgb" else 1
                    else:
                        # Checkpoints only load with the unified tactile encoder (see regional.py).
                        raise ValueError(f"Unsupported tactile observation_encoder kind {obs_enc.get('kind')!r}")

                    conditions["tactile_observation_maps"] = torch.zeros(
                        (1, history_frames, n_regions, obs_c, obs_h, obs_w), dtype=torch.float32
                    )
                    conditions["tactile_observation_spatial_valid"] = torch.ones(
                        (1, n_regions, 1, obs_h, obs_w), dtype=torch.bool
                    )
                    conditions["tactile_encoder_ids"] = torch.full(
                        (1, n_regions), chosen_encoder_idx, dtype=torch.long
                    )

        return engine.generate(conditions)

    return _run_calibration_request


def main(argv: Optional[list[str]] = None):
    """CLI entrypoint for running the TouchWAM policy server."""
    from omegaconf import OmegaConf

    parser = _build_argparser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _log_attention_backends(logging.getLogger("deploy"))

    try:
        cfg, ckpt_dir = resolve_deploy_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    profile = getattr(args, "profile", None) or OmegaConf.select(cfg, "serving.profile", default="none")
    if profile and str(profile) != "none":
        # GraphedStep is the sole graph mechanism under serving profiles; unconditionally force
        # optimization.compile.enabled=false in deploy cfg so it wins over any checkpoint config
        # during merge_deploy_cfg.
        logging.getLogger("deploy").info(
            "Forcing optimization.compile.enabled=false because serving profile=%s uses GraphedStep",
            profile,
        )
        OmegaConf.update(cfg, "optimization.compile.enabled", False, force_add=True)

    # Device: CLI --device > yaml device > cuda.
    device = args.device or str(OmegaConf.select(cfg, "device", default="cuda"))

    server_cfg = getattr(cfg, "server", None)
    host = args.host or getattr(server_cfg, "host", "0.0.0.0")
    port = args.port or getattr(server_cfg, "port", 8848)
    server = build_server_from_config(
        cfg=cfg,
        ckpt_dir=ckpt_dir,
        device=device,
        ckpt_name=args.ckpt_name,
        readiness_token=args.readiness_token,
    )
    logging.getLogger("deploy").info(
        "Inference engine ready — steps=%d denoise_mode=%s",
        OmegaConf.select(server.cfg, "inference.denoise_steps", default=20),
        OmegaConf.select(server.cfg, "inference.denoise_mode", default="sync"),
    )
    if profile and str(profile) != "none":
        from touchwam.serving.runtime import attach_serving_runtime

        calibration_fn = _build_static_fp8_calibration_fn(server.engine) if str(profile) == "fp8_static" else None
        with attach_serving_runtime(
            server.engine,
            str(profile),
            calibration_requests=int(getattr(args, "calibration_requests", 3)),
            calibration_fn=calibration_fn,
            rope_impl=getattr(args, "rope_impl", None),
        ):
            server.run(host=host, port=port)
    else:
        server.run(host=host, port=port)


if __name__ == "__main__":
    main()
