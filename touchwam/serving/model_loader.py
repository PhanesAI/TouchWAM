"""Model-loading helpers for inference and deployment.

Provides the checkpoint-first loading path used by TouchWAM deployment.
"""

from __future__ import annotations

import glob
import logging
import os
import re
from typing import Optional, Tuple

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from touchwam.models.architectures.base import BaseTouchWAMArchitecture

logger = logging.getLogger(__name__)


def _find_latest_checkpoint(ckpt_dir: str) -> str:
    """Return the path to the highest-step ``checkpoint_step_N.safetensors`` or ``model.safetensors``.

    Malformed filenames that glob-match but don't carry a numeric step are
    skipped (instead of silently getting step=0 and competing for latest).
    If every remaining file has step == 0 we warn — typically that means
    training crashed before the first save_steps interval and the caller is
    about to deploy uninitialized weights.
    """
    pattern = os.path.join(ckpt_dir, "checkpoint_step_*.safetensors")
    files = glob.glob(pattern)

    step_re = re.compile(r"checkpoint_step_(\d+)\.safetensors$")
    numbered: list[tuple[int, str]] = []
    for f in files:
        m = step_re.search(os.path.basename(f))
        if m is not None:
            numbered.append((int(m.group(1)), f))
        else:
            logger.warning("Skipping malformed checkpoint name: %s", f)

    if numbered:
        numbered.sort(key=lambda p: p[0])
        latest_step, latest_path = numbered[-1]
        if latest_step == 0:
            logger.warning(
                "Latest checkpoint in %s is step 0 (%s) — this usually means training "
                "crashed before completing its first save_steps interval. Verify before deploying.",
                ckpt_dir,
                os.path.basename(latest_path),
            )
        return latest_path

    canonical = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.isfile(canonical):
        return canonical

    raise FileNotFoundError(
        f"No model.safetensors or checkpoint_step_<int>.safetensors found in {ckpt_dir}"
    )


def load_from_checkpoint_dir(
    ckpt_dir: str,
    device: str = "cuda",
    ckpt_name: Optional[str] = None,
    normalization_source: Optional[str] = None,
    text_encoder_device: Optional[str] = None,
    offload_vae_decoder: bool = False,
    prompt_embed_file: Optional[str] = None,
    statistics_group: Optional[str] = None,
    embodiment=None,
    action_contract: str = "auto",
) -> Tuple[DictConfig, BaseTouchWAMArchitecture]:
    """Load full model from a self-contained checkpoint directory.

    The directory must contain:
      - ``config.yaml`` — Hydra config saved during training.
      - One or more ``checkpoint_step_*.safetensors`` files.

    Args:
        ckpt_dir: Path to the checkpoint directory.
        device: Target device (e.g. ``"cuda"`` or ``"cuda:0"``).
        ckpt_name: Specific checkpoint filename.  If *None*, the latest
            (highest step number) checkpoint is used.
        normalization_source: Required source name for a mixture checkpoint
            (or the prefix of its per-group sources, e.g. ``phase2_delta``).
        prompt_embed_file: Precomputed prompt embeddings; the text encoder is
            checked against them and released, and never reaches ``device``.
        statistics_group: Explicit statistics group (``<robot_type>@<fps>`` or ``*``) of a
            multi-group checkpoint (e.g. ``eef_base_delta``).
        embodiment: ``{"robot_type", "fps"}`` (or ``"robot@fps"``) resolving the statistics group;
            an embodiment the checkpoint has no group for is refused unless ``statistics_group``
            names one explicitly.
        action_contract: ``auto`` (serve through the :class:`ActionContract` when the checkpoint
            defines one, legacy normalizer otherwise), ``required`` or ``off`` (legacy normalizer for
            absolute representations; relative representations always need the contract).

    Returns:
        ``(cfg, architecture)`` — the resolved config and architecture
        with all weights restored.
    """
    prompt_embeds = None
    if prompt_embed_file is not None:
        from touchwam.serving.prompt_embeds import load_prompt_embeds

        prompt_embeds = load_prompt_embeds(prompt_embed_file)

    # 1. Load config
    config_path = os.path.join(ckpt_dir, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config.yaml not found in {ckpt_dir}")
    cfg = OmegaConf.load(config_path)
    cfg, normalizer_dir = _resolve_normalization_source(
        cfg, ckpt_dir, normalization_source, statistics_group=statistics_group, embodiment=embodiment)

    # 2. Resolve checkpoint file
    if ckpt_name is not None:
        ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    else:
        ckpt_path = _find_latest_checkpoint(ckpt_dir)
    logger.info("Loading checkpoint: %s", ckpt_path)

    # 3. Build architecture (creates video backbone internally from config).
    from touchwam.models import build_architecture, resolve_architecture_config

    m = cfg.model
    resolved_arch = resolve_architecture_config(m)
    params = dict(resolved_arch.params)

    # Resolve bundled relative tactile_encoder root (e.g. "./tactile_encoder") against ckpt_dir.
    tactile_cfg = params.get("tactile")
    if isinstance(tactile_cfg, DictConfig):
        tactile_cfg = OmegaConf.to_container(tactile_cfg, resolve=True)
        params["tactile"] = tactile_cfg
    if isinstance(tactile_cfg, dict):
        obs_enc = tactile_cfg.get("observation_encoder")
        if isinstance(obs_enc, dict):
            enc_root = obs_enc.get("root")
            if isinstance(enc_root, str) and enc_root and not os.path.isabs(enc_root):
                cand = os.path.normpath(os.path.join(ckpt_dir, enc_root))
                if os.path.isdir(cand):
                    obs_enc["root"] = cand
            elif not enc_root:
                cand = os.path.join(ckpt_dir, "tactile_encoder")
                if os.path.isdir(cand):
                    obs_enc["root"] = cand

    # ``resolve_architecture_config`` may hand back ``params["video_backbone"]``
    # as a ``DictConfig``. Subsequent ``vb_params["_source"] = <dict>``
    # assignments would then be auto-promoted by OmegaConf to a ``DictConfig``,
    # which causes ``WanVideoBackbone.from_pretrained`` to mis-dispatch the
    # deploy source into the training path (``build_training_pipeline``
    # requires ``cfg.training``, which is absent from a video_backbone-only
    # subtree). Pinning to a plain ``dict`` here keeps the deploy dispatch
    # honest.
    vb_params = params.get("video_backbone")
    if vb_params is None:
        vb_params = {}
    elif not isinstance(vb_params, dict) or isinstance(vb_params, DictConfig):
        vb_params = OmegaConf.to_container(vb_params, resolve=True) or {}
    params["video_backbone"] = vb_params

    # Provide video backbone source from config components or model_path.
    vb_components = OmegaConf.select(cfg, "model.video_backbone.components", default=None)
    if vb_components is not None:
        logger.info("Using config-embedded component specs for video-backbone construction")
        vb_cfg_dict = OmegaConf.to_container(cfg.model.video_backbone, resolve=True)
        # When the checkpoint carries a self-contained VAE state component, clear
        # any training-time ``vae_path`` so weights load strictly from the checkpoint.
        has_vae_state_component = any(
            isinstance(c, dict) and c.get("attr") == "vae" for c in (vb_cfg_dict.get("components") or [])
        )
        if has_vae_state_component and vb_cfg_dict.get("vae_path") is not None:
            prev_vae_path = vb_cfg_dict.get("vae_path")
            vb_cfg_dict["vae_path"] = None
            logger.info(
                "Using self-contained VAE weights from checkpoint (clearing external vae_path=%r)",
                prev_vae_path,
            )
        vb_params["_source"] = vb_cfg_dict
        vb_params["_ckpt_dir"] = ckpt_dir
    else:
        model_path = OmegaConf.select(cfg, "model.video_backbone.model_path", default=None)
        if model_path is not None:
            vb_params["_source"] = str(model_path)
        else:
            logger.warning(
                "No components or model_path in config; architecture __init__ will attempt to build from config."
            )

    # tri_system: use VLM checkpoint saved in the checkpoint dir instead of
    # the external training-time path. The trainer copies the VLM directory
    # to ``<ckpt_dir>/vlm_backbone/`` so deploy is self-contained.
    if resolved_arch.canonical.framework == "tri_system":
        vlm_cfg = params.get("vlm_backbone", {})
        if not isinstance(vlm_cfg, dict):
            vlm_cfg = OmegaConf.to_container(vlm_cfg, resolve=True) or {}
            params["vlm_backbone"] = vlm_cfg
        vlm_dir = os.path.join(ckpt_dir, "vlm_backbone")
        if os.path.isdir(vlm_dir):
            vlm_cfg["checkpoint_path"] = vlm_dir
            logger.info("Using self-contained VLM checkpoint from %s", vlm_dir)

    is_wan = str(vb_params.get("name", "")).startswith("wan")
    if prompt_embeds is not None and not is_wan:
        raise ValueError("prompt_embed_file is currently supported only for Wan backbones")
    if (text_encoder_device is not None or prompt_embeds is not None) and is_wan:
        # A CPU random-initialized skeleton temporarily doubles host memory.
        # The saved tensors replace all parameters via load_checkpoint(assign=True).
        # Keep buffers real so nonpersistent positional/scale buffers survive.
        from accelerate import init_empty_weights

        with init_empty_weights(include_buffers=False):
            architecture = build_architecture(resolved_arch.registry_name, params)
    else:
        architecture = build_architecture(resolved_arch.registry_name, params)
    logger.info(
        "Architecture: %s (framework=%s variant=%s)",
        resolved_arch.registry_name,
        resolved_arch.canonical.framework,
        resolved_arch.canonical.variant,
    )

    # 4. Load all weights from checkpoint
    architecture.load_checkpoint(ckpt_path)

    # 5. Move to device and set eval mode — top-down: architecture → video_backbone → submodules.
    _mp = OmegaConf.select(cfg, "training.mixed_precision", default="bf16")
    _DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}
    model_dtype = _DTYPE_MAP.get(str(_mp).strip().lower(), torch.bfloat16)
    logger.info("Loading all models with dtype=%s (mixed_precision=%s)", model_dtype, _mp)

    if prompt_embeds is not None:
        from touchwam.serving.prompt_embeds import release_text_encoder

        release_text_encoder(architecture.video_backbone, prompt_embeds, dtype=model_dtype, ckpt_dir=ckpt_dir)
        architecture.set_dtype_device(model_dtype, torch.device(device))
    elif text_encoder_device is None:
        architecture.set_dtype_device(model_dtype, torch.device(device))
    else:
        # Detach before moving: moving everything to CUDA first already OOMs
        # on a 24 GiB card. Only Wan currently supports split text placement.
        from touchwam.models.video_backbone.wan_backbone import WanBase

        backbone = architecture.video_backbone
        if not isinstance(backbone, WanBase):
            raise ValueError("text_encoder_device is currently supported only for Wan backbones")
        text_encoder = backbone.text_encoder
        backbone.text_encoder = None
        try:
            architecture.set_dtype_device(model_dtype, torch.device(device))
        finally:
            backbone.text_encoder = text_encoder
        text_encoder.to(device=torch.device(text_encoder_device), dtype=model_dtype)
        logger.info("Text encoder on %s; denoising model on %s", text_encoder_device, device)
    architecture.eval()

    if offload_vae_decoder:
        from accelerate import cpu_offload
        from touchwam.models.video_backbone.wan_backbone import WanBase

        backbone = architecture.video_backbone
        if not isinstance(backbone, WanBase) or getattr(backbone, 'vae', None) is None:
            raise ValueError('offload_vae_decoder requires a native Wan VAE')
        cpu_offload(backbone.vae.model.decoder, execution_device=torch.device(device))
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
        logger.info('Wan VAE video decoder offloaded to CPU; image encoder remains on %s', device)

    # 6. Action contract (preferred) or the legacy normalizer.
    # Keep a contract-backed normalizer attached on the architecture for direct offline
    # callers of ``architecture.generate()``; ``InferenceEngine._bind_action_contract()``
    # detaches it so server-side serving never unnormalizes a chunk twice.
    action_dim = getattr(architecture, "action_dim", None)
    contract = resolve_action_contract(
        cfg, ckpt_dir, normalizer_dir,
        model_dim=action_dim if isinstance(action_dim, int) else None,
        source=OmegaConf.select(cfg, "normalization_source", default=None),
        mode=action_contract,
    )
    architecture.action_contract = contract
    if contract is not None:
        architecture.attach_normalizer(_ContractNormalizer(contract))
        logger.info(
            "[contract] %s serving: representation=%s layout=%s raw action %dD / state %dD -> model %dD, "
            "statistics_group=%s, sha=%s",
            contract.schema, contract.representation, contract.normalization_layout, contract.action_raw_dim,
            contract.state_raw_dim, contract.model_dim, contract.statistics_group, contract.contract_sha[:12],
        )
    else:
        architecture.attach_normalizer(_build_normalizer(cfg, normalizer_dir))

    # 7. Binary command dims for the final legality projection at TouchWAMPolicy.predict_action.
    # Authoritative source is the CKPT's dataloader config, never the deploy yaml: the training data
    # decided which dims are two-point commands, deploy config must not be able to alter that.
    _bd = OmegaConf.select(cfg, "dataloader.binary_action_dims", default=None)
    architecture.binary_command_dims = tuple(int(d) for d in (_bd or ()))

    # 8. Representation contract advertised to eval clients (PolicyServer PONG). Bound HERE — to the
    # TRAINING cfg, before merge_deploy_cfg lets deploy overrides win — so a deploy yaml carrying
    # stray dataloader.* keys can never make the PONG advertise values the architecture isn't
    # actually using (normalizer stats selection, binary dims, torso masking all derive from the
    # training cfg at this point).
    architecture.repr_contract = repr_contract_from_cfg(cfg)
    architecture.repr_contract["action_space"] = served_action_space(cfg, contract)
    if contract is not None:
        architecture.repr_contract["contract_sha"] = contract.contract_sha
    # The exported sidecar is verified before service startup and binds PONG to one selected file.
    import json
    metadata_path = os.path.join(ckpt_dir, "benchmark_metadata.json")
    if os.path.isfile(metadata_path):
        with open(metadata_path) as handle:
            meta = json.load(handle)
        if meta["checkpoint_filename"] != os.path.basename(ckpt_path) or meta["checkpoint_bytes"] != os.path.getsize(ckpt_path):
            raise ValueError("Bench2Dex deployment sidecar selects a different checkpoint")
        architecture.repr_contract["checkpoint"] = {
            "filename": meta["checkpoint_filename"], "sha256": meta["checkpoint_sha256"]}


    logger.info("Model loaded successfully on %s", device)
    return cfg, architecture


def served_action_space(cfg, contract=None) -> str:
    """Space of the actions the server returns by default: ``absolute`` or ``chunk_relative``.

    A ``chunk_relative`` action contract is composed to absolute targets on the server, so its
    default output is ``absolute``. Without such a contract the server only unnormalizes the chunk,
    and a checkpoint trained on chunk-relative pose targets (``eef_base_delta`` readers such as
    UniVTAC / HandsOn, ``action_space: relative`` readers such as DexJoCo phase 2, or an explicit
    ``action_representation``) returns those relative targets as they are: the client composes them
    against the state of the request that produced the chunk.
    """
    if contract is not None and getattr(contract, "is_relative", False):
        return "absolute"
    get = (lambda k: OmegaConf.select(cfg, f"dataloader.{k}", default=None)) if OmegaConf.is_config(cfg) \
        else (lambda k: ((cfg or {}).get("dataloader") or {}).get(k))
    if (get("action_mode") == "eef_base_delta"
            or get("action_space") == "relative"
            or get("action_representation") in ("chunk_relative", "relative")):
        return "chunk_relative"
    return "absolute"


def repr_contract_from_cfg(cfg: DictConfig) -> dict:
    """Checkpoint representation fields that an eval client must match.

    Optional legacy markers are advertised only when the training config
    actually contains them.  Compact asymmetric-action now defines gripper and mode
    semantics as part of its representation and performs both projections in
    the evaluation bridge, so its checkpoint contract needs only the
    representation name.
    """
    dims = OmegaConf.select(cfg, "dataloader.binary_action_dims", default=None)
    gripper_convention = OmegaConf.select(cfg, "dataloader.gripper_convention", default=None)
    contract = {
        "representation": str(OmegaConf.select(cfg, "dataloader.action_mode", default="joint")),
    }
    if dims:
        contract["binary_action_dims"] = [int(d) for d in dims]
    if gripper_convention is not None:
        contract["gripper_convention"] = gripper_convention
    return contract


def _build_inner_normalizer(cfg: DictConfig, ckpt_dir: str):
    """Build the RAW-space normalizer for both deploy directions, or ``None`` if disabled.

    The returned ``Normalizer`` serves both directions: ``normalize`` maps the
    input proprio state into training space and ``unnormalize`` maps model
    actions back to physical units.

    Reads ``dataloader.normalize_mode`` / ``action_mode`` from the saved config;
    when enabled, loads ``normalization_stats.json`` (or legacy ``.npy``) and wraps the requested stats
    sub-dict. If a sibling ``<action_mode>_state`` block exists, the
    ``Normalizer`` uses it for proprio while retaining the action block for
    output unnormalization. When disabled, returns ``None``.
    """
    logger.info("[normalizer] Resolving deployment action normalizer from checkpoint dir: %s", ckpt_dir)

    dl = OmegaConf.select(cfg, "dataloader", default=None)
    norm_mode = OmegaConf.select(cfg, "dataloader.normalize_mode", default=None)
    action_mode = OmegaConf.select(cfg, "dataloader.action_mode", default="joint")
    if dl is None or norm_mode in (None, "", "none", "null"):
        # binary_action_dims / base_proprio='global_pose' stay fully consistent here: with
        # normalization off the model trains and serves in RAW space for every dim (binary targets
        # are raw ±1 by construction; the pose proprio is raw meters, no stats block needed), and the
        # binary legality projection runs in TouchWAMPolicy.predict_action independently of the normalizer.
        logger.info(
            "[normalizer] normalize_mode=%r disabled in saved config; action normalizer INACTIVE "
            "(actions and deploy proprio will be returned/used as-is).",
            norm_mode,
        )
        return None
    logger.info(
        "[normalizer] Saved config: normalize_mode=%s, action_mode=%s",
        norm_mode,
        action_mode,
    )

    from touchwam.data.utils.stats_io import load_stats_dict, resolve_normalization_stats_path

    stats_resolved = resolve_normalization_stats_path(ckpt_dir)
    if stats_resolved is None:
        raise FileNotFoundError(
            f"Missing required normalization_stats.json (or .npy) in checkpoint dir: {ckpt_dir}. "
            "Checkpoints with active action normalization must include it."
        )
    stats_path = str(stats_resolved)
    logger.info("[normalizer] Found pre-computed stats file: %s (exists ✓)", stats_path)

    if OmegaConf.select(cfg, "dataloader.type") == "univtac" and action_mode == "eef_base_delta":
        from touchwam.data.univtac_actions import Phase2ActionTransform

        if norm_mode != "quantile":
            raise ValueError("UniVTAC phase-2 actions require step-wise quantile normalization")
        return Phase2ActionTransform(load_stats_dict(stats_path))

    from touchwam.data.transforms.normalize import (
        YAML_TO_NORM_MODE,
        Normalizer,
        load_mode_stats,
        stats_block_key,
        stats_width,
    )

    # Past this point normalization is ACTIVE (dl present + a real normalize_mode +
    # the stats file exists). Any failure to actually build the normalizer must be a
    # HARD error, not a silent disable: a disabled normalizer would hand the model's
    # normalized [-1, 1] outputs straight to the robot as physical poses/velocities.
    if norm_mode not in YAML_TO_NORM_MODE:
        raise ValueError(
            f"[normalizer] Checkpoint config sets an active normalize_mode={norm_mode!r} that is not a "
            f"recognized mode {sorted(YAML_TO_NORM_MODE)}. Refusing to deploy with normalization silently "
            "disabled (the model emits normalized actions; unnormalize would be skipped). Fix the checkpoint "
            "config, or add the mode to YAML_TO_NORM_MODE."
        )

    layout = OmegaConf.select(cfg, "dataloader.normalization_layout", default=None)
    mode_stats = load_mode_stats(stats_path, action_mode, layout)
    if mode_stats is None:
        raise KeyError(
            f"[normalizer] Stats file {stats_path} has no '{stats_block_key(action_mode, layout)}' entry "
            f"(action_mode={action_mode}, layout={layout}; its keys are written from the "
            f"training reader's DEPLOY_ACTION_MODE). Refusing to deploy with normalization silently disabled: "
            "the model emits normalized actions for this action_mode and unnormalize would be skipped, sending "
            "normalized [-1, 1] values to the robot as physical poses/velocities. Regenerate "
            "normalization_stats.npy so it contains the checkpoint's action_mode key."
        )

    normalizer = Normalizer(mode=YAML_TO_NORM_MODE[norm_mode], stats=mode_stats)
    logger.info(
        "[normalizer] Active: mode=%s action_mode=%s dim=%d stats=%s",
        norm_mode,
        action_mode,
        stats_width(mode_stats) or -1,
        stats_path,
    )

    # Legacy command-aware extras (keys absent = ordinary normalization):
    #   binary_action_dims — optional compatibility support for older checkpoints whose
    #     two-point commands bypassed normalization. New benchmark adapters own their
    #     command projection at the environment boundary.
    #   base_proprio="global_pose" — the proprio normalizes with its own 'eef_base_pose_proprio'
    #     stats block (pose is meters/unit-circle, not command space), while actions keep action_mode's.
    binary_dims = OmegaConf.select(cfg, "dataloader.binary_action_dims", default=None)
    base_proprio = OmegaConf.select(cfg, "dataloader.base_proprio", default="velocity")
    if base_proprio not in ("velocity", "global_pose"):
        raise ValueError(
            f"[normalizer] dataloader.base_proprio must be 'velocity' or 'global_pose', got {base_proprio!r}"
        )
    if binary_dims or base_proprio == "global_pose":
        proprio_inner = normalizer
        if base_proprio == "global_pose":
            # Same literal as the reader's _PROPRIO_POSE_STATS_KEY (not imported: the reader module
            # drags pandas/video deps into the serving process).
            pose_stats = load_mode_stats(stats_path, "eef_base_pose_proprio")
            if pose_stats is None:
                raise KeyError(
                    f"[normalizer] base_proprio='global_pose' but {stats_path} has no "
                    "'eef_base_pose_proprio' block. Regenerate normalization_stats.json "
                    "with the mobile-base proprio pose statistics enabled."
                )
            proprio_inner = Normalizer(mode=YAML_TO_NORM_MODE[norm_mode], stats=pose_stats)
        normalizer = _CommandAwareNormalizer(
            action_inner=normalizer,
            proprio_inner=proprio_inner,
            binary_dims=tuple(int(d) for d in (binary_dims or ())),
        )
        logger.info(
            "[normalizer] command-aware: base_proprio=%s binary_action_dims=%s",
            base_proprio,
            list(normalizer._binary_dims),
        )
    return normalizer


class _CommandAwareNormalizer:
    """Raw-space normalizer wrapper for command-dim semantics the plain Normalizer can't express.

    * ``unnormalize`` (action OUT): continuous dims go through the inner stats inverse; each
      ``binary_dims`` dim is judged in the PRE-unnormalize space — the raw ±1 space the model was
      trained in, since those legacy targets bypassed normalization — and
      overridden to exact {-1, +1}. Judging the post-inverse value instead would corrupt the class
      under any non-identity stats (z-score: a correct +1 becomes ~-0.35 and snaps to -1).
      Threshold 0.5 — NOT the ±1 midpoint 0 — deliberately preserves the downstream conservative
      boundaries byte-for-byte (bridge confident-close ``>0.5``, env control_mode ``>=0.5``): an
      uncertain mid-range output still lands on the safe side (open / arm mode).
    * ``normalize`` (proprio IN): delegates to ``proprio_inner``. A plain
      ``Normalizer`` may itself carry a directional ``<action_mode>_state``
      stats block; legacy ``base_proprio='global_pose'`` uses a separate object.

    Executors do not mix overlapping chunks. The final projection in
    ``TouchWAMPolicy.predict_action`` remains a defense-in-depth wire-contract check
    for raw or legacy engine outputs that land between the two legal commands.

    Duck-typed to the ``Normalizer`` surface (``.unnormalize`` / ``.normalize`` / ``.stats``), so it
    composes under :class:`_UnifyAwareNormalizer` unchanged (gather → unnormalize+snap in raw space;
    normalize in raw space → scatter).
    """

    def __init__(self, action_inner, proprio_inner, binary_dims: tuple):
        self._action_inner = action_inner
        self._proprio_inner = proprio_inner
        self._binary_dims = tuple(int(d) for d in binary_dims)

    def unnormalize(self, x):
        x = np.asarray(x)
        for d in self._binary_dims:
            if d >= x.shape[-1]:
                raise ValueError(
                    f"binary dim {d} out of range for a {x.shape[-1]}-D action — the input is not "
                    "the raw-width vector this normalizer was built for (unify gather skipped?)."
                )
        y = np.array(self._action_inner.unnormalize(x))
        for d in self._binary_dims:
            y[..., d] = np.where(x[..., d] > 0.5, 1.0, -1.0)
        return y

    def normalize(self, x):
        return self._proprio_inner.normalize(x)

    @property
    def stats(self):
        return getattr(self._action_inner, "stats", {})


class _UnifyAwareNormalizer:
    """Deploy-time normalizer that inverts the train-time ``normalize -> map_to_unify``.

    ckpts trained with ``dataloader.unify_action=true`` emit/consume UNIFY_DIM
    (e.g. 80-D) vectors, but the normalization stats live in RAW action space
    (the Normalizer ran BEFORE the unify scatter). So the correct
    deploy directions are:

      * ``unnormalize`` (model action OUT): gather UNIFY_DIM → raw, THEN unnormalize.
      * ``normalize``   (proprio IN):       normalize raw, THEN scatter raw → UNIFY_DIM.

    ``inner`` may be ``None`` (unify on but ``normalize_mode=null``): then only the
    gather/scatter is applied (no (un)normalize) — still required, since the model
    is in unified space regardless of whether normalization was on.

    Duck-typed to the ``Normalizer`` surface ``base.py`` uses (``.unnormalize`` /
    ``.normalize``), so ``base.py`` needs no change.
    """

    def __init__(
        self,
        inner,
        action_dst_index: np.ndarray,
        unify_dim: int,
        state_dst_index: Optional[np.ndarray] = None,
    ):
        from touchwam.data.utils.unify_action import map_to_unify, unmap_from_unify

        self._inner = inner
        self._action_dst_index = np.asarray(action_dst_index, dtype=np.int64)
        self._state_dst_index = np.asarray(
            state_dst_index if state_dst_index is not None else action_dst_index,
            dtype=np.int64,
        )
        # Backward-compatible introspection name: this has always meant the
        # action gather map.
        self._dst_index = self._action_dst_index
        self._unify_dim = int(unify_dim)
        self._map_to_unify = map_to_unify
        self._unmap_from_unify = unmap_from_unify

    # action OUT: model emits (..., unify_dim) normalized-unified → physical raw.
    def unnormalize(self, x):
        arr = np.asarray(x)
        if arr.shape[-1] != self._unify_dim:
            # Defensive: already raw width (e.g. a non-unified head) → don't gather.
            logger.warning(
                "[normalizer/unify] unnormalize got last-dim %d != unify_dim %d; skipping gather (passing through).",
                arr.shape[-1],
                self._unify_dim,
            )
            return arr.copy() if self._inner is None else self._inner.unnormalize(arr)
        raw = self._unmap_from_unify(arr, self._action_dst_index)
        return raw if self._inner is None else self._inner.unnormalize(raw)

    # proprio IN: physical raw → normalized-unified (..., unify_dim) the model wants.
    def normalize(self, x, mask=None):
        arr = np.asarray(x)
        if self._inner is not None:
            arr = self._inner.normalize(arr)
        if mask is not None:
            arr = np.where(np.asarray(mask, dtype=bool), arr, 0.0).astype(arr.dtype, copy=False)
        unified, _mask = self._map_to_unify(arr, self._state_dst_index, self._unify_dim)
        return unified

    # Expose inner stats for callers that introspect (best-effort).
    @property
    def stats(self):
        return getattr(self._inner, "stats", {}) if self._inner is not None else {}


def _infer_raw_dim(inner) -> Optional[int]:
    """Best-effort raw action width from an inner Normalizer's stats (for identity maps)."""
    if inner is None:
        return None
    stats = getattr(inner, "stats", {}) or {}
    for k in ("mean", "q01", "min"):
        v = stats.get(k)
        if v is not None:
            # Last axis: a step-wise [T, D] table is D-wide (shape[0] would be the chunk length T).
            return int(np.asarray(v).shape[-1])
    return None


def _embodiment_group(embodiment) -> Optional[str]:
    """``{"robot_type", "fps"}`` / ``"robot@fps"`` -> the statistics group key ``robot@fps`` (``%g`` fps)."""
    if embodiment is None:
        return None
    if isinstance(embodiment, str):
        if "@" not in embodiment:
            raise ValueError(f"embodiment must be 'robot_type@fps', got {embodiment!r}")
        robot, fps = embodiment.rsplit("@", 1)
    else:
        robot, fps = embodiment.get("robot_type"), embodiment.get("fps")
    if not robot or fps is None:
        raise ValueError(f"embodiment needs robot_type and fps, got {embodiment!r}")
    return f"{robot}@{float(fps):g}"


def select_normalization_source(sources: dict, source: Optional[str] = None, statistics_group: Optional[str] = None,
                                embodiment=None) -> str:
    """Pick one entry of a mixture's normalization package.

    ``source`` may be an exact entry name, or the prefix of a source expanded per statistics group
    (``<source>/group_<robot@fps>``). A group comes from ``statistics_group`` (explicit) or
    ``embodiment`` (``robot_type@fps``). An embodiment without a group of its own is REFUSED (the
    pooled ``*`` table is never picked silently): pass ``statistics_group`` to override.
    """
    names = list(sources)
    want = statistics_group if statistics_group is not None else _embodiment_group(embodiment)
    if source is not None and source in sources:
        group = sources[source]["config"].get("statistics_group")
        if want is not None and group != want:
            raise ValueError(f"normalization source {source!r} holds statistics group {group!r}, not {want!r}")
        return source
    candidates = [n for n in names if source is None or n.startswith(f"{source}/")]
    if not candidates:
        raise ValueError(f"Mixture deployment requires normalization_source from {names}; got {source!r}")
    if want is None:
        if len(candidates) == 1 and source is not None:
            return candidates[0]
        raise ValueError(f"Mixture deployment requires normalization_source from {names}; got {source!r} "
                         "(for per-group sources also pass --statistics-group or --embodiment robot_type@fps)")
    hits = [n for n in candidates if sources[n]["config"].get("statistics_group") == want]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise ValueError(f"statistics group {want!r} is in several sources {hits}; pass --normalization-source")
    groups = sorted({str(sources[n]["config"].get("statistics_group")) for n in candidates
                     if sources[n]["config"].get("statistics_group") is not None})
    if statistics_group is None:
        if "*" in groups:
            raise ValueError(
                f"No dedicated statistics group for robot embodiment {want!r}: this checkpoint has statistics groups "
                f"{groups} (pooled '*' is not auto-selected). Refusing to serve with another robot's normalization; "
                "pass --statistics-group '*' (or a specific group) to override."
            )
        raise ValueError(
            f"No dedicated statistics group for robot embodiment {want!r}: this checkpoint only has statistics groups "
            f"{groups}. Refusing to serve with another robot's normalization; pass --statistics-group <group> from "
            f"{groups} to override."
        )
    raise ValueError(f"statistics_group {want!r} is not one of this checkpoint's groups {groups}")


def _resolve_normalization_source(cfg: DictConfig, ckpt_dir: str, source: Optional[str],
                                  statistics_group: Optional[str] = None, embodiment=None):
    """Select source semantics before model loading, without editing saved config."""
    if OmegaConf.select(cfg, "dataloader.type") != "mixture":
        if source is not None:
            raise ValueError("normalization_source applies only to mixture checkpoints")
        if statistics_group is not None or embodiment is not None:
            saved = OmegaConf.select(cfg, "dataloader.statistics_group", default=None)
            want = statistics_group if statistics_group is not None else _embodiment_group(embodiment)
            if saved is None:
                raise ValueError("this checkpoint has a single normalization table; statistics_group / embodiment "
                                 "selection does not apply")
            if saved != want:
                raise ValueError(f"this checkpoint serves statistics group {saved!r}, not {want!r}")
        return cfg, ckpt_dir
    from touchwam.data.utils.normalization_package import read_normalization_package

    package = read_normalization_package(ckpt_dir)
    source = select_normalization_source(package["sources"], source, statistics_group, embodiment)
    entry = package["sources"][source]
    if entry["training_modality"] not in ("video_action", "video_action_tactile"):
        raise ValueError(f"Source {source!r} has no action supervision and cannot define a robot policy")
    # Training-only fields may contain Hydra resolvers (e.g. ${now:...})
    # unavailable in a standalone deploy process. Source config is already
    # resolved in the package; preserve unrelated config interpolation verbatim.
    selected = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    selected.dataloader = entry["config"]
    selected.normalization_source = source
    directory = os.path.dirname(os.path.join(ckpt_dir, entry["stats_file"])) if entry["stats_file"] else ckpt_dir
    return selected, directory


def _contract_required(dl) -> bool:
    """Representations the legacy normalizer cannot serve (relative pose chunks, step-wise tables)."""
    from touchwam.serving.contract import BENCH2DEX_PHASE2, EEF_BASE_DELTA

    if dl is None:
        return False
    get = (lambda k: OmegaConf.select(dl, k, default=None)) if OmegaConf.is_config(dl) else dl.get
    if get("type") in ("univtac", "handson_phase2"):
        # UniVTAC phase-2 (10-D single-arm) and HandsOn phase-2 (58-D raw stepwise) use their own
        # dedicated normalizer and chunk composition rather than the 68-D dual-arm ActionContract.
        return False
    return (get("action_mode") == EEF_BASE_DELTA["action_mode"]
            or get("normalization_layout") == "unified_80_stepwise"
            or get("action_representation") in ("chunk_relative", "relative")
            or (get("type") == BENCH2DEX_PHASE2["dataset_type"] and get("action_space") == "relative"))


def resolve_action_contract(cfg: DictConfig, ckpt_dir: str, stats_dir: Optional[str] = None, *,
                            model_dim: Optional[int] = None, source: Optional[str] = None, mode: str = "auto",
                            contract_file: bool = True):
    """The checkpoint's :class:`~touchwam.serving.contract.ActionContract`, or ``None`` for legacy serving.

    ``<ckpt_dir>/action_contract.json`` wins when present; otherwise the contract is derived from the
    saved ``config.yaml`` (resolved source) and ``normalization_stats.json`` (or legacy ``.npy``). Relative / step-wise
    representations must produce a contract (errors propagate); an absolute checkpoint whose config
    the contract builder does not understand falls back to the legacy normalizer in ``auto`` mode.
    """
    from touchwam.serving.contract import CONTRACT_FILENAME, ActionContract, contract_from_config, load_normalization_stats

    if mode not in ("auto", "required", "off"):
        raise ValueError(f"action_contract must be auto, required or off; got {mode!r}")
    dl = OmegaConf.select(cfg, "dataloader", default=None)
    required = mode == "required" or _contract_required(dl)
    if mode == "off" and not required:
        return None
    path = os.path.join(ckpt_dir, CONTRACT_FILENAME)
    if contract_file and os.path.isfile(path):
        contract = ActionContract.load(path, source=source)
        if source is not None and contract.source is None:
            raise ValueError(
                f"{path} is a single-source contract with no source tag; refusing to serve mixture source {source!r}"
            )
        saved_group = OmegaConf.select(cfg, "dataloader.statistics_group", default=None)
        if saved_group is not None and contract.statistics_group not in (None, saved_group):
            raise ValueError(f"{path} serves statistics group {contract.statistics_group!r}; the selected source "
                             f"is {saved_group!r}")
        if model_dim is not None and contract.model_dim != model_dim:
            raise ValueError(f"{path} is {contract.model_dim}-D; the model head is {model_dim}-D")
        logger.info("[contract] Loaded %s", path)
        return contract
    if not required:
        from touchwam.serving.contract import canonical_normalize_mode

        dl_get = (lambda k: OmegaConf.select(dl, k, default=None)) if OmegaConf.is_config(dl) else (
            dl.get if isinstance(dl, dict) else (lambda _k: None)
        )
        if dl_get("type") in ("univtac", "handson_phase2"):
            return None
        if (
            canonical_normalize_mode(dl_get("normalize_mode")) == "none"
            and not bool(dl_get("unify_action") or False)
            and not (dl_get("binary_action_dims") or ())
        ):
            # Unnormalized, non-unified absolute checkpoint: preserve legacy pass-through even if
            # an unused normalization_stats.npy sidecar is present, so state_dim != action_dim works.
            return None
    stats_dir = stats_dir or ckpt_dir
    try:
        from touchwam.data.utils.stats_io import resolve_normalization_stats_path

        stats_resolved = resolve_normalization_stats_path(stats_dir)
        stats = load_normalization_stats(stats_resolved) if stats_resolved is not None else None
        return contract_from_config(dl, stats, model_dim=model_dim, source=source)
    except Exception as exc:
        if required:
            raise
        logger.warning("[contract] Not derivable from this checkpoint (%s); serving with the legacy normalizer.", exc)
        return None


class _ContractNormalizer:
    """Duck-typed ``Normalizer`` over an :class:`ActionContract` (legacy callers of ``_build_normalizer``).

    ``unnormalize``: model chunk -> raw actions in the contract's representation (no composition: that
    needs the request state and happens once per chunk in the serving engine). ``normalize``: raw
    state -> model proprio.
    """

    def __init__(self, contract):
        self.contract = contract
        self._dst_index = np.asarray(contract.action_slots, dtype=np.int64)
        self._unify_dim = int(contract.model_dim)
        self.active_action_mask = np.asarray(contract.action_active_mask, dtype=bool)

    def unnormalize(self, x):
        arr = np.asarray(x)
        return self.contract.from_model(arr if arr.ndim == 2 else arr[None], output_space="model")[0].reshape(
            *arr.shape[:-1], self.contract.action_raw_dim)

    def normalize(self, x):
        return self.contract.to_model_proprio(x)[0]

    @property
    def stats(self):
        return {}


def _build_normalizer(cfg: DictConfig, ckpt_dir: str, normalization_source: Optional[str] = None):
    """Build the deploy normalizer, wrapping for ``unify_action`` when the ckpt used it.

    Non-unify ckpts: identical to upstream (returns the raw-space Normalizer or None).
    Unify ckpts: wrap in :class:`_UnifyAwareNormalizer` so the model's UNIFY_DIM output is gathered
    back to the raw width BEFORE unnormalize (and proprio scattered AFTER normalize) — the exact
    inverse of the train-time transform. FULLY GENERIC: the raw width and its stats come from the
    reader's ``action_mode`` statistics. An optional ``unify_state_map`` allows
    compact asymmetric-action's state19 and action15 to use distinct raw widths while
    preserving the symmetric map used by older datasets.
    """
    cfg, ckpt_dir = _resolve_normalization_source(cfg, ckpt_dir, normalization_source)
    if OmegaConf.select(cfg, "dataloader.type") == "handson_phase2":
        from touchwam.serving.handson_phase2 import HandsOnPhase2Normalizer

        return HandsOnPhase2Normalizer(ckpt_dir, cfg.dataloader)
    if _contract_required(OmegaConf.select(cfg, "dataloader", default=None)):
        # Step-wise / relative layouts: row-wise unnormalize in model space, then gather, with the
        # exact training clip -- the contract implements that; the legacy wrappers cannot.
        contract = resolve_action_contract(cfg, ckpt_dir, ckpt_dir, mode="required", contract_file=False)
        return _ContractNormalizer(contract)
    inner = _build_inner_normalizer(cfg, ckpt_dir)

    unify_on = bool(OmegaConf.select(cfg, "dataloader.unify_action", default=False))
    if not unify_on:
        return inner

    from touchwam.data.utils.unify_action import UNIFY_DIM, parse_unify_spec

    # Use the shared UNIFY_DIM constant — the train-side reader hardcodes it too and never
    # reads a `dataloader.unify_dim` key, so deploy must not either (a config-only value would
    # silently diverge from train's hardcoded width).
    unify_dim = UNIFY_DIM
    spec = OmegaConf.select(cfg, "dataloader.unify_action_map", default=None)
    if spec is None:
        raw_dim = _infer_raw_dim(inner)
        if raw_dim is None:
            raise ValueError(
                "[normalizer/unify] unify_action=True but dataloader.unify_action_map is missing "
                "AND raw dim can't be inferred (no normalization stats). Add unify_action_map to "
                "config.yaml (mirrors the reader's identity-map fallback)."
            )
        spec = list(range(raw_dim))  # identity fallback when unify_action_map is omitted

    action_dst_index = parse_unify_spec(spec, unify_dim)
    # Most datasets use one symmetric raw layout; datasets with asymmetric
    # action/state dimensions declare a separate ``unify_state_map``.
    # Absence preserves every legacy checkpoint's behavior.
    state_spec = OmegaConf.select(cfg, "dataloader.unify_state_map", default=None)
    state_dst_index = action_dst_index if state_spec is None else parse_unify_spec(state_spec, unify_dim)
    logger.info(
        "[normalizer/unify] ON: action %dD -> raw %dD; raw state %dD -> %dD unified; %s unnormalize.",
        unify_dim,
        action_dst_index.shape[0],
        state_dst_index.shape[0],
        unify_dim,
        "then" if inner is not None else "(no stats, gather-only:)",
    )
    return _UnifyAwareNormalizer(
        inner,
        action_dst_index,
        unify_dim,
        state_dst_index=state_dst_index,
    )
