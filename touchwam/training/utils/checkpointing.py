"""Checkpoint save / load / management utilities."""

import glob as _glob
import json
import logging
import os
import re

logger = logging.getLogger(__name__)

_NORMALIZATION_TRANSFORM_KEYS = ("mean", "std", "min", "max", "q01", "q99")
_NORMALIZATION_SEMANTIC_KEYS = (
    "gripper_convention",
    "representation",
    "osc_position_scale",
    "osc_rotation_scale",
)


# --- Deploy assets (write-once) ---


def save_training_data_contract(output_dir: str, dataset) -> None:
    """Bind manifest-driven datasets to their index, modality and window policy."""
    contract = getattr(dataset, "training_data_contract", None)
    if contract is None:
        return
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "training_data_contract.json")
    if os.path.exists(path):
        verify_resume_training_data_contract(output_dir, dataset)
        return
    with open(path, "w") as f:
        json.dump(contract, f, ensure_ascii=False, indent=2)
        f.write("\n")


def verify_resume_training_data_contract(output_dir: str, dataset) -> None:
    contract = getattr(dataset, "training_data_contract", None)
    path = os.path.join(output_dir, "training_data_contract.json")
    if contract is None:
        if os.path.exists(path):
            raise ValueError("resume dataset no longer exposes the saved training data contract")
        return
    if not os.path.isfile(path):
        raise ValueError("resume checkpoint is missing training_data_contract.json")
    with open(path) as f:
        saved = json.load(f)
    if saved != contract:
        raise ValueError("resume training data contract differs: index, modality or sampling settings changed")


def save_config(output_dir: str, cfg):
    """Save Hydra DictConfig as config.yaml in the checkpoint directory.

    Only written once (skipped if the file already exists).
    """
    config_path = os.path.join(output_dir, "config.yaml")
    if os.path.exists(config_path):
        return
    os.makedirs(output_dir, exist_ok=True)
    from omegaconf import OmegaConf

    OmegaConf.save(cfg, config_path)
    logger.info("Saved config to %s", config_path)


def save_normalization_stats(output_dir: str, dataset) -> None:
    """Copy the dataset's resolved action-stats .npy into the checkpoint dir.

    Written once (skipped if ``normalization_stats.npy`` already exists). Silently
    no-ops when the dataset has no stats path. The copied file preserves the nested
    ``{"joint": ..., "eef": ...}`` schema so deployment can pick the sub-dict
    matching the saved config's ``action_mode``.
    """
    import shutil

    save_training_data_contract(output_dir, dataset)

    if hasattr(type(dataset), "normalization_sources"):
        from touchwam.data.utils.normalization_package import save_normalization_package

        save_normalization_package(output_dir, dataset.normalization_sources)
        return

    from touchwam.data.utils.stats_io import resolve_normalization_stats_path

    existing = resolve_normalization_stats_path(output_dir)
    if existing is not None:
        logger.info(
            "[normalizer] %s already present in checkpoint dir: %s (skip copy)",
            existing.name,
            existing,
        )
        return
    src = getattr(dataset, "normalization_stats_path", None)
    if not src:
        logger.info(
            "[normalizer] Dataset has no normalization_stats_path (normalization likely disabled); "
            "nothing copied into checkpoint dir."
        )
        return
    if not os.path.exists(src):
        logger.warning(
            "[normalizer] Dataset reports normalization_stats_path=%s but file does not exist; "
            "nothing copied into checkpoint dir.",
            src,
        )
        return
    dst_name = "normalization_stats.json" if str(src).lower().endswith(".json") else "normalization_stats.npy"
    dst = os.path.join(output_dir, dst_name)
    os.makedirs(output_dir, exist_ok=True)
    shutil.copyfile(src, dst)
    logger.info("[normalizer] Copied action stats into checkpoint dir:\n  src: %s\n  dst: %s", src, dst)


def _normalization_stats_values_equal(left, right) -> bool:
    """Deep equality for nested normalization_stats.npy payloads."""
    import numpy as np

    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(_normalization_stats_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_normalization_stats_values_equal(a, b) for a, b in zip(left, right))
    left_arr = np.asarray(left) if isinstance(left, np.ndarray) or isinstance(right, np.ndarray) else None
    if left_arr is not None:
        right_arr = np.asarray(right)
        if left_arr.shape != right_arr.shape:
            return False
        if np.issubdtype(left_arr.dtype, np.floating) or np.issubdtype(right_arr.dtype, np.floating):
            # Strict resume must preserve the exact transform. Tolerant
            # comparison can accept small regenerated-stat differences even
            # though restored weights and optimizer state were trained in the
            # original coordinates.
            return bool(np.array_equal(left_arr, right_arr, equal_nan=True))
        return bool(np.array_equal(left_arr, right_arr))
    return left == right


def _normalization_transforms_equal(left, right) -> bool:
    """Compare effective transforms while allowing full-vs-legacy payloads.

    Older checkpoints contain only the six vectors deployment consumes, while
    unified dataset artifacts may additionally carry quantiles, row counts and
    provenance.  Those extra fields do not change normalization coordinates.
    Semantic markers remain strict whenever both sides provide them; a legacy
    reduced checkpoint legitimately has none.
    """
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    left_modes = {
        key: value
        for key, value in left.items()
        if isinstance(value, dict) and any(field in value for field in _NORMALIZATION_TRANSFORM_KEYS)
    }
    right_modes = {
        key: value
        for key, value in right.items()
        if isinstance(value, dict) and any(field in value for field in _NORMALIZATION_TRANSFORM_KEYS)
    }
    if not left_modes or left_modes.keys() != right_modes.keys():
        return False
    for mode in left_modes:
        left_stats = left_modes[mode]
        right_stats = right_modes[mode]
        for field in _NORMALIZATION_TRANSFORM_KEYS:
            if (field in left_stats) != (field in right_stats):
                return False
            if field in left_stats and not _normalization_stats_values_equal(left_stats[field], right_stats[field]):
                return False
        for field in _NORMALIZATION_SEMANTIC_KEYS:
            if field in left_stats and field in right_stats:
                if not _normalization_stats_values_equal(left_stats[field], right_stats[field]):
                    return False
    return True


def verify_resume_normalization_stats(output_dir: str, dataset) -> None:
    """Fail fast when a resumed run's deploy stats diverge from the dataset's.

    Strict resume reuses the checkpoint-directory ``normalization_stats.npy``
    rather than refreshing it from the dataset. If that artifact is missing,
    unreadable, or its effective six-vector transform differs from the dataset,
    training would normalize with one transform while deployment kept another —
    and restored weights/optimizer state remain in the old coordinates. A legacy
    reduced artifact is accepted when those vectors match the unified full file;
    shared semantic markers are still compared strictly. Direct the user to
    ``finetune_ckpt_path`` instead of silently continuing or replacing.
    """
    verify_resume_training_data_contract(output_dir, dataset)

    if hasattr(type(dataset), "normalization_sources"):
        from touchwam.data.utils.normalization_package import verify_normalization_package

        verify_normalization_package(output_dir, dataset.normalization_sources)
        return

    import pickle

    from touchwam.data.utils.stats_io import load_stats_dict, resolve_normalization_stats_path

    src = getattr(dataset, "normalization_stats_path", None)
    if not src:
        return

    dst_resolved = resolve_normalization_stats_path(output_dir)
    if dst_resolved is None:
        raise FileNotFoundError(
            f"resume blocked: normalization_stats.json (or .npy) is missing in {output_dir} while the dataset reports "
            f"normalization_stats_path={src}. Use finetune_ckpt_path to warm-start "
            "with freshly copied stats, or restore the run's normalization stats."
        )
    dst = str(dst_resolved)
    if not os.path.isfile(src):
        raise FileNotFoundError(
            f"resume blocked: dataset normalization_stats_path={src} does not exist "
            f"while comparing against checkpoint artifact {dst}."
        )

    try:
        ckpt_payload = load_stats_dict(dst)
        data_payload = load_stats_dict(src)
    except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(
            f"resume blocked: failed to read normalization stats for comparison "
            f"(checkpoint={dst}, dataset={src}): {exc}. "
            "Use finetune_ckpt_path to warm-start instead of resume_ckpt_path."
        ) from exc

    if not _normalization_stats_values_equal(ckpt_payload, data_payload) and not _normalization_transforms_equal(
        ckpt_payload, data_payload
    ):
        raise ValueError(
            "resume blocked: checkpoint normalization_stats.npy does not match the "
            f"dataset stats at {src}. Restored weights/optimizer were trained under "
            "different normalization coordinates than the current dataset transform. "
            "Use finetune_ckpt_path to warm-start instead of resume_ckpt_path.\n"
            f"  checkpoint: {dst}\n"
            f"  dataset:    {src}"
        )


# --- Checkpoint I/O (read/write training state) ---


_ASYNC_WEIGHT_THREAD = None
_ASYNC_WEIGHT_ERROR = None


def wait_pending_weight_saves() -> None:
    """Block until any background safetensors write has finished and surface errors."""
    global _ASYNC_WEIGHT_THREAD, _ASYNC_WEIGHT_ERROR
    if _ASYNC_WEIGHT_THREAD is not None:
        _ASYNC_WEIGHT_THREAD.join()
        _ASYNC_WEIGHT_THREAD = None
    if _ASYNC_WEIGHT_ERROR is not None:
        err = _ASYNC_WEIGHT_ERROR
        _ASYNC_WEIGHT_ERROR = None
        raise RuntimeError(f"Async weight checkpoint failed: {err}") from err


def _snapshot_state_dict_to_cpu(state_dict: dict, *, trainable_keys: set[str] | None = None) -> dict:
    out = {}
    for k, v in state_dict.items():
        if trainable_keys is not None and k not in trainable_keys:
            continue
        t = v.detach()
        if t.device.type != "cpu":
            t = t.to("cpu", copy=True)
        else:
            t = t.clone()
        out[k] = t if t.is_contiguous() else t.contiguous()
    return out


def save_weights(
    accelerator,
    architecture,
    output_path: str,
    global_step: int,
    *,
    final: bool,
    async_save: bool = False,
    trainable_only: bool = False,
    on_complete=None,
) -> None:
    """Write the weights safetensors (the deploy artifact).

    Only rank-0 writes. ZeRO-1/2 (this repo's only stages, see
    ``training.zero_stage``) replicates the bf16 params on every rank, so
    ``get_state_dict`` is rank-local: non-writers return immediately —
    otherwise every rank can clone the full state dict to host memory at once
    and exhaust the node during checkpointing.

    When ``async_save=True`` (and ``not final``), rank-0 snapshots tensors to CPU
    memory synchronously and writes the safetensors file in a background thread so
    training resumes immediately. ``trainable_only=True`` (periodic saves only;
    ``final=True`` always writes full deploy weights) omits unchanged frozen
    weights (e.g. UMT5/VAE) to halve D2H and disk I/O.
    """
    import threading
    from tqdm import tqdm

    if not accelerator.is_main_process:
        return
    wait_pending_weight_saves()
    ckpt_path = os.path.join(output_path, f"checkpoint_step_{global_step}.safetensors")
    unwrapped = accelerator.unwrap_model(architecture)
    trainable_keys = None
    if trainable_only and not final:
        trainable_keys = {name for name, p in unwrapped.named_parameters() if p.requires_grad}
    mode_tag = ("trainable-only " if trainable_keys is not None else "") + ("async " if (async_save and not final) else "")
    msg = f"[checkpoint] Saving {'final ' if final else ''}{mode_tag}step {global_step} -> {ckpt_path}"
    logger.info(msg)
    tqdm.write(msg)
    state_dict = accelerator.get_state_dict(architecture)
    temporary_path = os.path.join(output_path, f".checkpoint_step_{global_step}.safetensors.tmp")

    def _write_and_commit(sd: dict) -> None:
        try:
            unwrapped.save_checkpoint(temporary_path, state_dict=sd)
            os.replace(temporary_path, ckpt_path)
            done_msg = f"[checkpoint] Saved{' final' if final else ''}: {ckpt_path}"
            logger.info(done_msg)
            tqdm.write(done_msg)
            if on_complete is not None:
                on_complete()
        finally:
            if os.path.isfile(temporary_path):
                os.remove(temporary_path)

    if async_save and not final:
        cpu_sd = _snapshot_state_dict_to_cpu(state_dict, trainable_keys=trainable_keys)
        del state_dict

        def _worker():
            global _ASYNC_WEIGHT_ERROR
            try:
                _write_and_commit(cpu_sd)
            except BaseException as exc:
                _ASYNC_WEIGHT_ERROR = exc
                logger.exception("[checkpoint] Async save failed for %s", ckpt_path)

        global _ASYNC_WEIGHT_THREAD
        _ASYNC_WEIGHT_THREAD = threading.Thread(target=_worker, name=f"ckpt-save-{global_step}", daemon=False)
        _ASYNC_WEIGHT_THREAD.start()
        return

    if trainable_keys is not None:
        state_dict = {k: v for k, v in state_dict.items() if k in trainable_keys}
    _write_and_commit(state_dict)


def publish_checkpoint(output_path: str, publish_dir: str, step: int) -> None:
    """Atomically expose deploy weights and run assets under a numbered directory."""
    from pathlib import Path
    from shutil import copytree
    from tempfile import TemporaryDirectory

    from safetensors import safe_open

    source = Path(output_path)
    root = Path(publish_dir)
    target = root / str(step)
    weights = source / f"checkpoint_step_{step}.safetensors"
    if target.exists():
        if weights.samefile(target / weights.name):
            return
        raise FileExistsError(f"Checkpoint already published at {target}")
    with safe_open(weights, framework="pt") as artifact:
        if not artifact.keys():
            raise ValueError(f"No tensors in checkpoint {weights}")

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{step}-", dir=root) as temp:
        staging = Path(temp)
        os.link(weights, staging / weights.name)
        os.link(source / "config.yaml", staging / "config.yaml")
        for name in ("initialization.json", "training_data_contract.json",
                     "normalization_sources.json", "normalization_stats.json", "normalization_stats.npy"):
            if (source / name).is_file():
                os.link(source / name, staging / name)
        for name in ("normalization", "tokenizer"):
            if (source / name).is_dir():
                copytree(source / name, staging / name, copy_function=os.link)
        staging.rename(target)
    logger.info("[checkpoint] Published step %s at %s", step, target)


def save_full_state(accelerator, output_path: str, global_step: int, opt_step: int, epoch: int,
                    *, batches_per_epoch: int | None = None, grad_accum: int | None = None) -> None:
    """Write full Accelerate state to ``accel_state_step_N/`` for resume.

    ALL ranks enter (DeepSpeed shards optimizer state per-rank). rank-0 writes the
    ``trainer_state.json`` marker last (atomic) so a half-written dir is never picked
    by ``find_latest_accel_state``.
    """
    import json

    if any(type(value) is not int or value < 0 for value in (global_step, opt_step, epoch)):
        raise ValueError("Saved global_step, opt_step and epoch must be nonnegative integers")
    state_dir = os.path.join(output_path, f"accel_state_step_{global_step}")
    if (batches_per_epoch is None) != (grad_accum is None):
        raise ValueError("Checkpoint layout requires both batches_per_epoch and grad_accum")
    if batches_per_epoch is not None:
        compute_resume_position(global_step, batches_per_epoch, grad_accum, require_boundary=True)
    if accelerator.is_main_process:
        os.makedirs(state_dir, exist_ok=True)
        # A retried write must not retain an earlier completion marker.
        marker = os.path.join(state_dir, "trainer_state.json")
        if os.path.isfile(marker):
            os.remove(marker)
    accelerator.wait_for_everyone()
    accelerator.save_state(state_dir)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        meta = {"global_step": int(global_step), "opt_step": int(opt_step), "epoch": int(epoch)}
        if batches_per_epoch is not None:
            meta.update(checkpoint_format_version=2, optimizer_boundary=True,
                        batches_per_epoch=int(batches_per_epoch), gradient_accumulation_steps=int(grad_accum))
        meta_path = os.path.join(state_dir, "trainer_state.json")
        tmp_path = meta_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(meta, f)
        os.replace(tmp_path, meta_path)
    accelerator.wait_for_everyone()


def load_full_state(accelerator, state_dir: str) -> dict:
    """Restore optimizer/scheduler/RNG/model from ``state_dir`` (call AFTER prepare).

    Returns the ``trainer_state.json`` contents (global_step / opt_step / epoch).
    """
    import json

    accelerator.load_state(state_dir)
    meta_path = os.path.join(state_dir, "trainer_state.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    return {"global_step": 0, "opt_step": 0, "epoch": 0}


# --- Discovery (locate latest step) ---


def step_num(path: str, prefix: str = "checkpoint_step_") -> int:
    m = re.search(rf"{prefix}(\d+)", path)
    return int(m.group(1)) if m else 0


def find_latest_weights(run_dir: str) -> str:
    """Return the highest-step ``checkpoint_step_N.safetensors`` or ``model.safetensors`` in *run_dir*.

    Used by the finetune path. Malformed names are skipped; step-0-only triggers
    a warning (likely a crash before the first real save).
    """
    files = _glob.glob(os.path.join(run_dir, "checkpoint_step_*.safetensors"))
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
            logger.warning("Latest checkpoint in %s is step 0 (%s); verify before finetune.", run_dir, latest_path)
        return latest_path
    canonical = os.path.join(run_dir, "model.safetensors")
    if os.path.isfile(canonical):
        return canonical
    raise FileNotFoundError(
        f"No model.safetensors or checkpoint_step_<int>.safetensors found in {run_dir}"
    )


def find_latest_accel_state(run_dir: str) -> str | None:
    """Return the highest-step *usable* ``accel_state_step_N/`` in *run_dir*, or None.

    Usable = ``trainer_state.json`` present. ``save_full_state`` writes that marker
    atomically AFTER ``accelerator.save_state`` returns, so its presence proves the
    (possibly large / sharded) state finished writing. DeepSpeed's ``save_state``
    writes a ``pytorch_model/`` dir and no ``random_states_*.pkl``, so the marker —
    not RNG files — is the completion signal. Half-written dirs lack it and are skipped.
    """
    if not run_dir or not os.path.isdir(run_dir):
        return None
    best: tuple[int, str] | None = None
    for name in os.listdir(run_dir):
        if not name.startswith("accel_state_step_"):
            continue
        state_dir = os.path.join(run_dir, name)
        if not os.path.isfile(os.path.join(state_dir, "trainer_state.json")):
            continue
        step = step_num(name, "accel_state_step_")
        if best is None or step > best[0]:
            best = (step, state_dir)
    return best[1] if best else None


# --- Resume position (pure math) ---


def compute_resume_position(global_step: int, batches_per_epoch: int, grad_accum: int,
                            *, require_boundary: bool = False) -> tuple[int, int, int]:
    """Map a resumed ``global_step`` to ``(start_epoch, skip_first_batches, aligned_global_step)``.

    ``skip`` is floored to a grad_accum boundary so the first optimizer step after
    resume sees a full accumulation cycle; ``aligned_global_step`` pulls ``global_step``
    back to that same boundary so the floored-off batches are not re-trained and the
    per-step seed (keyed on global_step) stays matched. No-op at grad_accum=1.
    Production resume passes require_boundary=True and rejects partial windows
    instead; the flooring behavior is retained only for legacy helper callers.
    """
    if any(type(value) is not int for value in (global_step, batches_per_epoch, grad_accum)):
        raise ValueError("Resume steps, epoch length and accumulation must be integers")
    if global_step < 0 or batches_per_epoch < 1 or grad_accum < 1:
        raise ValueError("Resume step must be nonnegative; epoch length and accumulation must be positive")
    start_epoch = global_step // batches_per_epoch
    skip = global_step % batches_per_epoch
    if grad_accum > 1 and skip % grad_accum != 0:
        if require_boundary:
            raise ValueError(
                f"Step {global_step} is inside a gradient accumulation window "
                f"(batches_per_epoch={batches_per_epoch}, gradient_accumulation_steps={grad_accum}); "
                "use an optimizer boundary or an epoch boundary."
            )
        skip = (skip // grad_accum) * grad_accum
    aligned_global_step = start_epoch * batches_per_epoch + skip
    return start_epoch, skip, aligned_global_step


# --- Retention / finalize (prune) ---


def validate_checkpoint_retention(keep_last_k: int, name: str = "keep_last_k_ckpts") -> None:
    """-1 keeps all checkpoints; positive integers keep that many recent ones."""
    if type(keep_last_k) is not int or keep_last_k == 0 or keep_last_k < -1:
        raise ValueError(f"{name} must be -1 (keep all) or a positive integer")


def manage_checkpoints(output_dir: str, keep_last_k: int):
    """Keep only the most recent *keep_last_k* checkpoints.

    Prunes ``checkpoint_step_*`` (weights, files) and ``accel_state_step_*``
    (resume state, dirs) in lockstep so a kept weights file always retains its
    sibling state dir. ``-1`` retains all pairs; zero/other negative values fail
    before any filesystem mutation.
    """
    import shutil

    validate_checkpoint_retention(keep_last_k)
    if keep_last_k == -1:
        return
    files = _glob.glob(os.path.join(output_dir, "checkpoint_step_*"))
    files.sort(key=lambda p: step_num(p, "checkpoint_step_"))
    while len(files) > keep_last_k:
        old = files.pop(0)
        if os.path.isfile(old):
            os.remove(old)
            logger.info("Removed old checkpoint: %s", old)

    state_dirs = [p for p in _glob.glob(os.path.join(output_dir, "accel_state_step_*")) if os.path.isdir(p)]
    state_dirs.sort(key=lambda p: step_num(p, "accel_state_step_"))
    while len(state_dirs) > keep_last_k:
        old = state_dirs.pop(0)
        try:
            shutil.rmtree(old)
            logger.info("Removed old accelerate state dir: %s", old)
        except OSError as e:
            logger.warning("Failed to remove old accelerate state dir %s: %s", old, e)


def manage_full_state_checkpoints(output_dir: str, keep_last_k: int = -1):
    """Prune completed resume states independently of retained deploy weights.

    Rank zero calls this only after save_full_state's completion barrier. Ignore
    incomplete writes and symlinks; never delete the latest usable checkpoint.
    """
    import shutil
    from pathlib import Path

    validate_checkpoint_retention(keep_last_k, "keep_last_k_full_states")
    if keep_last_k == -1:
        return
    root = Path(output_dir)
    complete = []
    for path in root.glob("accel_state_step_*"):
        match = re.fullmatch(r"accel_state_step_(\d+)", path.name)
        if not match or path.is_symlink() or not path.is_dir():
            continue
        marker = path / "trainer_state.json"
        if not marker.is_file():
            continue
        try:
            meta = json.loads(marker.read_text())
        except (ValueError, OSError):
            continue
        step = int(match.group(1))
        if meta.get("global_step") == step and meta.get("optimizer_boundary") is True:
            complete.append((step, path))
    complete.sort()
    for _, path in complete[:-keep_last_k]:
        shutil.rmtree(path)
        logger.info("Removed superseded complete resume state: %s", path)


def finalize_keep_weights_only(output_dir: str, keep_last_k: int = 1):
    """Training-complete cleanup: drop all resume state, keep recent weights.

    Removes every ``accel_state_step_*`` dir and every ``checkpoint_step_*.safetensors``
    except the most recent *keep_last_k*. Rank-0 only — caller must guard.
    """
    import shutil

    validate_checkpoint_retention(keep_last_k)
    for d in _glob.glob(os.path.join(output_dir, "accel_state_step_*")):
        if os.path.isdir(d):
            try:
                shutil.rmtree(d)
                logger.info("Removed accelerate state dir: %s", d)
            except OSError as e:
                logger.warning("Failed to remove accelerate state dir %s: %s", d, e)

    files = _glob.glob(os.path.join(output_dir, "checkpoint_step_*.safetensors"))
    files.sort(key=lambda p: step_num(p, "checkpoint_step_"))
    num_to_remove = 0 if keep_last_k == -1 else max(0, len(files) - keep_last_k)
    for old in files[:num_to_remove]:
        if os.path.isfile(old):
            os.remove(old)
            logger.info("Removed old checkpoint after training completion: %s", old)
