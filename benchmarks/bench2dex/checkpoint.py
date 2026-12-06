"""CPU-only inspection of self-contained Bench2Dex model exports."""
import hashlib
import json
import re
import struct
from pathlib import Path

from benchmarks.bench2dex.runtime import TOUCHWAM_VERSION, export_tasks

LEGACY_SLOTS = ["0-8", "10-12", "14-26", "28-31", "34-42", "44-46", "48-60", "62-65"]

MODEL_VARIANTS = {
    "touchwam-va": "joint_self_attn",
    "touchwam-regions": "touchwam_regions",
}

def complete_checkpoint(directory, name=None):
    directory = Path(directory)
    if name:
        if Path(name).name != name:
            raise ValueError("--ckpt-name must be a filename within --ckpt-dir")
        path = directory / name
    else:
        candidates = [p for p in directory.glob("checkpoint_step_*.safetensors") if re.fullmatch(r"checkpoint_step_\d+\.safetensors", p.name)]
        if not candidates:
            raise FileNotFoundError(f"No completed checkpoint filename under {directory}")
        path = max(candidates, key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Checkpoint transfer incomplete: {path}")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid safetensors header")
        header = json.loads(handle.read(size))
    offsets = sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__")
    end = 0
    for start, stop in offsets:
        if start != end or stop < start:
            raise ValueError("Invalid safetensors data offsets")
        end = stop
    if not offsets or path.stat().st_size != 8 + size + end:
        raise ValueError(f"Checkpoint transfer incomplete: {path}")
    return path


def inspect_export(directory, *, expected_model=None, verify_sha256=False):
    """Check the deployment contract using small sidecars and the tensor header.

    This does not allocate a model, initialize CUDA or use training caches.
    Strict tensor loading remains the deployment loader's responsibility.
    """
    import yaml

    from touchwam.data.utils.stats_io import resolve_normalization_stats_path

    directory = Path(directory).resolve()
    required = ("config.yaml", "robot.urdf", "active_dof_maps.yml", "benchmark_metadata.json")
    missing = [name for name in required if not (directory / name).is_file()]
    if resolve_normalization_stats_path(directory) is None:
        missing.append("normalization_stats.json")
    tokenizer = directory / "tokenizer"
    if not tokenizer.is_dir() or not any(tokenizer.iterdir()):
        missing.append("tokenizer/")
    if missing:
        raise ValueError("Incomplete evaluation export; missing: " + ", ".join(missing))
    meta = json.loads((directory / "benchmark_metadata.json").read_text())
    filename = meta.get("checkpoint_filename")
    if not isinstance(filename, str) or not re.fullmatch(r"checkpoint_step_\d+\.safetensors", filename):
        raise ValueError("benchmark_metadata.json needs a checkpoint_step_N.safetensors filename")
    weight = complete_checkpoint(directory, filename)
    # Evaluation and the deployment loader select the latest step. Do not let
    # metadata for an older file silently describe a different loaded model.
    latest = complete_checkpoint(directory)
    if latest != weight:
        raise ValueError("Export contains a newer checkpoint than benchmark_metadata.json; export one selected model")
    digest = meta.get("checkpoint_sha256", "")
    if meta.get("checkpoint_bytes") != weight.stat().st_size or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("Invalid checkpoint size/SHA256 in benchmark_metadata.json")
    prompts = meta.get("task_prompts", {})
    if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts.values()):
        raise ValueError("Evaluation export must contain one prompt per evaluated task")
    tasks = export_tasks(meta)
    cfg = yaml.safe_load((directory / "config.yaml").read_text())
    model = cfg.get("model", {})
    arch = model.get("architecture", {})
    variant = arch.get("variant")
    if expected_model is not None:
        if expected_model not in MODEL_VARIANTS:
            raise ValueError(f"Unknown expected model: {expected_model}")
        if arch.get("framework") != "dual_system" or variant != MODEL_VARIANTS[expected_model]:
            raise ValueError(f"Expected {expected_model}, got {arch.get('framework')}/{variant}")
    summary = dict(checkpoint_dir=str(directory), checkpoint_filename=filename,
                   checkpoint_bytes=weight.stat().st_size, checkpoint_sha256=digest,
                   sha256_verified=False, framework=arch.get("framework"), variant=variant,
                   action_dim=arch.get("action_dim"), state_dim=arch.get("state_dim"),
                   tasks=list(tasks), robot_key=meta.get("robot_key", "multi_iiwa7_with_sharpa"))
    if variant == "touchwam_regions":
        from touchwam.tactile.bench2dex_online import validate_contract
        with weight.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(size))
        saved = header.get("__metadata__", {})
        spec = json.loads(saved.get("tactile_spec", "null"))
        if (saved.get("model_version") != TOUCHWAM_VERSION
                or meta.get("model_version") != TOUCHWAM_VERSION
                or saved.get("tactile_schema") != "tactile_regions_v1"
                or not isinstance(spec, dict) or spec != meta.get("tactile_spec")):
            raise ValueError("Regional checkpoint/export tactile identity mismatch")
        from touchwam.tactile.bench2dex_online import NORMALIZATION, REGIONS
        validate_contract(dict(spec, schema=saved["tactile_schema"], model_version=saved["model_version"]),
                          meta.get("tactile_regions") or REGIONS, meta.get("tactile_normalization") or NORMALIZATION)
        slots = meta.get("embodiment", {}).get("unify_action_map", LEGACY_SLOTS)
        dl = cfg["dataloader"]
        # Phase-2 models: quantile tables, relative or absolute end-effector actions (the client composes
        # relative chunks with the proprio it sent, see policy.py).
        phase2 = dl.get("type") == "bench2dex_touchwam_phase2"
        if phase2 and (dl.get("action_space") not in ("relative", "absolute")
                       or meta.get("action_space") != dl.get("action_space")):
            raise ValueError("Phase-2 export must record the training action_space")
        if (arch.get("action_dim") != 80 or arch.get("state_dim") != 80
                or dl.get("type") not in ("bench2dex_touchwam_native", "bench2dex_touchwam_phase2")
                or dl.get("action_mode") != "eef"
                or dl.get("normalize_mode") != ("quantile" if phase2 else "min-max") or not dl.get("unify_action")
                or dl.get("unify_action_map") != slots or dl.get("unify_state_map") != slots
                or meta.get("unify_action_map") != slots):
            raise ValueError("Regional action/state deployment mapping differs from training")
        summary.update(tactile=True, model_version=saved["model_version"], tactile_spec=spec,
                       action_space=meta.get("action_space", "absolute"))
    if verify_sha256:
        h = hashlib.sha256()
        with weight.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual != digest:
            raise ValueError("Checkpoint SHA256 mismatch")
        summary["sha256_verified"] = True
    return summary
