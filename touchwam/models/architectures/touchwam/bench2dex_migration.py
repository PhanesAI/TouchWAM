"""Explicit metadata-only fine-tune of a completed pretrained checkpoint."""
import copy
import json
import struct

# Phase-2 checkpoints (unified latent encoder, tactile.future_clock=dataset): Bench2Dex rows are 20 Hz,
# so only the tactile clock changes (history rows -3..0 at 20 Hz, future frames 4 dataset rows apart);
# no tensor and no other tactile setting may change.
POLICY_PHASE2 = "bench2dex_phase2_20hz_v1"


def validate_metadata(metadata, target_metadata, policy):
    if policy != POLICY_PHASE2:
        raise ValueError("Unknown tactile metadata migration")
    old = json.loads(metadata["tactile_spec"])
    target = json.loads(target_metadata["tactile_spec"])
    for key, value in target_metadata.items():
        if key != "tactile_spec" and metadata.get(key) != value:
            raise ValueError(f"Checkpoint identity mismatch: {key}")
    if old.get("fps") != 30 or old.get("future_clock") != "dataset" or old.get("prediction") != "latent":
        raise ValueError("Migration requires the 30 Hz latent checkpoint with dataset-clock futures")
    expected = copy.deepcopy(old)
    expected.update(fps=20)
    if target != expected:
        diff = sorted(k for k in set(old) | set(target) if old.get(k) != target.get(k))
        raise ValueError(f"Only the tactile fps may change in a Bench2Dex fine-tune; differs: {diff}")
    return dict(policy=policy, source_tactile_spec=old, target_tactile_spec=target,
                optimizer_resumed=False, reset_gates=False, initialized_tensor_names=[])


def _raw_header(path):
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        size = struct.unpack("<Q", prefix)[0]
        if size > 16 * 1024 * 1024:
            raise ValueError("Unreasonable checkpoint header")
        return stream.read(size)


def read_header(path):
    return json.loads(_raw_header(path))


def load_metadata_finetune(model, path, policy):
    from safetensors.torch import load_file

    header = read_header(path)
    audit = validate_metadata(header["__metadata__"], model.checkpoint_metadata, policy)
    weights = load_file(path)
    current = model.state_dict()
    # A proprio-history model started from a checkpoint without it: the history encoder keeps its
    # constructor values (zero output layer = the old function); every other tensor loads strictly.
    new = {k for k in current if k.startswith("proprio_history_encoder.") and k not in weights}
    if weights.keys() != current.keys() - new or any(weights[k].shape != current[k].shape for k in weights):
        raise ValueError("Metadata-only finetune requires every tensor key and shape to match")
    result = model.load_state_dict(weights, strict=not new, assign=any(p.is_meta for p in model.parameters()))
    if new and (set(result.missing_keys) != new or result.unexpected_keys):
        raise ValueError(f"Proprio-history warm start: {result}")
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Checkpoint loading left meta tensors")
    model._apply_training_policy()
    audit.update(source=str(path), source_header_sha256=None,
                 reused_tensor_names=sorted(weights), strict_tensor_loading=True,
                 **({"proprio_history_zero_output": sorted(new)} if new else {}))
    return audit
