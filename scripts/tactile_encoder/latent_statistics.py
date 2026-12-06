"""Measure the token statistics of the unified tactile encoder on TouchWAM's own tactile windows.

Latent tactile prediction (``tactile.prediction=latent``) standardises the encoder's tokens per
sensor, slot and channel, so that the flow targets have unit scale. This script draws windows from
every tactile source of a training configuration, encodes their history and future clips exactly
as the model does, and writes the mean and standard deviation of every sensor it met:

    python scripts/tactile_encoder/latent_statistics.py --output <file.safetensors> \
        [--samples 256] [--merge <older file>] -- \
        --config-name experiment/pretrain/touchwam [hydra overrides ...]

The statistics checksum in the configuration is not read (it is what this script produces).
Sources without tactile data are skipped; disable sources that are absent on this machine with
``dataloader.datasets.<name>.enabled=false``. ``--merge`` keeps the groups of an older file that
were measured with the same encoder weights and are not measured again here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from touchwam.data.registry import build_dataset  # noqa: E402
from touchwam.models.architectures.touchwam.unified import (  # noqa: E402
    STATISTICS_SCHEMA, UnifiedObservationEncoder, normalize_unified_spec)
from touchwam.tactile.regions import RGB_CODEC, collate_regions, observation_batch_shape  # noqa: E402


def univtac_calibration_digest(dataset):
    """Identify the task, training windows and tactile sampling contract, independent of mount paths."""
    contract = dataset.training_data_contract
    payload = {key: contract[key] for key in ("source_sha256", "source_fps", "train_episodes", "window_stride", "tactile")}
    payload["tasks"] = dataset.index.tasks
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=256, help="windows drawn from every tactile source")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--merge")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("hydra", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    hydra = [x for x in args.hydra if x != "--"]
    if len(hydra) < 2 or hydra[0] != "--config-name":
        parser.error("pass the training configuration after `--`: --config-name <entry> [overrides]")
    return args, hydra[1], hydra[2:]


def main():
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    args, entry, overrides = parse()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name=entry, overrides=overrides)
    tactile = OmegaConf.to_container(cfg.model.architecture.tactile, resolve=True)
    declared = dict(tactile["observation_encoder"])
    # The statistics pin is the output of this script, not an input.
    declared["statistics"] = dict(file="-", sha256="0" * 64)
    spec, root = normalize_unified_spec(declared)
    encoder = UnifiedObservationEncoder(spec, tactile["region_names"], root)
    weights, digest, step = encoder.load_weights()
    encoder.latent_mean.zero_()
    encoder.latent_std.fill_(1)  # encode() then returns the raw tokens
    encoder.weights_initialized.fill_(True)
    device = torch.device(args.device)
    encoder.to(device)
    history_times = torch.arange(1 - tactile["history"], 1, dtype=torch.float32) / tactile["fps"]
    streaming = tactile.get("future_target", "clip") == "streaming"
    future_times = (torch.arange(1, tactile["future_frames"] + 1, dtype=torch.float32)
                    * tactile["future_stride"] / tactile["fps"])

    dataset = build_dataset(cfg.dataloader, split="train")
    sources = list(zip(dataset._names, dataset._datasets)) if hasattr(dataset, "_datasets") else [("data", dataset)]
    count = len(encoder.encoder_names)
    shape = (count, encoder.tokens_per_region, encoder.width)
    total, square = (torch.zeros(shape, dtype=torch.float64, device=device) for _ in range(2))
    cells = torch.zeros(count, dtype=torch.float64, device=device)
    report = {}
    dataset_clocks = {}
    for name, source in sources:
        if "tactile" not in getattr(source, "training_modality", ""):
            continue
        generator = np.random.default_rng((args.seed, len(report)))
        chosen = generator.choice(len(source), size=min(args.samples, len(source)), replace=False).tolist()
        loader = DataLoader(Subset(source, chosen), batch_size=args.batch, num_workers=args.workers, collate_fn=list)
        seen = torch.zeros(count, dtype=torch.float64, device=device)
        for samples in loader:
            if tactile.get("future_clock") == "dataset":
                grids = dataset_clocks.setdefault(name, set())
                for sample in samples:
                    grid = torch.as_tensor(sample["future_tactile_times_s"], dtype=torch.float32)
                    if grid.shape != (tactile["future_frames"],) or not torch.isfinite(grid).all():
                        raise ValueError(f"{name}: missing or invalid dataset future tactile times")
                    grids.add(tuple(grid.tolist()))
            codec = samples[0]["tactile_codec"]
            batch = collate_regions(
                samples, map_size=tactile["rgb_map_size"] if codec == RGB_CODEC else tactile["map_size"],
                history=tactile["history"], future_frames=tactile["future_frames"],
                region_names=tactile["region_names"], sensor_names=tactile["sensor_names"], codec=codec,
                observation_map_size=observation_batch_shape(samples, spec), encoder_names=encoder.encoder_names,
                future_observation=True, future_context=tactile["history"] if streaming else 1)
            batch = {key: value.to(device) for key, value in batch.items()}
            for key in ("tactile_observation_maps", "future_tactile_observation_maps"):
                if batch[key].dtype == torch.uint8:  # the SharpaDex video tiles arrive as bytes
                    batch[key] = batch[key].float() * (1 / 255)
            ids = batch["tactile_encoder_ids"]
            present = batch["tactile_layout_present"]
            spatial, regions = batch["tactile_observation_spatial_valid"], batch["tactile_region_ids"]
            clips = [(batch["tactile_observation_maps"], batch["tactile_valid"], history_times, None)]
            if streaming:
                # The model's streaming targets: the history clip that ends at every future frame, newest frame kept.
                maps, context = batch["future_tactile_observation_maps"], batch["future_tactile_context_valid"]
                b, f = batch["future_tactile_valid"].shape[:2]
                clips.append((maps.reshape(b * f, tactile["history"], *maps.shape[2:]),
                              context.reshape(b * f, tactile["history"], -1), history_times, f))
            else:
                clips.append((batch["future_tactile_observation_maps"], batch["future_tactile_valid"], future_times, None))
            for maps, valid, times, per_sample in clips:
                layout = [x.repeat_interleave(per_sample, dim=0) if per_sample else x
                          for x in (present, spatial, ids, regions)]
                tokens, observed = encoder.encode(maps, valid & layout[0][:, None], *layout[1:], times.to(device))
                if per_sample:
                    tokens = tokens[:, -1].reshape(b, per_sample, *tokens.shape[2:])
                    observed = observed[:, -1].reshape(b, per_sample, -1) & batch["future_tactile_valid"]
                which = ids[:, None].expand_as(observed)[observed]
                values = tokens[observed].double()
                total.index_add_(0, which, values)
                square.index_add_(0, which, values.square())
                seen.index_add_(0, which, torch.ones_like(which, dtype=torch.float64))
        cells += seen
        report[name] = {encoder.encoder_names[i]: int(n) for i, n in enumerate(seen.tolist()) if n}
        print(f"{name}: {len(chosen)} windows, cells per sensor {report[name]}", flush=True)

    tensors, groups = {}, {}
    for index, sensor in enumerate(spec["sensors"]):
        n = cells[index]
        if n < 2:
            continue
        mean = total[index] / n
        std = (square[index] / n - mean.square()).clamp_min(0).sqrt()
        group = sensor["statistics"]
        if group in groups:
            raise ValueError(f"Two measured sensors share the statistics group {group}; measure them in one group run")
        if not (std > 1e-4).all():
            raise ValueError(f"{group}: a token value does not vary; too few or degenerate windows")
        tensors[f"mean.{group}"], tensors[f"std.{group}"] = mean.float().cpu(), std.float().cpu()
        groups[group] = dict(cells=int(n), mean_abs=float(mean.abs().mean()), std_mean=float(std.mean()),
                             std_min=float(std.min()), std_max=float(std.max()))
    if not tensors:
        raise SystemExit("No tactile window was encoded")
    merged = {}
    if args.merge:
        with safe_open(args.merge, framework="pt") as handle:
            old = handle.metadata() or {}
        if old.get("schema") != STATISTICS_SCHEMA or old.get("encoder_sha256") != digest:
            raise SystemExit("--merge: the older statistics were not measured with these encoder weights")
        older = json.loads(old["groups"])
        for key, value in load_file(args.merge).items():
            group = key.split(".", 1)[1]
            if group not in groups:
                tensors[key] = value
                merged[group] = older[group]
    clips = dict(history_times_s=history_times.tolist(), future_target="streaming" if streaming else "clip")
    if tactile.get("future_clock") == "dataset":
        clips.update(future_clock="dataset", future_stride_rows=tactile["future_stride"],
                     future_frames=tactile["future_frames"])
        grids = set().union(*dataset_clocks.values())
        if len(grids) == 1:
            clips["future_times_s"] = next(iter(grids))
        else:
            clips["future_times_s_by_source"] = {name: sorted(values) for name, values in dataset_clocks.items()}
    else:
        clips["future_times_s"] = future_times.tolist()
    metadata = dict(schema=STATISTICS_SCHEMA, encoder_sha256=digest, encoder_file=Path(weights).name,
                    encoder_step=str(step), groups=json.dumps({**merged, **groups}, sort_keys=True),
                    sources=json.dumps(report, sort_keys=True), merged_groups=json.dumps(sorted(merged)),
                    samples_per_source=str(args.samples), seed=str(args.seed),
                    clips=json.dumps(clips),
                    config=entry, overrides=json.dumps(list(overrides)))
    if cfg.dataloader.type == "univtac" and "UniVTACSim" in groups:
        metadata["univtac_calibration_sha256"] = univtac_calibration_digest(dataset)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output), metadata=metadata)
    from touchwam.models.architectures.touchwam.unified import file_sha256

    print(json.dumps(dict(output=str(output), sha256=file_sha256(output), groups={**merged, **groups}), indent=1))


if __name__ == "__main__":
    main()
