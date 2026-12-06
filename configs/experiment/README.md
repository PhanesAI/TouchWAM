# TouchWAM Experiment Configs

Experiment configs are layered with Hydra defaults:

1. `configs/touchwam/base.yaml` — model defaults (`configs/model/touchwam.yaml`), optimizer, and training accelerations.
2. `configs/touchwam/pretrain.yaml` / `configs/touchwam/posttrain.yaml` — stage defaults (post-training uses offline text caches; enable training-time RTC with `training.rtc.enabled=true` on post-training configs, or `+training.rtc.enabled=true` on pretraining configs).
3. `configs/experiment/{pretrain,posttrain_sim}/<name>.yaml` — dataset, schedule, and task overrides.

## Entry Points

| Config Name | Stage | Description |
|---|---|---|
| `experiment/pretrain/touchwam` | Pretrain | Generic TouchWAM pretraining template (`configs/dataloader/touchwam_pretrain_example.yaml`) |
| `experiment/posttrain_sim/bench2dex_phase2` | Sim Post-train | Bench2Dex dexterous manipulation fine-tuning |
| `experiment/posttrain_sim/bench2dex_phase2_phist` | Sim Post-train | Bench2Dex fine-tuning with 6 s proprioception history (repeated-step tasks) |
| `experiment/posttrain_sim/univtac_phase2` | Sim Post-train | UniVTAC unified tactile + `eef_base_delta` fine-tuning |
| `experiment/posttrain_sim/dexjoco_phase2` | Sim Post-train | DexJoCo relative EEF + 24-slot Allegro fine-tuning (video-action) |
| `experiment/posttrain_sim/dexjoco_tactile_phase2` | Sim Post-train | DexJoCo visuotactile (DJ-TFA-2.0-palmar) fine-tuning |
| `experiment/posttrain_sim/handson` | Sim Post-train | HandsOn relative EEF + dexterous hand fine-tuning |

## Environment Variables

The configs read paths with `${oc.env:VAR,default}`. An unset variable falls back to the local placeholder shown below (relative to the launch directory), so set the variable or pass the config key as a Hydra override. Bench2Dex has no variables: pass `dataloader.manifest_path`, `dataloader.stats_path` and `dataloader.action_space` directly.

| Variable | Used by | Sets | Fallback |
|---|---|---|---|
| `TOUCHWAM_BASE_CKPT` | `pretrain/touchwam` | `training.finetune_ckpt_path` (base checkpoint, e.g. `TouchWAM-Pretrain`) | `./checkpoints/base` |
| `TOUCHWAM_PRETRAIN_CKPT` | all `posttrain_sim/*` | `training.finetune_ckpt_path` (checkpoint to fine-tune, e.g. `TouchWAM-Pretrain`) | `./checkpoints/pretrain` |
| `TOUCHWAM_TACTILE_ENCODER_ROOT` | all (`configs/model/touchwam.yaml`) | `model.architecture.tactile.observation_encoder.root` (frozen tactile encoder directory) | `./models/touchwam-tactile-encoder`; if that path is missing, training and serving use the checkpoint's bundled `tactile_encoder/`. `scripts/tactile_encoder/latent_statistics.py` has no fallback and needs it set |
| `TOUCHWAM_DATASET_DIR` | `pretrain/touchwam` | `dataloader.dataset_dir` (a published `TouchWAM-<Name>/` directory) | `./data/TouchWAM-SharpaDex` |
| `DEXJOCO_DATA_ROOT` | `dexjoco_phase2`, `dexjoco_tactile_phase2` | `dataloader.dataset_root` (directory holding the DexJoCo task folders, e.g. `.../DexJoCo-Datasets-LeRobot/dexjoco_lerobot_datasets`) | `./data/dexjoco` |
| `DEXJOCO_STATS_PATH` | `dexjoco_phase2`, `dexjoco_tactile_phase2` | `dataloader.stats_path` (`python -m touchwam.data.dexjoco_phase2 stats` output) | `./data/dexjoco/stats.npy` |
| `DEXJOCO_TACTILE_ROOT` | `dexjoco_tactile_phase2` | `dataloader.tactile_root` (DJ-TFA-2.0 tactile sidecar, not distributed) | `./data/dexjoco_tactile` |
| `DEXJOCO_TACTILE_STATS_FILE` | `dexjoco_tactile_phase2` | `...observation_encoder.statistics.file` (relative to the encoder root, or absolute) | `latent_statistics_dexjoco.safetensors` |
| `HANDSON_DATA_ROOT` | `handson` | `dataloader.data_root` (HandsOn LeRobot v2.1 publication) | `./data/handson` |
| `HANDSON_ACTION_STATS` | `handson` | `dataloader.action_stats_path` (`scripts/data/handson/prepare_stats.py` output) | `./data/handson/phase2_normalization_stats.json` |
| `UNIVTAC_DATA_ROOT` | `univtac_phase2` | `dataloader.data_root` (holds `univtac_<task>/` and `stats_phase2/<task>/`) | `./data/univtac` |
| `UNIVTAC_URDF` | `univtac_phase2` | `dataloader.urdf_path` (UniVTAC Franka URDF) | `${dataloader.data_root}/panda.urdf` |

> The test suite uses `DEXJOCO_DATA_ROOT` differently: there it is the parent directory that contains `DexJoCo-Datasets-LeRobot/` (see [`tests/README.md`](../../tests/README.md)).

Per-benchmark data preparation (statistics files, manifests, tactile latent statistics) is described in each guide under `benchmarks/<name>/README.md`, section **Training Data Preparation**. Post-training recipes also require `dataloader.text_cache_dir` (see [Offline Text Cache](../../README.md#offline-text-cache); pass `dataloader.text_cache_dir=null` to encode prompts online).

## Launching Locally

```bash
torchrun --nproc_per_node=8 scripts/train.py \
  --config-name experiment/pretrain/touchwam \
  training.finetune_ckpt_path=/path/to/TouchWAM-Pretrain \
  training.initialize_touch_from_base=false \
  dataloader.dataset_dir=/path/to/TouchWAM-SharpaDex
```
