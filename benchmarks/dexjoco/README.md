# DexJoCo Evaluation

Two-process closed-loop evaluation connecting TouchWAM (`scripts/deploy.py` in the `touchwam` environment) and [DexJoCo](https://arxiv.org/abs/2605.16257) MuJoCo (`benchmarks/dexjoco/eval_dexjoco.py` in the `dexjoco` environment) over local WebSocket, supporting both video-action (`dexjoco_phase2`) and DJ-TFA-2.0 palmar visuotactile (`dexjoco_tactile_phase2`) checkpoints.

## Prerequisites

- Two Python environments: `touchwam` (policy server) and `dexjoco` (MuJoCo simulator).
- The `dexjoco` environment needs the DexJoCo simulator package (it provides `dexjoco_openpi_client` and `mujoco`) plus `numpy`, `scipy`, `pyyaml`, `imageio` (with `imageio-ffmpeg` for MP4 videos), `Pillow` and `websockets`. It does not need PyTorch.
- Run the client from the TouchWAM repository root with `PYTHONPATH=.`, so that `benchmarks.utils` and the lightweight `touchwam.dexjoco_geometry` / `touchwam.dexjoco_tactile` helpers import without installing TouchWAM in that environment.
- A checkpoint directory containing `model.safetensors` (or `checkpoint_step_*.safetensors`), `config.yaml`, `normalization_stats.json`, `action_contract.json`, `tokenizer/`, and bundled `tactile_encoder/`.

## Checkpoints

- **Video-action (`dexjoco_phase2`)**: the released [`PHANES-AI/TouchWAM-DexJoCo-VA`](https://huggingface.co/PHANES-AI/TouchWAM-DexJoCo-VA) is an 11-task checkpoint and can be evaluated directly:

```bash
hf download PHANES-AI/TouchWAM-DexJoCo-VA --local-dir ./checkpoints/TouchWAM-DexJoCo-VA
```

- **Visuotactile (`dexjoco_tactile_phase2`)**: no checkpoint is released. Train one yourself; this needs the DJ-TFA-2.0 tactile sidecar and a matching tactile collector, neither of which is distributed with this release.

## Training Data Preparation

`dexjoco_phase2` reads the DexJoCo LeRobot v3 datasets (11 task folders per variant):

```text
DexJoCo-Datasets-LeRobot/
├── dexjoco_lerobot_datasets/              # rand_obj variant -> DEXJOCO_DATA_ROOT
└── dexjoco_lerobot_datasets_rand_full/    # rand_full variant
```

1. Fit the action statistics for the variant you train on:

```bash
export DEXJOCO_DATA_ROOT=/path/to/DexJoCo-Datasets-LeRobot/dexjoco_lerobot_datasets
export DEXJOCO_STATS_PATH=/path/to/dexjoco_phase2_stats/dexjoco_rand_obj_relative_stats_v1.npy
python -m touchwam.data.dexjoco_phase2 stats \
  --dataset-root "$DEXJOCO_DATA_ROOT" \
  --action-space relative \
  --out "$DEXJOCO_STATS_PATH"
```

2. Build the text cache and launch training as in the main README ([Offline Text Cache](../../README.md#offline-text-cache), which uses this exact recipe). Use `dataloader.task_name=<task>` or `dataloader.tasks=[...]` to train on a subset of tasks.

For `dexjoco_tactile_phase2`, also set `DEXJOCO_TACTILE_ROOT` to the DJ-TFA-2.0 sidecar, then measure the DexJoCo tactile latent statistics. Keep the encoder's shipped statistics with `--merge` (the `statistics.file` of `configs/model/touchwam.yaml`, inside the tactile encoder directory):

```bash
export TOUCHWAM_TACTILE_ENCODER_ROOT=/path/to/TouchWAM-Pretrain/tactile_encoder  # required by this script
python scripts/tactile_encoder/latent_statistics.py \
  --output /path/to/latent_statistics_dexjoco.safetensors \
  --merge "$TOUCHWAM_TACTILE_ENCODER_ROOT/touchwam_latent_statistics_phase2_delta_frames_v1.safetensors" \
  -- --config-name experiment/posttrain_sim/dexjoco_tactile_phase2 dataloader.text_cache_dir=null
export DEXJOCO_TACTILE_STATS_FILE=/path/to/latent_statistics_dexjoco.safetensors
```

Then train with `model.architecture.tactile.observation_encoder.statistics.sha256=<sha256 of that file>` (the recipe pins the checksum of the original file).

## Run Evaluation

### 1. Start the Policy Server (`touchwam` env)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/deploy.py \
  --config configs/deploy_dexjoco.yaml \
  --ckpt-dir /path/to/checkpoint_dir \
  --port 8848
```

### 2. Run Closed-Loop Rollouts (`dexjoco` env)

Single task (50 episodes, `rand_obj`):

```bash
MUJOCO_GL=egl PYTHONPATH=. \
  python benchmarks/dexjoco/eval_dexjoco.py \
  --dexjoco-root /path/to/dexjoco \
  --task bimanual_assembly \
  --regime rand_obj \
  --port 8848 \
  --episodes 50 \
  --output ./outputs/dexjoco_eval
```

All 11 tasks sequentially:

```bash
MUJOCO_GL=egl PYTHONPATH=. \
  python benchmarks/dexjoco/eval_dexjoco.py \
  --dexjoco-root /path/to/dexjoco \
  --all-tasks \
  --regime rand_obj \
  --port 8848 \
  --episodes 50 \
  --output ./outputs/dexjoco_eval
```

### Multi-GPU Parallel Evaluation

Launch multiple policy servers across GPUs with dynamic 5-episode shard scheduling:

```bash
python benchmarks/dexjoco/eval_dexjoco_parallel.py \
  --ckpt-dir /path/to/checkpoint_dir \
  --ckpt-name model.safetensors \
  --dexjoco-root /path/to/dexjoco \
  --touchwam-python /path/to/touchwam/bin/python \
  --dexjoco-python /path/to/dexjoco/bin/python \
  --all-tasks --regime rand_obj --episodes 50 --shard-size 5 --save-videos 5 \
  --gpus 0,1,2,3,4,5,6,7 --servers-per-gpu 2 \
  --output ./outputs/dexjoco_eval_parallel
```

Pass `--resume` to skip already-completed shards.

## Protocol & Outputs

- **Regimes**: `--regime rand_obj` (default) or `--regime rand_full` (full visual randomization).
- **Tactile**: `--tactile-mode auto` (default) attaches a user-supplied `DJTFA2PalmarCollector` from `--tactile-collector-dir` (not distributed with this release) whenever the server advertises `DexJoCoPad` / `dexjoco_djtfa2`. Pass `--tactile-mode off` for vision-only rollouts.
- **Control**: 10 denoising steps, 32-step chunk, 16-step execution horizon (`configs/deploy_dexjoco.yaml`).
- **Outputs**: `<output>/<task>/results.json`, `<output>/summary.json`, and MP4 rollouts (`--save-videos -1` to keep all episodes).
