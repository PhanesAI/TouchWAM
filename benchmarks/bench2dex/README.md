# Bench2Dex Evaluation

Two-process closed-loop evaluation connecting TouchWAM (`scripts/deploy.py` in the `touchwam` environment) and [Bench2Dex](https://arxiv.org/abs/2609.15726) Isaac Sim (`run_policy.py` in the `bench2dex` environment) over local WebSocket, streaming 20 Hz multi-view RGB, proprioception, and fingertip tactile observations.

## Prerequisites

- Two Python environments: the `touchwam` environment (for model serving and orchestration) and the `bench2dex` Isaac Sim environment (must have `numpy`, `scipy`, `pyyaml`, and `websockets` installed).
- Export simulator paths before running:

```bash
export BENCH2DEX_ROOT=/path/to/Bench2Dex
export BENCH2DEX_PYTHON=/path/to/bench2dex/bin/python
```

- **Checkpoint**: no pretrained Bench2Dex checkpoint is released yet. Fine-tune `TouchWAM-Pretrain` with `experiment/posttrain_sim/bench2dex_phase2` (or `bench2dex_phase2_phist`) first, then export the run as described under [Setup](#setup).
- Run all commands below from the TouchWAM repository root (`$PWD` in the commands refers to it).

## Training Data Preparation

The recipes train one model per task from a per-task release built from the raw Bench2Dex teleoperation HDF5 files (the source files are read, never modified).

1. Build the release for one task (or `--task all`):

```bash
python scripts/data/bench2dex/build_pertask.py \
  --task <task> \
  --source-root /path/to/bench2dex_teleop_dataset \
  --assets-root /path/to/bench2dex_assets \
  --scenes-dir "$BENCH2DEX_ROOT/scenes" \
  --output-root /path/to/bench2dex_releases
```

`--source-root` holds `<task>/replay-generalization/`; `--assets-root` holds `active_dof_maps.yml` and `Robots_p/`. Each task lands in `/path/to/bench2dex_releases/<task>/` with `manifest.json`, `prepared/manifest.json`, and a `train_overrides.json` whose `overrides` list holds the Hydra overrides for this task (`dataloader.manifest_path`, `dataloader.task_name`, unify maps and tactile normalization). `python scripts/data/bench2dex/verify_pertask.py --output-root /path/to/bench2dex_releases` spot-checks the built releases.

2. Fit the action statistics (`relative` is the phase-2 action space; `absolute` is also supported):

```bash
python -m touchwam.data.bench2dex_phase2 stats \
  --manifest /path/to/bench2dex_releases/<task>/manifest.json \
  --action-space relative \
  --out /path/to/bench2dex_stats/<task>_relative.npy
```

3. Build the [offline text cache](../../README.md#offline-text-cache) with `--config-name experiment/posttrain_sim/bench2dex_phase2` and the same overrides, then train. Append every entry of the `overrides` list in `train_overrides.json` to the command:

```bash
torchrun --nproc_per_node=8 scripts/train.py \
  --config-name experiment/posttrain_sim/bench2dex_phase2 \
  training.finetune_ckpt_path=/path/to/TouchWAM-Pretrain \
  dataloader.stats_path=/path/to/bench2dex_stats/<task>_relative.npy \
  dataloader.action_space=relative \
  dataloader.text_cache_dir=/path/to/text_cache \
  <overrides from train_overrides.json>
```

## Setup

1. Apply the TouchWAM evaluation patch on top of upstream Bench2Dex commit `fd90dcc`:

```bash
git -C "$BENCH2DEX_ROOT" checkout fd90dcc
git -C "$BENCH2DEX_ROOT" apply "$PWD/benchmarks/bench2dex/patches/bench2dex-touchwam-eval.patch"
```

2. Prepare fixed evaluation scene anchors (50 scenes per task):

```bash
python scripts/data/bench2dex/prepare_eval_anchors.py \
  --manifest /path/to/bench2dex_releases/<task>/prepared/manifest.json \
  --bench-root "$BENCH2DEX_ROOT" \
  --output-dir /path/to/anchors
```

3. Export a fine-tuned training run into a self-contained evaluation bundle (hard-linked weights; keep on the same filesystem), precompute prompt embeddings, and verify integrity:

```bash
python -m benchmarks.bench2dex export \
  --run-dir /path/to/train_run \
  --step 8000 \
  --dataset-manifest /path/to/bench2dex_releases/<task>/manifest.json \
  --output /path/to/eval_ckpt

python scripts/precompute/build_prompt_embeds.py --ckpt-dir /path/to/eval_ckpt

python -m benchmarks.bench2dex check \
  --ckpt-dir /path/to/eval_ckpt \
  --expect-model touchwam-regions \
  --sha256
```

## Run Evaluation

Managed evaluation launches `scripts/deploy.py` with `configs/deploy_bench2dex_4090.yaml`, runs a short smoke check, and evaluates all tasks in the exported bundle:

```bash
python -m benchmarks.bench2dex eval \
  --managed \
  --ckpt-dir /path/to/eval_ckpt \
  --expect-model touchwam-regions \
  --anchor-root /path/to/anchors \
  --output-dir ./outputs/bench2dex_eval
```

Useful options:
- `--smoke-only`: run only the 32-step sanity rollout per task.
- `--episodes-per-task 20`: run a smaller subset for fast iteration.
- `--profiles none cov_only inv_only inv_cov`: evaluate all four generalization profiles.
- `--text-encoder-device cpu`: encode prompts on CPU instead of precomputed `prompt_embeds.safetensors`.
- `--keep-server` / `--use-existing-server` / `--port <port>`: reuse a running policy server across runs.
- Re-running with the same `--output-dir` resumes unfinished episodes automatically.

## Protocol & Outputs

- **Control**: 20 Hz control / 60 Hz physics; 10 denoising steps, 32-step generated chunk, 16-step execution horizon; bounded IK via URDF FK matching training.
- **Tactile**: requires full fingertip tactile observations at every step; missing frames are flagged as infrastructure errors.
- **Outputs**: `<output-dir>/summary.json` (`macro_stable_success_rate`), `<task>/<profile>/summary.json`, `<task>/<profile>/per_episode.jsonl`, `plan.json`, and 20 fps MP4 rollouts under `videos/`.
