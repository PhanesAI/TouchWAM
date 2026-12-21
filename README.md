<h1 align="center">TouchWAM</h1>

<p align="center"><strong>Unification Unlocks Scale for Tactile Dexterous World Action Models</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09653"><img src="https://img.shields.io/badge/arXiv-2612.09653-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv 2612.09653"></a>
  <a href="https://touchwam.phanes-ai.com/"><img src="https://img.shields.io/badge/Project%20Page-touchwam.phanes--ai.com-0A66C2.svg?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/collections/PHANES-AI/touchwam-models-6b14d2541caa2fabe363554b"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-TouchWAM-FFD21E.svg" alt="Hugging Face Models"></a>
  <a href="https://huggingface.co/collections/PHANES-AI/touchwam-datasets-6b14d259033bd05fdde3c6ca"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-1%2C106h-FFD21E.svg" alt="Hugging Face Datasets"></a>
  <br>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue.svg" alt="License: CC BY-NC 4.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch 2.7+">
</p>

<p align="center">
  <img src="assets/repo_images/teaser.png" alt="TouchWAM overview" width="100%">
</p>

## What is TouchWAM

**TouchWAM** is a three-stream visual–action–tactile World–Action Model (WAM) for dexterous manipulation. To pool heterogeneous robots, multi-fingered hands, and tactile sensors into a single scalable model, TouchWAM standardizes three cross-embodiment interfaces:

1. **Unified Tactile Latent**: A frozen unified tactile encoder ([`touchwam/tactile_encoder/`](touchwam/tactile_encoder/)) maps optical RGB gel images, deformation maps, pressure matrices, and 3-axis force points onto **67 canonical anatomical regions** (4 latent tokens per region and frame). See [`docs/touchwam/canonical_regions.md`](docs/touchwam/canonical_regions.md).
2. **Unified Anatomical Hand Slots**: Aligns diverse multi-fingered hands onto **24 anatomical joint slots per hand** in direct correspondence with the 67 tactile regions.
3. **Unified Arm Motion Frame**: Represents arm actions as chunk-start relative SE(3) end-effector deltas (`eef_base_delta`) in each robot's canonical base frame (`X` forward, `Y` left, `Z` up), packed into an 80-D unified action vector.

## Architecture

TouchWAM couples a **Wan2.2-TI2V-5B** video DiT and a Mixture-of-Transformers (**Action DiT**, width 1024) with **6 Tactile Flow Blocks** connected via zero-initialized, spectral- and bias-capped bidirectional residual bridges. All three modalities are trained jointly with flow matching:

<p align="center">
  <img src="assets/repo_images/architecture.png" alt="TouchWAM three-stream architecture" width="100%">
</p>

<details>
<summary><b>Unified Tactile Encoder &amp; Anatomical Hand Slots</b></summary>

<p align="center">
  <img src="assets/repo_images/tactile_encoder.png" alt="Unified tactile encoder architecture" width="96%">
</p>

<p align="center">
  <img src="assets/repo_images/hand_slots.png" alt="Unified 24 anatomical hand slots" width="96%">
</p>

</details>

### Repository Layout

```text
TouchWAM/
├── touchwam/
│   ├── models/           # Video DiT, ActionDiT, RegionalTouchWAMArchitecture, tactile bridges & sampler
│   ├── tactile_encoder/  # Frozen unified tactile encoder (image / contact grid / point stems)
│   ├── tactile/          # 67-region registry, layout composer, and online tactile buffers
│   ├── data/             # Unified eef_base_delta, snapshot readers, and benchmark datasets
│   ├── training/         # DeepSpeed ZeRO trainer, modality-aware optimizer, checkpointing
│   ├── serving/          # Policy server, ActionContract, sync/async + RTC executors, CUDA Graph & FP8 runtime
│   └── third_party/wan/  # Wan2.2 TI2V backbone & VAE
├── configs/
│   ├── model/            # Canonical TouchWAM (touchwam.yaml) & dual-system model configs
│   ├── touchwam/         # Layered base, pretrain, posttrain, and acceleration defaults
│   ├── experiment/       # Generic pretrain template & simulation post-training recipes
│   ├── dataloader/       # Example pretrain dataloader & benchmark post-training dataloaders
│   └── tactile_layouts/  # Declarative multi-sensor to canonical-region JSON layouts
├── benchmarks/
│   ├── bench2dex/        # Bench2Dex closed-loop Isaac Sim evaluation (WebSocket)
│   ├── dexjoco/          # DexJoCo closed-loop MuJoCo evaluation + multi-GPU runner (WebSocket)
│   ├── univtac/          # UniVTAC in-process Isaac Lab / TacEx visuotactile evaluation
│   ├── handson/          # HandsOn HTTP policy server for official Isaac Lab suite
│   └── utils/            # Reusable WebSocket transport and client helpers
├── scripts/              # train.py, deploy.py, prompt/text cache builders, data preparation tools
├── docs/touchwam/        # Frozen 67-region canonical tactile vocabulary spec & JSON registry
└── tests/                # CPU unit and regression test suite
```

## Installation

TouchWAM requires **Python >= 3.10** and **PyTorch >= 2.7.1 (< 3.0)** (CUDA 12.8 recommended).

### Option 1: Conda (Recommended)

```bash
conda create -n touchwam python=3.10 -y
conda activate touchwam

git clone https://github.com/PhanesAI/TouchWAM.git
cd TouchWAM

pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128

pip install -e ".[dev]"
```

### Option 2: Python `venv`

```bash
python3 -m venv .venv
source .venv/bin/activate

git clone https://github.com/PhanesAI/TouchWAM.git
cd TouchWAM

pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128

pip install -e ".[dev]"
```

> **Note:** `deepspeed` installs from source during `pip install`, so a C/C++ compiler (`gcc` / `g++`) must be available on `PATH`.

Dependencies are pinned to compatible ranges. A tested combination is Python 3.10, `torch==2.7.1+cu128`, `transformers==5.20.2`, `diffusers==0.41.0`, `deepspeed==0.18.9` and `accelerate==1.15.0` (NVIDIA driver 535, CUDA 12.8 wheels).

### Hardware Requirements

- **Inference**: BF16 serving needs one GPU with at least 24 GB of memory ([`configs/deploy_bench2dex_4090.yaml`](configs/deploy_bench2dex_4090.yaml) is tuned for a 24 GiB card). The `fp8_dynamic` / `fp8_static` profiles require compute capability 8.9 or newer (Ada, Hopper, Blackwell).
- **Training**: the recipes are tuned for 8 GPUs with 80 GB each (`torchrun --nproc_per_node=8`). `training.batch_size` is per GPU; on fewer or smaller GPUs, lower it and raise `training.gradient_accumulation_steps` to keep the effective batch size. `training.debug=true` runs a 20-step smoke test (checkpoint at step 10, constant LR).
- **Attention kernels**: FlashAttention 3 / 2 (`flash-attn`) or SageAttention are used automatically when installed; otherwise TouchWAM falls back to PyTorch SDPA. None of them is a required dependency.

## Pretrained Models & Datasets

### Released Model Checkpoints ([TouchWAM Models Collection](https://huggingface.co/collections/PHANES-AI/touchwam-models-6b14d2541caa2fabe363554b))

| Artifact | Description | Normalization Layout |
|---|---|---|
| [`TouchWAM-Pretrain`](https://huggingface.co/PHANES-AI/TouchWAM-Pretrain) | Pretrained three-stream TouchWAM foundation checkpoint | None (pretraining checkpoint) |
| [`TouchWAM-DexJoCo-VA`](https://huggingface.co/PHANES-AI/TouchWAM-DexJoCo-VA) | DexJoCo 11-task multi-task checkpoint | `normalization_stats.json` + `action_contract.json` |
| [`TouchWAM-HandsOn`](https://huggingface.co/PHANES-AI/TouchWAM-HandsOn) | HandsOn multi-task checkpoint | `normalization_sources.json` + `normalization/<hash>/normalization_stats.json` |
| [`TouchWAM-UniVTAC/<task>`](https://huggingface.co/PHANES-AI/TouchWAM-UniVTAC) | 8 per-task UniVTAC visuotactile checkpoints | `normalization_stats.json` per task |

### Companion Model: TouchAnything v2

**TouchAnything v2** is our companion video-to-hand tactile contact and relative intensity predictor on the MANO palmar surface (404 vertices, DINOv3 ViT-B/16 + geodesic surface decoder, 334 MB FP32, zero MANO mesh buffers), used to lift RGB manipulation videos into dense hand-contact annotations:

- **GitHub Code**: [`PhanesAI/TouchAnything_v2`](https://github.com/PhanesAI/TouchAnything_v2)
- **Hugging Face Weights**: [TouchAnything v2 Collection](https://huggingface.co/collections/PHANES-AI/touchanything-v2-6b17ed130cc3ba9e202b8e1a)

### Released Pretraining Datasets — 10 Public Subsets, 1,106 Hours ([TouchWAM Datasets Collection](https://huggingface.co/collections/PHANES-AI/touchwam-datasets-6b14d259033bd05fdde3c6ca))

Each published dataset directory (`TouchWAM-<Name>/`) follows a uniform layout (`core/`, `annotations/`, `specs/`), retains its upstream license and attribution in its dataset card, and can be opened directly via `load_published_dataset`:

- **Visuotactile (inline & offline tactile loading ready)**: [`TouchWAM-SharpaDex`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-SharpaDex) (295.9 h, multi-view RGB + inline Sharpa `tactile_deform` store).
- **RGB + unified EEF + tactile in `core/` (`video_action` snapshots)**: [`TouchWAM-RoCo`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-RoCo) (104.0 h, multi-view RGB + Sharpa `tactile_deform`), [`TouchWAM-HumanoidEveryday`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-HumanoidEveryday) (31.6 h, single-camera RGB + tactile arrays; pass `source="humanoid_everyday_g1"` or `source="humanoid_everyday_h1"`).
- **RGB + unified EEF + dexterous hands**: [`TouchWAM-RoboCOIN`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-RoboCOIN) (139.3 h total: `phase2` default 24.6 h with 24-slot dexterous hands & `eef_base_delta`, plus `phase1` 114.7 h multi-embodiment), [`TouchWAM-Dexora`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-Dexora) (41.4 h, multi-view RGB, 24-slot), [`TouchWAM-Dex3`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-Dex3) (2.5 h, multi-view RGB, 24-slot), [`TouchWAM-DexMulti`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-DexMulti) (1.2 h, single-camera RGB, 24-slot).
- **Multi-view RGB + unified EEF**: [`TouchWAM-RW-RL`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-RW-RL) (178.1 h, + EE wrench), [`TouchWAM-DROID`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-DROID) (163.4 h), [`TouchWAM-HABIT`](https://huggingface.co/datasets/PHANES-AI/TouchWAM-HABIT) (148.7 h).

> This initial public release covers **1,106 hours** across 10 curated subsets focused on visuotactile and dexterous manipulation. For inquiries regarding additional TouchWAM pretraining datasets, please contact `hitzhoujy@163.com`.

### Downloading Models & Datasets

Use the Hugging Face CLI and always pass `--local-dir`:

```bash
pip install -U "huggingface_hub[cli]"

# One checkpoint (each is about 23.3 GiB)
hf download PHANES-AI/TouchWAM-DexJoCo-VA --local-dir ./checkpoints/TouchWAM-DexJoCo-VA
hf download PHANES-AI/TouchWAM-Pretrain --local-dir ./checkpoints/TouchWAM-Pretrain

# One UniVTAC task checkpoint (lands in ./checkpoints/TouchWAM-UniVTAC/insert_HDMI)
hf download PHANES-AI/TouchWAM-UniVTAC --include "insert_HDMI/*" --local-dir ./checkpoints/TouchWAM-UniVTAC

# A small dataset to check your setup
hf download PHANES-AI/TouchWAM-Dex3 --repo-type dataset --local-dir ./data/TouchWAM-Dex3
```

- **Use `--local-dir`**: some tools write sidecar files into the checkpoint directory (for example `scripts/precompute/build_prompt_embeds.py` writes `<ckpt_dir>/prompt_embeds.safetensors`). This does not work well with the symlinked Hugging Face cache.
- **Sizes**: datasets range from about 1.1 GiB (`TouchWAM-DexMulti`) and 6.2 GiB (`TouchWAM-Dex3`) up to about 1.63 TiB (`TouchWAM-RoboCOIN`). Start with `TouchWAM-Dex3` or `TouchWAM-DexMulti`.

## Quick Start

### Checkpoint Directory Layout

Released and fine-tuned TouchWAM checkpoints are self-contained directories:

```text
<ckpt_dir>/
├── model.safetensors               # (or checkpoint_step_<N>.safetensors)
├── config.yaml                     # Model, backbone, and dataloader contract
├── model_manifest.json             # Release metadata and file checksums
├── normalization_stats.json        # (DexJoCo / UniVTAC; HandsOn uses normalization_sources.json + normalization/)
├── action_contract.json            # (optional explicit action contract, e.g. DexJoCo)
├── tokenizer/                      # UMT5-XXL tokenizer
└── tactile_encoder/                # Bundled frozen unified tactile encoder weights & latent statistics
```

- **Self-contained inference**: When `config.yaml` includes embedded `video_backbone.components` (true for all released checkpoints), inference via `touchwam-serve` or `scripts/deploy.py` loads all weights from `model.safetensors`, `tokenizer/`, and `tactile_encoder/` without requiring a separate `Wan2.2-TI2V-5B` download (`model.video_backbone.model_path` is only needed for from-scratch training or configs without embedded components).
- **Automatic resolution**: TouchWAM automatically resolves `model.safetensors` (or the latest `checkpoint_step_*.safetensors`), `normalization_stats.json` (falling back to `.npy` if present locally), and the bundled `<ckpt_dir>/tactile_encoder/` directory when `TOUCHWAM_TACTILE_ENCODER_ROOT` is unset.

### Loading Published Datasets

Any published TouchWAM dataset directory (`TouchWAM-<Name>/`) can be loaded directly via [`touchwam.data.snapshot.load_published_dataset`](touchwam/data/snapshot/published.py) (or configured for Hydra via `published_dataset_config`), including zero-preprocessing inline tactile reading for `TouchWAM-SharpaDex`:

```python
from touchwam.data.snapshot import load_published_dataset, published_dataset_config

# Visuotactile datasets (TouchWAM-SharpaDex auto-attaches its inline tactile store)
ds = load_published_dataset("/path/to/TouchWAM-SharpaDex")
sample = ds[0]

# Multi-source datasets require specifying source=:
ds_g1 = load_published_dataset("/path/to/TouchWAM-HumanoidEveryday", source="humanoid_everyday_g1")

# Inspect the resolved reader config dict (for mixture / Hydra configs):
cfg = published_dataset_config("/path/to/TouchWAM-DROID")
```

For large-scale distributed training on tactile datasets, you can also pre-export tactile sidecars offline via `scripts/data/export_tactile.py sharpa` and pass `tactile={"store": "sharpa", "root": "/path/to/tactile_export", "future_observations": True, "future_alignment": "video", "future_context": True}`.

### Pretraining Template

A minimal generic pretraining entry point is provided in [`configs/experiment/pretrain/touchwam.yaml`](configs/experiment/pretrain/touchwam.yaml) with [`configs/dataloader/touchwam_pretrain_example.yaml`](configs/dataloader/touchwam_pretrain_example.yaml) (`type: published_snapshot`). It is meant for continued pretraining and custom data mixtures. The public datasets are a subset of the TouchWAM pretraining data, so this template does not reproduce the full pretraining mixture.
- To **continue pretraining from `TouchWAM-Pretrain`** (`variant: touchwam_regions`) on a published dataset directory with `eef_base_delta` actions (see the note below the command), pass `training.initialize_touch_from_base=false` and `dataloader.dataset_dir`:

```bash
export TOUCHWAM_BASE_CKPT=/path/to/TouchWAM-Pretrain
# Optional: when unset, the checkpoint's bundled tactile_encoder/ is used
export TOUCHWAM_TACTILE_ENCODER_ROOT="$TOUCHWAM_BASE_CKPT/tactile_encoder"
torchrun --nproc_per_node=8 scripts/train.py \
  --config-name experiment/pretrain/touchwam \
  training.finetune_ckpt_path="$TOUCHWAM_BASE_CKPT" \
  training.initialize_touch_from_base=false \
  dataloader.dataset_dir=/path/to/TouchWAM-SharpaDex
```

- `TouchWAM-Pretrain` predicts chunk-relative `eef_base_delta` actions. Every published subset loads in that representation by default except `TouchWAM-DROID` and `TouchWAM-RW-RL` (as well as `TouchWAM-RoboCOIN` when selecting `snapshot="phase1"`), whose snapshots store non-`eef_base_delta` actions that do not match `TouchWAM-Pretrain`'s action space.
- To initialize the tactile branch from scratch on top of a dual-system (`joint_self_attn`) video-action base checkpoint, keep the default `training.initialize_touch_from_base=true`.
- Training runs are written to `training.output_path` (default `outputs/base_checkpoints`, relative to the launch directory), one timestamped run directory per launch (with the [checkpoint layout](#checkpoint-directory-layout) above).
- Every recipe reads its paths from environment variables with local placeholder fallbacks; see the [environment variable reference](configs/experiment/README.md#environment-variables).

### Offline Text Cache

Post-training recipes read prompt embeddings from an offline UMT5 cache, and `configs/touchwam/posttrain.yaml` makes `dataloader.text_cache_dir` a required value. Either build a cache, or pass `dataloader.text_cache_dir=null` to encode prompts online with the checkpoint's UMT5 text encoder during training (slower). Pretraining can optionally use a cache too.

Build the cache with the same config, checkpoint and data paths as the training run. Hydra overrides go after `--`; the example below sets the paths through environment variables, so it needs none:

```bash
export TOUCHWAM_PRETRAIN_CKPT=/path/to/TouchWAM-Pretrain
export DEXJOCO_DATA_ROOT=/path/to/DexJoCo-Datasets-LeRobot/dexjoco_lerobot_datasets
export DEXJOCO_STATS_PATH=/path/to/dexjoco_rand_obj_relative_stats_v1.npy
CACHE=/path/to/text_cache/dexjoco_phase2

python scripts/precompute/build_text_cache.py encode --out "$CACHE" \
  --shard 0 --num-shards 1 --config-name experiment/posttrain_sim/dexjoco_phase2
python scripts/precompute/build_text_cache.py finalize --out "$CACHE" \
  --num-shards 1 --config-name experiment/posttrain_sim/dexjoco_phase2
python scripts/precompute/build_text_cache.py verify --out "$CACHE"
```

Then pass `dataloader.text_cache_dir="$CACHE"` to `scripts/train.py` (see the fine-tuning example below). For a published dataset, `encode --snapshot <dir>` with the directory that holds the dataset's `SNAPSHOT.json` encodes its text table directly. Training only accepts a verified cache: `verify` writes a `VERIFIED-<hostname>.json` stamp, so run it once on every node that reads the cache.

### Simulation Post-Training

All simulation post-training recipes inherit `configs/model/touchwam.yaml` via `configs/touchwam/posttrain.yaml` (see [`configs/experiment/README.md`](configs/experiment/README.md)):

| Entry Point | Benchmark | Modality / Notes |
|---|---|---|
| `experiment/posttrain_sim/bench2dex_phase2` | Bench2Dex | 20 Hz tactile clock migration + dexterous hand |
| `experiment/posttrain_sim/bench2dex_phase2_phist` | Bench2Dex | Adds 6 s proprioception history for repeated-step tasks |
| `experiment/posttrain_sim/dexjoco_phase2` | DexJoCo | Relative EEF + 24-slot Allegro (`video_action`) |
| `experiment/posttrain_sim/dexjoco_tactile_phase2` | DexJoCo | Visuotactile (`DJ-TFA-2.0-palmar`, append-only sensor migration; compute `DEXJOCO_TACTILE_STATS_FILE` via `scripts/tactile_encoder/latent_statistics.py`) |
| `experiment/posttrain_sim/univtac_phase2` | UniVTAC | Dual-jaw optical RGB tactile + `eef_base_delta` (prepare stats with `scripts/data/prepare_univtac.py --data-dir ... --stats-path ... --urdf-path ... --action-mode eef_base_delta` and `scripts/tactile_encoder/latent_statistics.py`) |
| `experiment/posttrain_sim/handson` | HandsOn | Relative EEF + Wuji-20 dexterous hand |

> **Data preparation:** every recipe needs benchmark data and normalization statistics that you prepare locally. The steps are in each benchmark guide under **Training Data Preparation**: [Bench2Dex](benchmarks/bench2dex/README.md#training-data-preparation), [DexJoCo](benchmarks/dexjoco/README.md#training-data-preparation), [UniVTAC](benchmarks/univtac/README.md#training-data-preparation), [HandsOn](benchmarks/handson/README.md#training-data-preparation). `univtac_phase2` expects each task as a LeRobot v2.1 directory (`<data_root>/univtac_<task>`) plus the UniVTAC Franka URDF; no conversion script from the UniVTAC demonstrations is included. `dexjoco_tactile_phase2` expects a DJ-TFA-2.0 tactile sidecar (`DEXJOCO_TACTILE_ROOT`), which is not distributed with this release.

Example fine-tuning launch, with the environment variables and `$CACHE` from the [text cache example](#offline-text-cache) above:

```bash
torchrun --nproc_per_node=8 scripts/train.py \
  --config-name experiment/posttrain_sim/dexjoco_phase2 \
  dataloader.text_cache_dir="$CACHE"
```

The same paths can be passed as overrides instead (`training.finetune_ckpt_path=...`, `dataloader.dataset_root=...`, `dataloader.stats_path=...`). `TOUCHWAM_TACTILE_ENCODER_ROOT` is optional: when unset, the `tactile_encoder/` bundled with the fine-tuning checkpoint is used.

- **Training-time Real-Time Chunking (RTC)**: Prefix-conditioned action-chunk training is off by default; enable it on post-training recipes with `training.rtc.enabled=true` (or `+training.rtc.enabled=true` on pretraining configs).

## Serving & Acceleration

Start the unified WebSocket policy server with `touchwam-serve` (or `python scripts/deploy.py`):

```bash
touchwam-serve \
  --ckpt-dir /path/to/checkpoint_dir \
  --profile bf16 \
  --host 0.0.0.0 --port 8848
```

`--ckpt-dir` can be a downloaded release (for example `./checkpoints/TouchWAM-DexJoCo-VA`) or a training run directory, and `--config` selects a deploy config (default [`configs/deploy.yaml`](configs/deploy.yaml); benchmark guides use their own). A minimal Python client is shown in [`benchmarks/README.md`](benchmarks/README.md#custom-websocket-client-integration).

Available serving runtime profiles (`touchwam/serving/runtime/`):
- `bf16`: Per-request `StepContext` cross-attention K/V reuse + load-time tactile cap folding + CUDA Graph capture (including Real-Time Chunking prefix inputs), bitwise-identical to eager BF16.
- `fp8_dynamic`: `bf16` + dynamic FP8 Wan FFN (`torch._scaled_mm` on SM89+ / SM120+ GPUs) with BF16 CPU offload.
- `fp8_static`: `bf16` + static-calibrated FP8 Wan FFN (`--calibration-requests 3`) with BF16 CPU offload.

Benchmark local inference latency and VRAM across profiles by passing a `module:function` factory returning a [`touchwam.serving.runtime.bench.Workload`](touchwam/serving/runtime/bench.py):

```bash
touchwam-bench my_module:make_workload --profiles bf16 fp8_dynamic
```

## Simulation Benchmarks

Closed-loop evaluation guides are standardized across all four suites (see [`benchmarks/README.md`](benchmarks/README.md) for the shared WebSocket client protocol):

| Benchmark | Simulator | Transport | Evaluation Guide |
|---|---|---|---|
| **[Bench2Dex](https://arxiv.org/abs/2609.15726)** | Isaac Sim | WebSocket (`scripts/deploy.py`) | [`benchmarks/bench2dex/README.md`](benchmarks/bench2dex/README.md) |
| **[DexJoCo](https://arxiv.org/abs/2605.16257)** | MuJoCo | WebSocket (`scripts/deploy.py`) | [`benchmarks/dexjoco/README.md`](benchmarks/dexjoco/README.md) |
| **[UniVTAC](https://arxiv.org/abs/2602.10093)** | Isaac Lab / TacEx | In-process | [`benchmarks/univtac/README.md`](benchmarks/univtac/README.md) |
| **[HandsOn](https://github.com/TsinghuaC3I/HandsOn)** | Isaac Sim / Isaac Lab | HTTP (`benchmarks/handson/serve.py`) | [`benchmarks/handson/README.md`](benchmarks/handson/README.md) |

## Testing

Run the CPU unit and regression test suite:

```bash
pytest -q -m "not gpu" tests
```

A few tests need external assets (Wan2.2 weights, Bench2Dex or DexJoCo data) and are skipped when they are absent; see [`tests/README.md`](tests/README.md) for the environment variables that enable them.

Run linting (`ruff`):

```bash
make lint
```

## License

Unless otherwise noted, the original TouchWAM code and documentation in this repository are licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE).

You may share and adapt this material for noncommercial purposes. When sharing it, credit the TouchWAM contributors, link to the [license](https://creativecommons.org/licenses/by-nc/4.0/), and indicate any changes. For commercial use, obtain separate permission from the relevant rights holders.

Third-party components retain their original licenses.

- `touchwam/third_party/wan/` is adapted from [Wan2.2](https://github.com/Wan-Video/Wan2.2) and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (Apache License 2.0; see [`LICENSE`](touchwam/third_party/wan/license/LICENSE) and [`NOTICE`](touchwam/third_party/wan/license/NOTICE)).
- `benchmarks/bench2dex/patches/` contains excerpts of [Bench2Dex](https://github.com/Bench2Dex/Bench2Dex) (MIT License; see [`LICENSE-Bench2Dex`](benchmarks/bench2dex/patches/LICENSE-Bench2Dex)).

External simulation suites (Bench2Dex, DexJoCo, UniVTAC, HandsOn) and external datasets are installed separately and remain governed by their respective upstream licenses.

Parts of the training, serving, and data infrastructure were informed by open-source community projects including [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), and [LeRobot](https://github.com/huggingface/lerobot); we thank their authors for making their work publicly available.

## Citation

If you find TouchWAM useful in your research, please cite:

```bibtex
@article{zhou2026touchwam,
  title   = {TouchWAM: Unification Unlocks Scale for
             Tactile Dexterous World Action Models},
  author  = {Jianyi Zhou and Yunhao Li and Jiangbo Pei and Feiyang Hong and
             Maosheng Sun and Kai Tang and Junyu Qu and Daoxuan Zhang and
             Yujie Wei and Yongjue Cen and Xushi Wang and Weisheng Dai and
             Ziteng Gao and Kaiyu Hu and Weili Guan and Shuo Yang},
  journal = {arXiv preprint arXiv:2612.09653},
  year    = {2026}
}
```

## Community

Join the **TouchWAM** WeChat community group to discuss research, datasets, training, and deployment:

<p align="center">
  <img src="assets/repo_images/wechat_group.jpg" alt="TouchWAM WeChat Community QR Code" width="260">
</p>
