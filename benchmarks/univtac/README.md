# UniVTAC Evaluation

In-process closed-loop evaluation loading a `univtac_phase2` TouchWAM checkpoint directly inside the [UniVTAC](https://arxiv.org/abs/2602.10093) Isaac Lab / TacEx simulator environment, taking top-view RGB, wrist RGB, and dual-jaw `rgb_marker` tactile observations and executing IK-converted joint targets.

## Prerequisites

- An existing UniVTAC simulator checkout (`SIM=/path/to/UniVTAC`) and a Python environment with both Isaac Lab / TacEx and TouchWAM inference dependencies (`pyarrow`, `pandas`, `ftfy`, `modelscope`). Set `PYTHON_BIN` if not using the active Conda environment.
- A UniVTAC fine-tuned checkpoint directory containing `model.safetensors` (or `checkpoint_step_*.safetensors`), `config.yaml`, `normalization_stats.json`, `tokenizer/`, and bundled `tactile_encoder/`.

## Checkpoints

[`PHANES-AI/TouchWAM-UniVTAC`](https://huggingface.co/PHANES-AI/TouchWAM-UniVTAC) holds one checkpoint per task, each in its own subdirectory: `grasp_classify`, `insert_HDMI`, `insert_hole`, `insert_tube`, `lift_bottle`, `lift_can`, `pull_out_key_clean`, `put_bottle_in_shelf`. `--checkpoint` must point to a task subdirectory (`TouchWAM-UniVTAC/<task>`), not to the repository root. Pass the UniVTAC task that checkpoint was trained on as `--task`:

```bash
hf download PHANES-AI/TouchWAM-UniVTAC --include "insert_HDMI/*" --local-dir ./checkpoints/TouchWAM-UniVTAC
RUN=./checkpoints/TouchWAM-UniVTAC/insert_HDMI
```

## Training Data Preparation

`experiment/posttrain_sim/univtac_phase2` trains one task at a time from `$UNIVTAC_DATA_ROOT/univtac_<task>/`, a LeRobot v2.1 directory that you convert from the UniVTAC demonstrations yourself (no converter is included), plus the UniVTAC Franka URDF (`UNIVTAC_URDF`, default `$UNIVTAC_DATA_ROOT/panda.urdf`).

```bash
export UNIVTAC_DATA_ROOT=/path/to/univtac_data
export UNIVTAC_URDF=/path/to/UniVTAC/assets/embodiments/franka/panda.urdf
export TOUCHWAM_TACTILE_ENCODER_ROOT=/path/to/TouchWAM-Pretrain/tactile_encoder  # required by latent_statistics.py
TASK=insert_HDMI

# 1. Action statistics
python scripts/data/prepare_univtac.py \
  --data-dir "$UNIVTAC_DATA_ROOT/univtac_$TASK" \
  --action-mode eef_base_delta \
  --stats-path "$UNIVTAC_DATA_ROOT/stats_phase2/$TASK/normalization_stats.json" \
  --urdf-path "$UNIVTAC_URDF"

# 2. Tactile latent statistics (read by training.touch_sensor_statistics)
python scripts/tactile_encoder/latent_statistics.py \
  --output "$UNIVTAC_DATA_ROOT/stats_phase2/$TASK/univtac_latent.safetensors" \
  -- --config-name experiment/posttrain_sim/univtac_phase2 \
  dataloader.task=$TASK dataloader.text_cache_dir=null
```

Then build the [offline text cache](../../README.md#offline-text-cache) and train with `--config-name experiment/posttrain_sim/univtac_phase2 dataloader.task=$TASK dataloader.text_cache_dir=<cache>`. Rerun both statistics steps when the data, URDF, seed or split change.

## Setup

Precompute task prompt embeddings so the text encoder does not occupy GPU memory during simulation:

```bash
RUN=/path/to/finetuned_run   # or a downloaded TouchWAM-UniVTAC/<task> directory
SIM=/path/to/UniVTAC

sh benchmarks/univtac/eval.sh \
  --checkpoint "$RUN" \
  --univtac-root "$SIM" \
  --task insert_HDMI \
  --write-prompts prompts.txt

python scripts/precompute/build_prompt_embeds.py \
  --ckpt-dir "$RUN" \
  --prompts-file prompts.txt
```

(Fallback without precomputation: pass `--text-encoder-device cpu` at evaluation time.)

## Run Evaluation

1. CPU-only contract check (no model weights or simulator launched):

```bash
sh benchmarks/univtac/eval.sh \
  --checkpoint "$RUN" \
  --univtac-root "$SIM" \
  --task insert_HDMI \
  --urdf "$SIM/assets/embodiments/franka/panda.urdf" \
  --check
```

2. Full evaluation (100 episodes by default):

```bash
sh benchmarks/univtac/eval.sh \
  --checkpoint "$RUN" \
  --univtac-root "$SIM" \
  --task insert_HDMI \
  --urdf "$SIM/assets/embodiments/franka/panda.urdf" \
  --max-actions 600 \
  --output-dir ./outputs/univtac_eval/insert_HDMI
```

3. Batched evaluation (spawns a fresh simulator process every 10 episodes to cap VRAM growth):

```bash
python3 benchmarks/univtac/run_batches.py \
  --output-dir ./outputs/univtac_eval/insert_HDMI \
  --batch-size 10 \
  --checkpoint "$RUN" \
  --univtac-root "$SIM" \
  --task insert_HDMI \
  --urdf "$SIM/assets/embodiments/franka/panda.urdf" \
  --max-actions 600
```

Pass `--headless --livestream 0` for headless rendering, and `--resume-results <prev_results.json>` with a new `--output-dir` to retry errored/unfinished seeds.

## Protocol & Outputs

- **Default task budgets**: `insert_hole` (`--max-actions 300`), `insert_HDMI` (`--max-actions 600`), 100 episodes starting at seed `1000000`, `clean` / `seen` split.
- **Control & IK**: 10 denoising steps, 16-step execution horizon; chunk-relative `eef_base_delta` actions (slots `0–9`) composed against measured EEF and solved via bounded float64 IK (`dt=1/120 s`, max joint step `0.35 rad`, tolerance `2 mm / 0.02 rad`).
- **Outputs**: `<output-dir>/results.json` (`evaluation_protocol=touchwam_univtac_aligned_v1`, per-seed outcomes, `summary.success_rate`, and `completed_success_rate`).
