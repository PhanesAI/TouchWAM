# HandsOn Evaluation

This two-process closed-loop evaluation connects TouchWAM (`benchmarks/handson/serve.py` in the `touchwam` environment) to the official [HandsOn](https://github.com/TsinghuaC3I/HandsOn) simulator suite (Isaac Sim 5.1 / Isaac Lab 2.3.2) over local HTTP (`handson-eval-v1`).

## Prerequisites

- Two Python environments: `touchwam` (policy server) and `handson` (Isaac Sim 5.1 / Isaac Lab 2.3.2 with `HANDSON_REPO=/path/to/HandsOn`).
- A HandsOn fine-tuned checkpoint directory containing `model.safetensors` (or `checkpoint_step_*.safetensors`), `config.yaml`, `normalization_sources.json` + `normalization/<hash>/normalization_stats.json`, `tokenizer/`, and bundled `tactile_encoder/`. The released multi-task checkpoint [`PHANES-AI/TouchWAM-HandsOn`](https://huggingface.co/PHANES-AI/TouchWAM-HandsOn) can be used directly:

```bash
hf download PHANES-AI/TouchWAM-HandsOn --local-dir ./checkpoints/TouchWAM-HandsOn
```

## Training Data Preparation

`experiment/posttrain_sim/handson` reads the HandsOn LeRobot v2.1 publication (30 Hz; `meta/info.json`, `meta/splits.json`, `source_manifest.jsonl`, `norm_stats.json`) and a statistics file computed from its train split:

```bash
export HANDSON_DATA_ROOT=/path/to/handson_dataset
export HANDSON_ACTION_STATS=/path/to/handson_stats/phase2_normalization_stats.json  # must be outside HANDSON_DATA_ROOT
python scripts/data/handson/prepare_stats.py \
  --root "$HANDSON_DATA_ROOT" \
  --output "$HANDSON_ACTION_STATS"
```

The script writes the official 52-D statistics with train-split extrema; the reader converts them to TouchWAM's 58-D layout. Then build the [offline text cache](../../README.md#offline-text-cache) with `--config-name experiment/posttrain_sim/handson` and train with the same config and `dataloader.text_cache_dir=<cache>`.

## Run Evaluation

### 1. Start the Policy Server (`touchwam` env)

`$HANDSON_REPO/handson` is added to `PYTHONPATH` so the server can import the official `handson` package and validate observations and actions with its own checks (`handson.interfaces`, `handson.policies.common`). If that import fails, the server falls back to a minimal 52-D state check. Run the command from the TouchWAM repository root (`$PWD`).

```bash
export PYTHONPATH="$PWD:$HANDSON_REPO/handson"
python -m benchmarks.handson.serve \
  --ckpt-dir /path/to/handson_checkpoint_dir \
  --port 8000
```

Useful options:
- `--ckpt-name <file.safetensors>`: load a specific weight file inside `--ckpt-dir`.
- `--metadata <policy-metadata.json>`: verify normalization digest and serve evaluator metadata on `GET /`.
- `--denoise-steps 10 --action-horizon 16 --seed 42`: override inference settings.

### 2. Run the Official Evaluation Suite (`handson` env)

```bash
cd "$HANDSON_REPO"
python -m handson.evaluation.suite run \
  --track multi_task \
  --output ./outputs/handson_eval \
  --gpus 0 --per-gpu 1 \
  -- --policy-url http://127.0.0.1:8000 \
  --action-horizon 16 --render-stride 16 --history-frames 1 --history-stride 16
```

## Protocol & Outputs

- **Inputs**: three letterboxed RGB camera views (`front`, `wrist_left`, `wrist_right`), 52-D bimanual EEF + Wuji-20 state, and task prompt.
- **Control**: 10 denoising steps, 32-step chunk-relative `eef_base_delta` + absolute Wuji-20 finger predictions composed into absolute EEF52 commands (`touchwam/serving/handson_phase2.py`), executing 16 steps per replan.
- **Outputs**: official suite logs, per-task success rates, and rollouts written under `--output`.
