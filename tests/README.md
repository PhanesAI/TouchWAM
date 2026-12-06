# Tests

```bash
pytest -q -m "not gpu" tests   # CPU suite
pytest -q -m gpu tests         # GPU kernels and Wan2.2 backbone checks
```

Most tests run on synthetic inputs. The tests below need external assets and are **skipped** when
the corresponding environment variable is unset or points to a missing path.

| Variable | Expected contents | Tests | How to obtain |
|---|---|---|---|
| `TOUCHWAM_WAN22_TI2V_5B` | A `Wan2.2-TI2V-5B` checkpoint directory (default: `assets/video_backbone_ckpt/Wan2.2-TI2V-5B`) | `test_video_backbone_consistency.py`, `test_video_backbone_from_scratch.py` (GPU) | Download `Wan-AI/Wan2.2-TI2V-5B` from Hugging Face |
| `BENCH2DEX_ROOT` | A Bench2Dex source checkout | `test_bench2dex_videos.py` (reads `utils/inference_recorder.py`) | Clone Bench2Dex as described in [`benchmarks/bench2dex/README.md`](../benchmarks/bench2dex/README.md) |
| `BENCH2DEX_ASSETS` | A directory holding the Bench2Dex robot `robot.urdf` and `active_dof_maps.yml` | `test_bench2dex_policy.py`, `test_bench2dex_phase2.py`, `test_bench2dex_embodiment.py` | Any Bench2Dex evaluation export or prepared Bench2Dex data directory |
| `DEXJOCO_DATA_ROOT` | See the layout below | `test_dexjoco_phase2.py` (real-data cases) | DexJoCo LeRobot datasets + statistics computed locally |

`DEXJOCO_DATA_ROOT` layout:

```text
$DEXJOCO_DATA_ROOT/
├── DexJoCo-Datasets-LeRobot/
│   ├── dexjoco_lerobot_datasets/              # rand_obj variant
│   └── dexjoco_lerobot_datasets_rand_full/    # rand_full variant
├── dexjoco_phase2_stats/
│   ├── dexjoco_rand_obj_relative_stats_v1.npy
│   └── dexjoco_rand_full_relative_stats_v1.npy
└── DexJoCo-Tactile-DJTFA2/                    # optional, visuotactile cases only (not distributed)
```

The two statistics files are produced by the phase-2 DexJoCo reader, one per dataset variant:

```bash
python -m touchwam.data.dexjoco_phase2 stats \
  --dataset-root "$DEXJOCO_DATA_ROOT/DexJoCo-Datasets-LeRobot/dexjoco_lerobot_datasets" \
  --action-space relative \
  --out "$DEXJOCO_DATA_ROOT/dexjoco_phase2_stats/dexjoco_rand_obj_relative_stats_v1.npy"
```

(and the same with `dexjoco_lerobot_datasets_rand_full` → `dexjoco_rand_full_relative_stats_v1.npy`).
The DJ-TFA-2.0 tactile sidecar is not part of this release, so the DexJoCo visuotactile cases stay
skipped without it.

The FP8 serving tests skip unless a GPU with compute capability 8.9 or newer is available.
