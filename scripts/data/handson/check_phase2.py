"""Read-only checkpoint contract and real HandsOn sample smoke check."""
import argparse
import hashlib
import json
import os
import struct
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import numpy as np
from touchwam.data.registry import build_dataset
from touchwam.training.utils.checkpointing import find_latest_weights

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--ckpt-dir", type=Path, default=Path(os.environ.get("TOUCHWAM_PRETRAIN_DIR", "./checkpoints/pretrain")))
args = parser.parse_args()

root = Path(__file__).resolve().parents[3]
ckpt = args.ckpt_dir
with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
    cfg = compose(config_name="experiment/posttrain_sim/handson",
                  overrides=["dataloader.text_cache_dir=null", "training.dataset_num_workers=0"])
source = OmegaConf.load(ckpt / "config.yaml")
actual = OmegaConf.to_container(cfg.model.architecture, resolve=True)
expected = OmegaConf.to_container(source.model.architecture, resolve=True)
actual["tactile"]["observation_encoder"].pop("root")
expected["tactile"]["observation_encoder"].pop("root")
assert actual == expected, "Live model architecture differs from checkpoint"
enc = ckpt / "tactile_encoder"
for key in ("weights", "statistics"):
    spec = cfg.model.architecture.tactile.observation_encoder[key]
    assert hashlib.sha256((enc / spec.file).read_bytes()).hexdigest() == spec.sha256
weights_path = Path(find_latest_weights(str(ckpt)))
with weights_path.open("rb") as f:
    header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
metadata = header.get("__metadata__", {})
print("checkpoint metadata keys:", sorted(metadata), flush=True)
ds = build_dataset(cfg.dataloader)
inner = ds.datasets[0]
for index in (0, len(inner)//2, len(inner)-1):
    sample = inner[index]
    assert sample["action"].shape == (32, 80)
    assert sample["proprio"].shape == (1, 80)
    assert sample["action_mask"].sum().item() == 32 * 58
    assert np.isfinite(sample["action"].numpy()).all()
    assert len(sample["video"]) == 9
    assert "tactile_maps" not in sample
print(json.dumps({"architecture_matches_checkpoint": True, "encoder_files_sha256_verified": True,
                  "checkpoint_model_version": metadata.get("model_version"),
                  "windows": len(inner), "real_rgb_samples_checked": 3,
                  "contract": inner.training_data_contract}, indent=2), flush=True)

