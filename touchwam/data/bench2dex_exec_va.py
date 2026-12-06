"""TouchWAM view of the immutable Bench2Dex v2 publication, without tactile I/O.

Reuse TouchWAM's numerical transforms, RGB decoding, segment boundaries and
task sampler so the visual/action training examples remain exactly identical.
"""
from pathlib import Path

from touchwam.data.bench2dex_touchwam import (
    NativeTactileStore, Bench2DexTouchWAMDataset,
)
from touchwam.data.bench2dex_tactile import Bench2DexTactileMixture


class VideoActionStore(NativeTactileStore):
    def window(self, source, start, *, h5=None):
        episode = self.episodes[source]
        if type(start) is not int or not any(
            a <= start and start + 32 < b for a, b in episode["segments"]
        ):
            raise ValueError("Visual/action window crosses a valid segment boundary")
        path = self.source_path(source)
        if h5 is not None and Path(h5.filename).resolve() != path:
            raise ValueError("Wrong HDF5 episode supplied for visual/action window")
        return {"training_modality": "video_action"}


class Bench2DexExecVADataset(Bench2DexTouchWAMDataset):
    training_modality = "video_action"
    tactile_observation_shape = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.training_data_contract = {
            key: value for key, value in self.training_data_contract.items()
            if not key.startswith("tactile_")
        }
        self.training_data_contract["dataset_type"] = "bench2dex_exec_va"


class Bench2DexExecVAMixture(Bench2DexTactileMixture):
    training_modality = "video_action"
    tactile_observation_shape = None
    dataset_class = Bench2DexExecVADataset

    def encode_cache_prompts(self):
        return self.datasets[0].store.encode_cache_prompts()

    def encode_cache_text_signature(self):
        return self.datasets[0].store.encode_cache_text_signature()

    @classmethod
    def from_config(cls, config, split="train"):
        store = VideoActionStore(config["manifest_path"], source_root=config.get("source_root"))
        names = sorted({e["task_name"] for e in store.episodes.values()})
        if config.get("task_name") is not None:
            names = [config["task_name"]]
        datasets = [cls.dataset_class(
            store, split=split, task_name=name,
            height=config.get("height", 384), width=config.get("width", 320),
            normalize_mode=config.get("normalize_mode", "min-max"),
            text_cache_dir=config.get("text_cache_dir"),
        ) for name in names]
        result = cls(datasets, names, seed=config.get("seed", 42), split=split)
        result.training_data_contract = {
            "dataset_type": "bench2dex_exec_va", "split": split,
            "manifest_sha256": store.digest,
            "source_root": str(store.source_root),
            "task_contracts": [d.training_data_contract for d in datasets],
            "training_modality": "video_action",
            "sampling_algorithm": "equal_task_full_permutations_v1",
            "seed": config.get("seed", 42),
        }
        return result
