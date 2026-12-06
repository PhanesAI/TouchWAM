"""Dataset registry for config-driven dataset construction.

Replaces the if-else dispatch chains in ``training/runtime.py`` with a
decorator-based registry pattern (consistent with the architecture registry).

Usage:
    # Register a dataset class
    @register_dataset("droid")
    class DROIDDataset(LeRobotBaseDataset):
        ...

    # Build from config
    dataset = build_dataset(config, split="train")
"""

from typing import Dict, Type

from touchwam.data.bases import BaseDataset
from touchwam.data.utils import get_cfg

DATASET_REGISTRY: Dict[str, Type[BaseDataset]] = {}


def register_dataset(name: str):
    """Decorator to register a dataset class by name.

    Args:
        name: Config-level type name (e.g., "droid", "bridge_v2", "oxe").
    """

    def wrapper(cls):
        DATASET_REGISTRY[name] = cls
        return cls

    return wrapper


def build_dataset(config, split: str = "train") -> BaseDataset:
    """Build a dataset from a config dict or DictConfig.

    Looks up the dataset class from ``DATASET_REGISTRY`` using ``config.type``
    and dispatches to ``cls.from_config(config, split)``. Every registered
    class is required to implement ``from_config`` — there is no fallback
    generic-kwargs path.

    Args:
        config: Dict-like config with at least a ``type`` field.
        split: "train" or "val".

    Returns:
        Instantiated dataset.
    """
    dtype = get_cfg(config, "type")
    if dtype not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset type '{dtype}'. Available: {list(DATASET_REGISTRY.keys())}")

    cls = DATASET_REGISTRY[dtype]
    if not hasattr(cls, "from_config"):
        raise TypeError(
            f"Registered dataset class {cls.__name__} (type={dtype!r}) lacks a "
            f"from_config classmethod. All registered datasets must implement it."
        )
    publication = None
    if get_cfg(config, "require_publication", False):
        from touchwam.data.publication import source_publication_contract
        publication = source_publication_contract(config)
    dataset = cls.from_config(config, split=split)
    source_kind = get_cfg(config, "source_kind")
    allowed = {"ego": {"video_only", "video_tactile"},
               "robot": {"video_action", "video_action_tactile"}}
    if source_kind is not None:
        if source_kind not in allowed:
            raise ValueError(f"Unknown source_kind {source_kind!r}")
        groups = getattr(dataset, "modality_groups", None)
        modes = set(groups) if groups else {getattr(dataset, "training_modality", "video_action")}
        expected = set(get_cfg(config, "expected_modalities", list(allowed[source_kind])))
        if not expected or not expected <= allowed[source_kind] or not modes <= expected:
            raise ValueError(f"{source_kind} source declares {expected} but emits {modes}; modality fallback is forbidden")
    if publication is not None:
        dataset.publication_contract = publication
    return dataset


def list_registered_datasets():
    """Return list of registered dataset type names."""
    return sorted(DATASET_REGISTRY.keys())


# ---- Auto-registration of built-in datasets ----
# This runs when the module is first imported.


def _register_builtins():
    """Register all built-in dataset classes."""
    from touchwam.data.agibotworld import MultiAgiBotWorldDataset
    from touchwam.data.mixture import MixtureDataset
    from touchwam.data.robocoin import MultiRobotCOINDataset
    from touchwam.data.touchwam_pretrain import LeRobotVideoIntensityDataset
    register_dataset("lerobot_video_intensity")(LeRobotVideoIntensityDataset)
    from touchwam.data.robot_intensity import LeRobotRobotIntensityDataset
    register_dataset("lerobot_robot_intensity")(LeRobotRobotIntensityDataset)

    from touchwam.data.rwrl_eef import MultiRWRLEefDataset
    register_dataset("rwrl_eef")(MultiRWRLEefDataset)
    from touchwam.data.snapshot_readers import (
        SnapshotMultiAgiBotWorldDataset, SnapshotMultiDroidDataset, SnapshotMultiInternDataA1Dataset,
        SnapshotMultiRoboCOINDataset)
    register_dataset("snapshot_agibotworld")(SnapshotMultiAgiBotWorldDataset)
    register_dataset("snapshot_robocoin")(SnapshotMultiRoboCOINDataset)
    register_dataset("snapshot_interndata_a1")(SnapshotMultiInternDataA1Dataset)
    register_dataset("snapshot_droid")(SnapshotMultiDroidDataset)
    from touchwam.data.phase2_eef import MultiPhase2EefDataset
    register_dataset("snapshot_phase2")(MultiPhase2EefDataset)
    from touchwam.data.eef_base_delta import MultiEefBaseDeltaDataset
    register_dataset("snapshot_eef_base_delta")(MultiEefBaseDeltaDataset)
    from touchwam.data.snapshot.published import PublishedSnapshotDataset
    register_dataset("published_snapshot")(PublishedSnapshotDataset)

    from touchwam.data.handson import HandsOnMixture
    register_dataset("handson")(HandsOnMixture)
    from touchwam.data.handson_phase2 import HandsOnPhase2Mixture
    register_dataset("handson_phase2")(HandsOnPhase2Mixture)

    from touchwam.data.bench2dex_tactile import Bench2DexTactileMixture

    register_dataset("bench2dex_tactile")(Bench2DexTactileMixture)
    from touchwam.data.bench2dex_touchwam import Bench2DexTouchWAMMixture
    register_dataset("bench2dex_touchwam_native")(Bench2DexTouchWAMMixture)
    from touchwam.data.bench2dex_phase2 import Bench2DexPhase2Mixture
    register_dataset("bench2dex_touchwam_phase2")(Bench2DexPhase2Mixture)
    from touchwam.data.dexjoco_phase2 import DexJoCoPhase2Mixture
    register_dataset("dexjoco_phase2")(DexJoCoPhase2Mixture)
    from touchwam.data.bench2dex_exec_va import Bench2DexExecVAMixture
    register_dataset("bench2dex_exec_va")(Bench2DexExecVAMixture)
    from touchwam.data.bench2dex_deform import Bench2DexDeformMixture

    register_dataset("bench2dex_deform")(Bench2DexDeformMixture)
    from touchwam.data.univtac import UniVTACDataset
    register_dataset("univtac")(UniVTACDataset)
    register_dataset("agibotworld")(MultiAgiBotWorldDataset)
    register_dataset("mixture")(MixtureDataset)
    register_dataset("robocoin")(MultiRobotCOINDataset)


_register_builtins()
