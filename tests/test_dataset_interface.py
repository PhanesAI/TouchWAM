"""Tests for dataset interface consistency across TouchWAM dataset adapters."""

import torch


def test_dataset_base_class_interface():
    """Verify BaseDataset's minimal abstract contract."""
    import inspect

    from touchwam.data.bases import BaseDataset

    abstracts = {
        name for name, method in inspect.getmembers(BaseDataset) if getattr(method, "__isabstractmethod__", False)
    }
    assert abstracts == {"__getitem__", "__len__"}


def test_active_datasets_inherit_base():
    """Active concrete datasets must inherit from BaseDataset and torch.utils.data.Dataset."""
    from touchwam.data.bases import BaseDataset
    from touchwam.data.bench2dex_phase2 import Bench2DexPhase2Dataset
    from touchwam.data.mixture import MixtureDataset
    from touchwam.data.touchwam_pretrain import LeRobotVideoIntensityDataset

    for cls in (Bench2DexPhase2Dataset, LeRobotVideoIntensityDataset, MixtureDataset):
        assert issubclass(cls, torch.utils.data.Dataset)
        assert issubclass(cls, BaseDataset), f"{cls.__name__} missing BaseDataset"
