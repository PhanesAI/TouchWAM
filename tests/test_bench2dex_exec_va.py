"""The TouchWAM video+action view of Bench2Dex honours the per-task and data-copy options."""
from pathlib import Path


def test_mixture_reads_one_task_from_the_configured_source_copy(monkeypatch, tmp_path):
    from touchwam.data import bench2dex_exec_va as va

    seen = {}

    class Store:
        digest = "digest"
        episodes = {"a": {"task_name": "task_a"}, "b": {"task_name": "task_b"}}

        def __init__(self, manifest_path, *, source_root=None):
            seen.update(manifest_path=manifest_path, source_root=source_root)
            self.source_root = Path(source_root)

    class Dataset:
        def __init__(self, store, *, split, task_name, **kwargs):
            self.training_data_contract = {"task_name": task_name}

    monkeypatch.setattr(va, "VideoActionStore", Store)
    monkeypatch.setattr(va.Bench2DexExecVAMixture, "dataset_class", Dataset)
    monkeypatch.setattr(va.Bench2DexExecVAMixture, "__init__",
                        lambda self, datasets, names, **kwargs: setattr(self, "names", names))
    mixture = va.Bench2DexExecVAMixture.from_config(
        {"manifest_path": "manifest.json", "task_name": "task_b", "source_root": str(tmp_path)})
    assert seen == {"manifest_path": "manifest.json", "source_root": str(tmp_path)}
    assert mixture.names == ["task_b"]
    assert mixture.training_data_contract["source_root"] == str(tmp_path)
    assert [c["task_name"] for c in mixture.training_data_contract["task_contracts"]] == ["task_b"]
