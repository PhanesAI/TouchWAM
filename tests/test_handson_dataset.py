import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from touchwam.data import handson


def _stats(path, dim=58):
    values = {"mean": [0.0] * dim, "std": [1.0] * dim, "min": [-1.0] * dim,
              "max": [1.0] * dim, "q01": [-1.0] * dim, "q99": [1.0] * dim}
    path.write_text(json.dumps(values))


def _fixture(tmp_path):
    root = tmp_path / "handson"
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "videos").mkdir()
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 30}))
    rows = []
    for index, split in ((0, "train"), (1, "validation")):
        n = 40
        action = np.zeros((n, 52), np.float32)
        state = np.zeros_like(action)
        action[:, :3] = (1, 2, 3)
        action[:, 26:29] = (101, 102, 103)
        action[:, 3:6] = (0, 0, np.pi / 2)
        action[:, 6:26] = np.arange(20)
        action[:, 32:52] = np.arange(20) + 100
        state[:] = action
        data_rel = f"data/episode_{index:06d}.parquet"
        pq.write_table(pa.table({
            "observation.state": state.tolist(), "action": action.tolist(),
            "timestamp": np.arange(n, dtype=np.float32) / 30, "frame_index": np.arange(n),
        }), root / data_rel)
        videos = {}
        for camera in handson.CAMERAS:
            rel = f"videos/episode_{index:06d}_{camera}.mp4"
            (root / rel).write_bytes(b"fixture")
            videos[camera] = rel
        rows.append({"representation": "world_palm_command_eef52_v1", "fps": 30, "frames": n,
                     "episode_index": index, "split": split, "prompt": "do thing",
                     "episode_uid": f"ep-{index}", "data_path": data_rel, "video_paths": videos,
                     "active_sides": ["right", "left"]})
    (root / "source_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    stats = tmp_path / "stats.json"
    _stats(stats)
    return root, stats


def test_eef52_side_reorder_and_rot6d():
    x = np.zeros((1, 52), np.float32)
    x[0, 0:3] = [1, 2, 3]
    x[0, 26:29] = [101, 102, 103]
    x[0, 3:6] = [0, 0, np.pi / 2]
    y = handson.eef52_to_unified58(x)
    assert np.allclose(y[0, :3], [101, 102, 103])
    assert np.allclose(y[0, 29:32], [1, 2, 3])
    assert np.allclose(y[0, 3:9], [1, 0, 0, 0, 1, 0], atol=1e-6)
    assert np.allclose(y[0, 32:38], [0, 1, 0, -1, 0, 0], atol=1e-6)


def test_handson_window_split_mapping_and_video(monkeypatch, tmp_path):
    root, stats = _fixture(tmp_path)
    monkeypatch.setattr(handson, "decode_video_frames",
                        lambda path, indices, height, width: [Image.new("RGB", (8, 8), (i, 0, 0)) for i in indices])
    store = handson.HandsOnStore(root)
    train = handson.HandsOnDataset(store, split="train", action_stats_path=stats, normalize_mode=None)
    val = handson.HandsOnDataset(store, split="validation", action_stats_path=stats, normalize_mode=None)
    assert len(train) == 8 and len(val) == 8
    sample = train[7]
    assert sample["action"].shape == (32, 80)
    assert sample["proprio"].shape == (1, 80)
    assert len(sample["video"]) == 9 and sample["video_mask"].all()
    # Unified destination slots preserve left then right EEF positions.
    assert np.allclose(sample["action"][0, :3].numpy(), [101, 102, 103])
    assert np.allclose(sample["action"][0, handson.DST[29:32]].numpy(), [1, 2, 3])
    assert "tactile_maps" not in sample


def test_frame_cache_preserves_window_and_resume_contract(monkeypatch, tmp_path):
    from touchwam.data.utils.handson_frame_cache import episode_shard, frame_cache_identity

    root, stats = _fixture(tmp_path)
    store = handson.HandsOnStore(root)
    monkeypatch.setattr(handson, "decode_video_frames",
                        lambda path, indices, height, width: [Image.new("RGB", (8, 8), (i, 0, 0)) for i in indices])
    options = dict(height=12, width=12, action_stats_path=stats)
    original = handson.HandsOnDataset(store, **options)
    expected = original[7]
    cache = tmp_path / "cache"
    cache.mkdir()
    identity = frame_cache_identity(store.manifest_sha256, "train", 12, 12, handson.CAMERAS, 1)
    (cache / "CACHE_COMPLETE.json").write_text(json.dumps({"identity": identity}))
    with ZipFile(episode_shard(cache, 0), "w") as shard:
        for index, image in zip(range(7, 40, 4), expected["video"]):
            shard.writestr(str(index), image.tobytes())
    monkeypatch.delattr(handson, "decode_video_frames")

    cached = handson.HandsOnDataset(store, frame_cache_dir=cache, **options)
    actual = cached[7]
    assert len(cached) == len(original)
    assert cached.training_data_contract == original.training_data_contract
    assert [f.tobytes() for f in actual["video"]] == [f.tobytes() for f in expected["video"]]
    assert actual["first_frame_image"][0] is actual["video"][0]
    assert actual["action"].equal(expected["action"])
    assert actual["proprio"].equal(expected["proprio"])


def test_latent_cache_preserves_window_and_ti2v_conditioning(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch

    from touchwam.data.utils import encode_cache
    from touchwam.third_party.wan import encode
    from touchwam.third_party.wan.variants.ti2v import TI2VVariant
    from touchwam.models.video_backbone.wan_backbone import WanBase

    root, stats = _fixture(tmp_path)
    store = handson.HandsOnStore(root)
    reader = handson.HandsOnDataset(store, action_stats_path=stats)
    signature = reader.encode_cache_latent_signature()
    cache = tmp_path / "latent"
    cache.mkdir()
    np.save(cache / "windows.npy", reader.encode_cache_window_table(), allow_pickle=False)
    shape = (48, 3, 24, 20)
    rows = torch.zeros((len(reader), *shape), dtype=torch.bfloat16)
    rows[7, :, 0] = 1
    path = cache / encode_cache.shard_name(0, 1)
    rows.view(torch.int16).numpy().tofile(path)
    encode_cache.write_shard_record(cache, 0, 1, 0, len(reader), path, extra={
        "signature_sha256": encode_cache.digest(signature), "encoder_fingerprint": "fixture",
    })
    encode_cache.finalize_meta(cache, kind="latent", signature=signature, num_rows=len(reader),
                               row_shape=shape, count=1, side_files={})
    encode_cache.verify_cache(cache, workers=1)
    monkeypatch.delattr(handson, "decode_video_frames")
    sample = handson.HandsOnDataset(store, action_stats_path=stats, latent_cache_dir=cache)[7]
    assert sample["video"] is None
    assert sample["video_latents"].equal(rows[7])
    assert sample["frame_index"] == 7

    backbone = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.bfloat16, _variant=TI2VVariant(), video_encoder=None,
        _timed=lambda _: nullcontext(), _tokenizer=None, text_encoder=None,
    )
    monkeypatch.setattr(encode, "encode_text", lambda *a, **k: (None, None))
    inputs = WanBase.preprocess_input_for_train(
        backbone, text=[sample["prompt"]], cached_video=([sample["video_latents"]], sample["video_shape"]),
    )
    assert inputs["input_latents"][0].equal(rows[7])
    assert inputs["first_frame_latents"].equal(rows[7:8, :, :1])
    assert inputs["fuse_vae_embedding_in_latents"]


def test_official_52d_stats_are_lifted(tmp_path):
    raw = {k: ([float(i) for i in range(52)] if k != "std" else [1.0] * 52)
           for k in ("mean", "std", "min", "max", "q01", "q99")}
    raw["min"] = [-2.0] * 52
    raw["max"] = [2.0] * 52
    raw["q01"] = [-1.0] * 52
    raw["q99"] = [1.0] * 52
    path = tmp_path / "official.json"
    path.write_text(json.dumps({"norm_stats": {"actions": raw, "state": raw}}))
    action, state = handson._load_stat_pair(path)
    assert action["mean"].shape == (58,)
    assert np.allclose(action["mean"][0:3], [26, 27, 28])
    assert np.allclose(action["mean"][29:32], [0, 1, 2])
    assert np.all(action["mean"][3:9] == 0) and np.all(action["std"][3:9] == 1)


def test_normalization_export_contains_converted_arrays(tmp_path):
    from touchwam.data.utils.normalization_package import save_normalization_package, read_normalization_package
    root, stats = _fixture(tmp_path)
    dataset = handson.HandsOnDataset(handson.HandsOnStore(root), split="train", action_stats_path=stats)
    output=tmp_path/'checkpoint'
    save_normalization_package(output,dataset.normalization_sources)
    package=read_normalization_package(output)
    path=output/package['sources']['handson']['stats_file']
    from touchwam.data.utils.stats_io import load_stats_dict

    payload = load_stats_dict(path)
    assert payload['eef']['mean'].shape==(58,)
    assert payload['eef_state']['mean'].shape==(58,)


def test_training_extrema_are_preserved():
    stats={"mean":[0.0]*58,"std":[1.0]*58,"min":[-1.0]*58,"max":[1.0]*58,"q01":[-1.0]*58,"q99":[1.0]*58}
    stats['min'][0]=-10.0;stats['max'][0]=20.0
    out=handson._validate_stats(stats)
    assert out['min'][0]==-10.0 and out['max'][0]==20.0
    value=handson.apply_normalization(np.zeros((1,58),np.float32),out,'min-max')
    assert np.isclose(value[0,0],-1/3)


def test_store_implements_text_cache_protocol(tmp_path):
    from touchwam.data.utils.encode_cache import candidate_prompt_list
    root,stats=_fixture(tmp_path)
    store=handson.HandsOnStore(root)
    assert candidate_prompt_list(store)==['do thing']

def test_actions_remain_absolute_and_finger_slots_stay_masked(monkeypatch, tmp_path):
    root, stats = _fixture(tmp_path)
    path = root / "data/episode_000000.parquet"
    table = pq.read_table(path)
    measured = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    measured[:, :3] = [11, 12, 13]
    measured[:, 26:29] = [21, 22, 23]
    table = table.set_column(table.schema.get_field_index("observation.state"),
                             "observation.state", pa.array(measured.tolist()))
    pq.write_table(table, path)
    monkeypatch.setattr(handson, "decode_video_frames",
                        lambda path, indices, height, width: [Image.new("RGB", (8, 8)) for _ in indices])
    ds = handson.HandsOnDataset(handson.HandsOnStore(root), action_stats_path=stats, normalize_mode=None)
    sample = ds[0]
    assert np.allclose(sample["action"][0, :3], [101, 102, 103])
    assert np.allclose(sample["proprio"][0, :3], [21, 22, 23])
    assert sample["action"][0, 10] == 100 and sample["action"][0, 14] == 103
    assert sample["action"][0, 28] == 116 and sample["action"][0, 31] == 119
    gaps = [9, 13, 27, 32, 33, 43, 47, 61, 66, 67]
    assert not sample["action_mask"][:, gaps].any()
    assert sample["action_mask"][0].sum() == 58
    assert sample["training_modality"] == "video_action"
    assert ds.tactile_observation_shape is None


def test_handson_rejects_wrong_action_contract(tmp_path):
    import pytest
    root, stats = _fixture(tmp_path)
    cfg = {"data_root": str(root), "action_stats_path": str(stats), "action_mode": "delta"}
    with pytest.raises(ValueError, match="absolute EEF"):
        handson.HandsOnDataset.from_config(cfg)
    cfg["action_mode"] = "eef"
    cfg["unify_action_map"] = list(range(58))
    with pytest.raises(ValueError, match="hand-slot contract"):
        handson.HandsOnDataset.from_config(cfg)
    (root / "meta/handson_policy_schema.json").write_text(json.dumps({"action_semantics": "delta"}))
    with pytest.raises(ValueError, match="policy schema"):
        handson.HandsOnStore(root)

def test_handson_entry_keeps_current_model_and_supports_batch_recompute_overrides():
    from hydra import compose, initialize_config_dir

    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        cfg = compose(config_name="experiment/posttrain_sim/handson", overrides=[
            "training.batch_size=32",
            "training.gradient_checkpointing_layers=[0,1,2,3,4,5,6,7,8,9]",
        ])
    assert cfg.dataloader.type == "handson_phase2"
    assert list(cfg.dataloader.expected_modalities) == ["video_action"]
    assert cfg.dataloader.action_mode == "eef_base_delta" and cfg.dataloader.image_resize_mode == "letterbox"
    assert cfg.dataloader.horizon == 32 and cfg.dataloader.video_stride == 4
    assert cfg.model.architecture.tactile.observation_encoder.kind == "unified_tactile_v1"
    assert cfg.training.batch_size == 32 and len(cfg.training.gradient_checkpointing_layers) == 10

def test_handson_registry_builds_va_mixture(monkeypatch, tmp_path):
    from touchwam.data.registry import build_dataset

    root, stats = _fixture(tmp_path)
    monkeypatch.setattr(handson, "decode_video_frames",
                        lambda path, indices, height, width: [Image.new("RGB", (8, 8)) for _ in indices])
    dataset = build_dataset({
        "type": "handson", "data_root": str(root), "action_stats_path": str(stats),
        "source_kind": "robot", "expected_modalities": ["video_action"],
    })
    assert len(dataset) == 8
    assert dataset[0]["training_modality"] == "video_action"
    assert dataset[0]["action"].shape == (32, 80)
    assert dataset.training_data_contract["action_semantics"] == "absolute_controller_command"
    dataset.set_epoch(1)
    assert len(dataset) == 8


def test_cached_latents_reach_training_preprocess_and_reject_mixed_batches():
    import pytest
    from touchwam.models.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
    from touchwam.training.utils.training_utils import collate_samples_with_video_uint8

    class Stub(DualSystemSelfAttnArchitecture):
        def __init__(self):
            super().__init__(None)
            self._device, self._dtype = torch.device("cpu"), torch.float32
            self._init_proprio_context({"use_proprioception": True, "state_dim": 80, "text_dim": 16}, text_dim=16)
            self._use_gradient_checkpointing = self._use_gradient_checkpointing_offload = False
            self._max_timestep_boundary, self._min_timestep_boundary = 1.0, 0.0

        def preprocess(self, **kw):
            self.seen = kw
            return {}

    cached = {
        "video": None, "video_latents": torch.zeros(48, 3, 24, 20, dtype=torch.bfloat16),
        "video_shape": (9, 384, 320), "prompt": "task",
        "action": torch.zeros(32, 80), "proprio": torch.zeros(1, 80),
    }
    model = Stub()
    model.prepare_inputs(collate_samples_with_video_uint8([dict(cached)]))
    rows, shape = model.seen["cached_video"]
    assert rows[0] is cached["video_latents"] and shape == (9, 384, 320)
    online = {k: v for k, v in cached.items() if k not in ("video_latents", "video_shape")}
    with pytest.raises(ValueError, match="homogeneous"):
        model.prepare_inputs([dict(cached), online])


def test_native_latent_preprocess_checks_geometry_dtype_and_encode_order(monkeypatch):
    import pytest
    from contextlib import nullcontext
    from types import SimpleNamespace
    from touchwam.third_party.wan import encode
    from touchwam.third_party.wan.variants.ti2v import TI2VVariant
    from touchwam.models.video_backbone.wan_backbone import WanBase

    backbone = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.bfloat16, _variant=TI2VVariant(), video_encoder=None,
        _timed=lambda _: nullcontext(), _tokenizer=None, text_encoder=None, _video_encode_first=True,
    )
    monkeypatch.setattr(encode, "encode_text", lambda *a, **kw: (None, None))
    latent = torch.zeros(48, 3, 24, 20, dtype=torch.bfloat16)
    result = WanBase.preprocess_input_for_train(backbone, text=["task"],
                                               cached_video=([latent], (9, 384, 320)))
    assert result["input_latents"].shape == (1, 48, 3, 24, 20)
    with pytest.raises(ValueError, match="geometry"):
        WanBase.preprocess_input_for_train(backbone, text=["task"],
                                           cached_video=([latent], (8, 384, 320)))
    with pytest.raises(ValueError, match="dtype"):
        WanBase.preprocess_input_for_train(backbone, text=["task"],
                                           cached_video=([latent.float()], (9, 384, 320)))

def test_online_video_encode_order_remains_configurable(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from touchwam.third_party.wan import encode
    from touchwam.third_party.wan.variants.ti2v import TI2VVariant
    from touchwam.models.video_backbone.wan_backbone import WanBase

    for encode_first, expected in ((True, ["video", "text"]), (False, ["text", "video"])):
        seen = []
        latent = torch.zeros(1, 48, 3, 2, 2, dtype=torch.bfloat16)

        def video(frames, kw):
            seen.append("video")
            return latent, None

        def text(*a, **kw):
            seen.append("text")
            return None, None

        monkeypatch.setattr(encode, "encode_text", text)
        bb = SimpleNamespace(
            device=torch.device("cpu"), dtype=torch.bfloat16, _variant=TI2VVariant(),
            _timed=lambda _: nullcontext(), _tokenizer=None, text_encoder=None,
            _video_encode_first=encode_first, _encode_train_video=video,
            _height_division_factor=16, _width_division_factor=16,
            _time_division_factor=4, _time_division_remainder=1,
        )
        result = WanBase.preprocess_input_for_train(
            bb, frames=[[Image.new("RGB", (32, 32)) for _ in range(9)]], text=["task"])
        assert seen == expected and result["input_latents"] is latent


def test_phase2_relative_stats_and_controller_targets(monkeypatch, tmp_path):
    from touchwam.data import handson_phase2 as phase2
    from touchwam.data.registry import build_dataset
    from touchwam.data.eef_base_delta import compose, invert_table
    root, _ = _fixture(tmp_path)
    provenance = root / phase2.JOINT_PROVENANCE
    provenance.parent.mkdir()
    provenance.write_text(json.dumps({
        "target_order_schema": "dexomni.wuji.hand20.control.v1", "conversion_applied": True,
        "target_hand_joint_names": {side: [f"{side}_finger{f}_joint{j}"
            for f in range(1, 6) for j in range(1, 5)] for side in ("left", "right")}}))
    # A non-identity measured orientation detects left/right multiplication mistakes.
    path = root / "data/episode_000000.parquet"
    table = pq.read_table(path)
    measured = np.asarray(table["observation.state"].to_pylist(), np.float32)
    measured[:, 3:6] = [np.pi / 2, 0, 0]
    measured[:, :3] += 0.25
    table = table.set_column(table.schema.get_field_index("observation.state"),
                             "observation.state", pa.array(measured.tolist()))
    pq.write_table(table, path)
    handson.HandsOnDataset._numeric.cache_clear()
    stats = tmp_path / "relative.json"
    phase2.write_stats(root, stats, max_windows=8)
    monkeypatch.setattr(handson, "decode_video_frames",
                        lambda path, indices, height, width: [Image.new("RGB", (8, 8)) for _ in indices])
    ds = build_dataset({"type": "handson_phase2", "data_root": str(root),
        "action_stats_path": str(stats), "normalize_mode": "quantile", "action_mode": "eef_base_delta",
        "expected_modalities": ["video_action"]})
    sample = ds[0]
    inner = ds.datasets[0]
    s52, a52, _, _ = inner._numeric(str(path))
    anchor = phase2.slots(handson.eef52_to_unified58(s52[:1]))[0]
    expected = phase2.slots(handson.eef52_to_unified58(a52[:32]))
    recovered = invert_table(sample["action"].numpy()[:, handson.DST], *inner._action_table[:2])
    composed = compose(phase2.slots(recovered), anchor)
    np.testing.assert_allclose(composed[:, handson.DST], expected[:, handson.DST], atol=2e-5)
    assert sample["action_mask"][0].sum() == 58
    assert not sample["action_mask"][:, [9, 13, 27, 32, 33, 43, 47, 61, 66, 67, 68, 79]].any()
    assert np.isfinite(sample["action"].numpy()).all()
    assert ds.training_data_contract["action_semantics"] == "controller_command_relative_to_measured_chunk_start"
    # A same-shape artifact from another dataset must fail before serving any data.
    raw = json.loads(stats.read_text())
    raw["handson_phase2"]["manifest_sha256"] = "wrong"
    stats.write_text(json.dumps(raw))
    import pytest
    with pytest.raises(ValueError, match="statistics differ"):
        phase2.HandsOnPhase2Dataset.from_config({"data_root": str(root), "action_stats_path": str(stats),
            "action_mode": "eef_base_delta", "normalize_mode": "quantile"})
