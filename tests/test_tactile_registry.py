"""Frozen identities, native coverage, unique regions and sensor composition and safe warm-starts."""

import copy
import json
from pathlib import Path

import pytest
import torch

from touchwam.models import build_architecture
from touchwam.tactile.layout import SurfaceLayout, SurfaceSpec
from touchwam.tactile.regions import collate_regions
from touchwam.tactile.registry import (
    REGION_NAMES,
    REGIONS,
    REGISTRY_SHA256,
    REGISTRY_VERSION,
    action_dims,
    region_id,
    region_spec,
    registry_document,
)
from tests.test_touchwam import open_gates, tiny_config
from tests.test_touchwam_regions import models as regional_models
from tests.test_touchwam_regions import regional_inputs, regional_loss_inputs

RIGHT_A, RIGHT_B = region_id("right.gripper.jaw_a.surface"), region_id("right.gripper.jaw_b.surface")
LEFT_A, LEFT_B = region_id("left.gripper.jaw_a.surface"), region_id("left.gripper.jaw_b.surface")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def models(monkeypatch, tmp_path):
    return regional_models.__wrapped__(monkeypatch, tmp_path)


def test_frozen_registry_and_serialized_contract():
    assert REGISTRY_VERSION == "touchwam_regions_67_v3"
    assert REGISTRY_SHA256 == "24ed2cb34eb8ceb8dd9512c2161087f0a814e05d0ec84f44ec96100a892c9069"
    assert len(REGIONS) == 67
    assert [r.id for r in REGIONS] == list(range(67))
    assert json.loads((ROOT / "docs/touchwam/region_registry_v3.json").read_text()) == json.loads(
        json.dumps(registry_document())
    )
    assert "palm" in region_spec("right.thumb.base_thenar").groups
    with pytest.raises(ValueError, match="Unregistered"):
        region_spec("right.index.tpi")


def test_order_follows_the_action_vector():
    """Left before right, thumb to little finger, palm to tip; regions name the action dimensions they move."""
    hand = [r for r in REGIONS if r.family in ("hand", "arm")]
    assert [r.side for r in hand] == ["left"] * 29 + ["right"] * 29
    fingers = [r.name.split(".")[1] for r in hand[:19]]
    assert fingers == ["thumb"] * 3 + ["index"] * 4 + ["middle"] * 4 + ["ring"] * 4 + ["pinky"] * 4
    assert [r.name for r in hand[3:7]] == ["left.index.base", "left.index.proximal", "left.index.middle", "left.index.tip"]
    assert action_dims("left.thumb.base_thenar") == (10, 11) and action_dims("left.thumb.tip") == (14,)
    assert action_dims("right.index.proximal") == (44 + 5, 44 + 6) and action_dims("right.index.tip") == (44 + 8,)
    assert action_dims("left.pinky.base") == action_dims("left.palm.hypothenar") == (10 + 17,)
    assert action_dims("right.wrist") == (44 + 22, 44 + 23)
    assert action_dims("left.gripper.jaw_a.surface") == (9,) and action_dims("right.gripper.base") == (43,)
    assert action_dims("left.palm.central") == () and action_dims("generic.surface") == ()
    # every hand slot of both hands is reached by some region, and dims of one side stay on that side
    reached = {d for r in REGIONS for d in action_dims(r.name)}
    assert set(range(10, 34)) | set(range(44, 68)) <= reached
    for r in REGIONS:
        if r.side == "left":
            assert all(d < 34 for d in action_dims(r.name))
        if r.side == "right":
            assert all(34 <= d < 68 for d in action_dims(r.name))


def _full_hand_30_layout() -> SurfaceLayout:
    """Synthetic 30-region bimanual hand layout covering fingertips, phalanges, and palm."""
    region_names = [
        "right.thumb.tip", "right.thumb.proximal", "right.thumb.base_thenar",
        "right.index.tip", "right.index.middle", "right.index.proximal",
        "right.middle.tip", "right.middle.middle", "right.middle.proximal",
        "right.ring.tip", "right.ring.middle", "right.ring.proximal",
        "right.pinky.tip", "right.pinky.middle", "right.palm",
        "left.thumb.tip", "left.thumb.proximal", "left.thumb.base_thenar",
        "left.index.tip", "left.index.middle", "left.index.proximal",
        "left.middle.tip", "left.middle.middle", "left.middle.proximal",
        "left.ring.tip", "left.ring.middle", "left.ring.proximal",
        "left.pinky.tip", "left.pinky.middle", "left.palm",
    ]
    return SurfaceLayout(
        "synthetic_full_hand_30",
        tuple(
            SurfaceSpec(
                native_key=f"s/{i}",
                region=r,
                sensor="synthetic_glove",
                representation="deform",
                units="uint8",
                native_shape=(8, 8),
                mapping_note=f"Synthetic region {r}",
            )
            for i, r in enumerate(region_names)
        ),
    )


def test_layouts_keep_full_hand_coverage_and_gripper_identity():
    directory = ROOT / "configs/tactile_layouts"
    sharpa = SurfaceLayout.load(directory / "sharpa_ten_fingertips.json")
    full_hand = _full_hand_30_layout()
    gripper = SurfaceLayout.load(directory / "univtac_isaac51_gripper.json")
    assert len(sharpa.surfaces) == 10
    assert len(full_hand.surfaces) == 30
    assert len(full_hand.select("fingertips").surfaces) == 10
    assert len(full_hand.select("without_palm").surfaces) == 26
    assert not any("pinky.proximal" in s.region for s in full_hand.surfaces)
    assert [s.key for s in gripper.surfaces] == [RIGHT_A, RIGHT_B]
    assert {s.representation for s in gripper.surfaces} == {"univtac_rgb_marker_v1"}
    assert [s.region for s in gripper.surfaces] == ["right.gripper.jaw_a.surface", "right.gripper.jaw_b.surface"]
    dual = SurfaceLayout.load(directory / "dual_gripper_deform_example.json")
    assert [s.key for s in dual.surfaces] == [RIGHT_A, RIGHT_B, LEFT_A, LEFT_B]
    SurfaceLayout.load(directory / "single_arm_composed_deform_example.json")


def test_unique_regions_and_unsupported_instance_fields(tmp_path):
    fields = dict(
        region="generic.surface",
        sensor="new_sensor",
        representation="deform",
        units="uint8",
        native_shape=(7, 11),
        mapping_note="Other contact skin, fixed native coverage",
    )
    one = SurfaceSpec(native_key="pad/A", **fields)
    with pytest.raises(ValueError, match="Duplicate region"):
        SurfaceLayout("bad", (one, SurfaceSpec(native_key="pad/B", **fields)))
    with pytest.raises(TypeError, match="surface_id"):
        SurfaceSpec(native_key="pad/B", surface_id=1, **fields)
    with pytest.raises(ValueError, match="mapping_note"):
        SurfaceSpec(native_key="unknown", **dict(fields, mapping_note=""))
    assert "tactile_surface_ids" not in SurfaceLayout("one", (one,)).identity_fields()
    for name in ("gripper.jaw_a.surface", "gripper.jaw_b.surface", "gripper.base"):
        with pytest.raises(ValueError, match="Unregistered"):
            region_spec(name)


def test_canonical_config_and_contract(models):
    _, _, model = models
    assert tuple(model.tactile_spec["region_names"]) == REGION_NAMES
    assert model.tactile_input_contract["region_registry"] == REGISTRY_VERSION
    cfg = tiny_config()
    cfg["tactile"]["region_names"] = list(reversed(REGION_NAMES))
    with pytest.raises(ValueError, match="frozen"):
        build_architecture("touchwam_regions", cfg)


def test_checkpoint_binds_frozen_registry_hash(models, tmp_path):
    from safetensors.torch import save_file

    _, _, model = models
    metadata = dict(model.checkpoint_metadata, tactile_region_registry_sha256="different_definition")
    path = tmp_path / "incompatible.safetensors"
    save_file(model.state_dict(), str(path), metadata=metadata)
    with pytest.raises(RuntimeError, match="metadata"):
        model.load_checkpoint(str(path))


def test_composite_palm_group_and_full_hand_gradients(models):
    _, _, model = models
    layout = _full_hand_30_layout()
    ids = torch.tensor([s.key for s in layout.surfaces])
    # Synthetic DEFORM fixture tests geometry/identity routing, not a force codec.
    args = regional_inputs(30)
    args["tactile_region_ids"] = ids[None].expand(2, -1)
    condition = model._condition(
        args["tactile_maps"],
        args["tactile_valid"],
        2,
        region_ids=args["tactile_region_ids"],
        layout_present=args["tactile_layout_present"],
        palm_mode="off",
    )
    assert condition[3].sum(1).tolist() == [26, 26]
    masked = [i for i, s in enumerate(layout.surfaces) if "palm" in region_spec(s.region).groups]
    assert masked == [2, 14, 17, 29]
    assert not condition[3][:, masked].any()
    losses = regional_loss_inputs(30)
    losses["tactile_region_ids"] = args["tactile_region_ids"]
    model.compute_loss(**losses)["loss"].backward()
    assert model.touch_v2.region_embedding.weight.grad[ids].abs().sum() > 0


def test_left_right_gripper_history_and_future_permute_together(models):
    _, _, model = models
    model.eval()
    open_gates(model)
    args = regional_inputs(2, batch=1)
    args["tactile_region_ids"][:] = 61
    with pytest.raises(ValueError, match="Duplicate"):
        model(**args)
    args["tactile_region_ids"] = torch.tensor([[RIGHT_A, LEFT_A]])
    before = model(**args)
    swapped = dict(args)
    for key in ("tactile_maps", "tactile_valid"):
        swapped[key] = args[key].flip(2)
    for key in ("tactile_region_ids", "tactile_layout_present"):
        swapped[key] = args[key].flip(1)
    swapped["noisy_tactile"] = args["noisy_tactile"].reshape(1, 2, 2, 4, 16).flip(2).flatten(1, 3)
    after = model(**swapped)
    for a, b in zip(before[:2], after[:2]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        before[2].reshape(1, 2, 2, 4, 16).flip(2), after[2].reshape(1, 2, 2, 4, 16), rtol=1e-5, atol=1e-6
    )
    # Left/right region identities keep independent RNG, stable under permutations.
    condition, _, mask = model.prepare_tactile_generation(
        args["tactile_maps"],
        args["tactile_valid"],
        region_ids=args["tactile_region_ids"],
        layout_present=args["tactile_layout_present"],
    )
    noise = model.sample_tactile_noise(condition, mask, 42).reshape(1, 2, 2, 4, 16)
    assert not torch.equal(noise[:, :, 0], noise[:, :, 1])
    swapped_condition, _, swapped_mask = model.prepare_tactile_generation(
        swapped["tactile_maps"],
        swapped["tactile_valid"],
        region_ids=swapped["tactile_region_ids"],
        layout_present=swapped["tactile_layout_present"],
    )
    torch.testing.assert_close(
        noise.flip(2), model.sample_tactile_noise(swapped_condition, swapped_mask, 42).reshape_as(noise), rtol=0, atol=0
    )


@pytest.mark.parametrize("merge", [False, True])
def test_left_right_gripper_generation_keeps_unique_regions(models, merge):
    _, _, model = models
    args = regional_inputs(2, batch=1)
    result = model.generate(
        schedule=[(1000, 1000), (0, 0)],
        prompt="pick",
        action_num_frames=5,
        decode_video=False,
        cfg_scale=2,
        cfg_merge=merge,
        proprio=args["proprio"],
        tactile_maps=args["tactile_maps"],
        tactile_valid=args["tactile_valid"],
        tactile_region_ids=torch.tensor([[RIGHT_A, LEFT_A]]),
        tactile_layout_present=args["tactile_layout_present"],
    )
    assert result["tactile_region_names"] == ["right.gripper.jaw_a.surface", "left.gripper.jaw_a.surface"]
    assert "tactile_surface_ids" not in result
    assert result["future_tactile_maps"].shape == (2, 2, 1, 8, 8)


def test_collate_unique_regions_and_reject_deprecated_identity():
    args = regional_loss_inputs(2)
    sample = {
        k: v[0]
        for k, v in args.items()
        if k
        in ("tactile_maps", "tactile_valid", "future_tactile_maps", "future_tactile_valid", "tactile_layout_present")
    }
    sample.update(
        tactile_region_names=["right.gripper.jaw_a.surface", "left.gripper.jaw_a.surface"],
        tactile_codec="sharpa_deform_gray_v1",
    )
    out = collate_regions([sample], map_size=8, history=2, future_frames=2)
    assert out["tactile_region_ids"].tolist() == [[RIGHT_A, LEFT_A]]
    assert "tactile_surface_ids" not in out
    sample["tactile_surface_ids"] = [0, 0]
    with pytest.raises(ValueError, match="removed"):
        collate_regions([sample], map_size=8, history=2, future_frames=2)


def test_unique_region_loss_and_history_codes(models):
    _, _, model = models
    args = regional_loss_inputs(2)
    args["tactile_region_ids"][:] = 61
    args["tactile_region_ids"] = torch.tensor([[RIGHT_A, LEFT_A], [RIGHT_A, LEFT_A]])
    args["tactile_maps"][:, :, 1] = args["tactile_maps"][:, :, 0]
    condition = model._condition(
        args["tactile_maps"],
        args["tactile_valid"],
        2,
        region_ids=args["tactile_region_ids"],
        layout_present=args["tactile_layout_present"],
    )
    history = condition[0].reshape(2, 2, 2, 4, -1)
    assert not torch.equal(history[:, :, 0], history[:, :, 1])
    model.compute_loss(**args)["loss"].backward()
    assert model.touch_v2.region_embedding.weight.grad[[RIGHT_A, LEFT_A]].abs().sum() > 0


def test_online_history_rejects_duplicate_regions():
    import numpy as np

    from touchwam.tactile.regions import DeformHistory

    with pytest.raises(ValueError, match="duplicate"):
        DeformHistory(["generic.surface"] * 2, size=8)
    names = ["right.gripper.jaw_a.surface", "left.gripper.jaw_a.surface"]
    history = DeformHistory(names, size=8)
    value = history.append(0, {names[1]: np.zeros((8, 8), dtype=np.uint8)})
    assert "tactile_surface_ids" not in value
    assert value["tactile_valid"][-1].tolist() == [False, True]
    assert value["tactile_region_ids"].tolist() == [RIGHT_A, LEFT_A]


def test_runtime_rejects_deprecated_surface_ids(models):
    _, _, model = models
    args = regional_inputs()
    with pytest.raises(ValueError, match="removed"):
        model(**dict(args, tactile_surface_ids=torch.zeros_like(args["tactile_region_ids"])))
    args = regional_loss_inputs()
    with pytest.raises(ValueError, match="removed"):
        model.compute_loss(**dict(args, tactile_surface_ids=torch.zeros_like(args["tactile_region_ids"])))


def test_composed_region_roi_reaches_model_and_predictions(models):
    import numpy as np

    from touchwam.tactile.composition import SensorTile

    _, _, model = models
    surface = SurfaceSpec(
        "composed/a",
        "right.gripper.jaw_a.surface",
        "sharpa_real",
        "sharpa_deform_gray_v1",
        "uint8_intensity",
        (8, 8),
        tiles=(SensorTile("a", (4, 4), (0, 0)), SensorTile("b", (4, 4), (4, 4))),
    )
    frame = SurfaceLayout("fixture", (surface,)).compose(
        {"a": np.zeros((4, 4), np.uint8), "b": np.full((4, 4), 255, np.uint8)}, dtype="uint8"
    )
    args = regional_inputs(1, batch=1)
    args["tactile_region_ids"][:] = RIGHT_A
    args["tactile_maps"][:] = torch.from_numpy(frame["maps"][surface.region]).float() / 255
    spatial = torch.from_numpy(frame["spatial_valid"][surface.region])[None, None, None]
    args["tactile_spatial_valid"] = spatial
    condition, query, mask = model.prepare_tactile_generation(
        args["tactile_maps"],
        args["tactile_valid"],
        region_ids=args["tactile_region_ids"],
        layout_present=args["tactile_layout_present"],
        spatial_valid=spatial,
    )
    assert condition[6].all() and condition[4].sum() == 32
    # Decoder keeps both measured tiles and masks both unmeasured quadrants.
    result = model.decode_tactile_generation(torch.zeros_like(args["noisy_tactile"]), query, condition)
    maps = result["future_tactile_maps"]
    assert np.all(maps[..., :4, 4:] == 0) and np.all(maps[..., 4:, :4] == 0)
    assert np.all(maps[..., :4, :4] == 0.5) and np.all(maps[..., 4:, 4:] == 0.5)
