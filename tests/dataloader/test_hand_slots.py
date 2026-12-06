"""Hand slot specs -> reader layouts (touchwam/data/hand_slots.py)."""

import hashlib

import numpy as np
import pytest
import yaml

from touchwam.data.hand_slots import (
    LEFT_HAND_BASE,
    RIGHT_HAND_BASE,
    hand_unify_map,
    load_hand_slot_spec,
    orient_stats,
    resolve_hand_slot_layout,
    unverified_layout,
)
from touchwam.data.utils.lerobotv3 import DataContractError
from touchwam.data.utils.normalization import apply_normalization

NAMES = [f"slot_{i}" for i in range(24)]
OFFSETS = [4, 0, 9]
SIGN = {"left": [1, -1, -1], "right": [1, 1, -1]}


def _spec(**changes):
    joints = [
        {
            "index_in_hand": i,
            "vector_index": {"left": 14 + i, "right": 17 + i},
            "slot": NAMES[o],
            "slot_offset": o,
            "unified_index": {"left": LEFT_HAND_BASE + o, "right": RIGHT_HAND_BASE + o},
            "sign": {"left": SIGN["left"][i], "right": SIGN["right"][i]},
        }
        for i, o in enumerate(OFFSETS)
    ]
    spec = {
        "schema": "dexhand_slot_spec_v1",
        "status": "published",
        "dataset": {"name": "Toy", "bucket_name_prefixes": ["toy_"]},
        "slot_vocabulary": {
            "names": NAMES,
            "unified_vector": {"width": 80, "left_hand_base": 10, "right_hand_base": 44, "slots_per_hand": 24},
        },
        "features": [
            {"key": "action", "hand_block": {"left": [14, 17], "right": [17, 20]}},
            {"key": "observation.state", "hand_block": {"left": [14, 17], "right": [17, 20]}},
        ],
        "joints": joints,
        "unified_map": {
            "left": {"source_indices": [14, 15, 16], "target_indices": [LEFT_HAND_BASE + o for o in OFFSETS], "sign": SIGN["left"]},
            "right": {"source_indices": [17, 18, 19], "target_indices": [RIGHT_HAND_BASE + o for o in OFFSETS], "sign": SIGN["right"]},
            "valid_mask_overrides": [
                {"where": {"robot_type": "toy_b"}, "side": "right", "hand_dims": [1, 2], "features": ["action", "observation.state"], "valid": False},
                {"where": {"buckets": ["toy_dead_state"]}, "side": "both", "hand_dims": "all", "features": ["observation.state"], "valid": False},
                {"where": {"robot_type": "toy_a"}, "vector_indices": [28, 29], "features": ["action"], "valid": False},
            ],
        },
    }
    spec.update(changes)
    return spec


def _write(tmp_path, spec, name="toy_hand_v1", sums=True):
    d = tmp_path / "Toy" / "hand_slots" / name
    d.mkdir(parents=True)
    text = yaml.safe_dump(spec, sort_keys=False)
    (d / "hand_slot_spec.yaml").write_text(text)
    if sums:
        (d / "SHA256SUMS").write_text(f"{hashlib.sha256(text.encode()).hexdigest()}  ./hand_slot_spec.yaml\n")
    return d


def _resolve(specs, bucket, robot_type="toy_a", action=((14, 15, 16), (17, 18, 19)), state=((14, 15, 16), (17, 18, 19))):
    return resolve_hand_slot_layout(specs, bucket=bucket, robot_type=robot_type, k_left=3, k_right=3, action_index=action,
                                    state_index=state, features=("action", "observation.state"))


def test_layout_slots_signs_and_map(tmp_path):
    d = _write(tmp_path, _spec())
    spec = load_hand_slot_spec(d)
    assert spec.spec_id == "Toy/hand_slots/toy_hand_v1" and spec.covers("toy_pick") and not spec.covers("other_pick")
    lay = _resolve([d], "toy_pick")
    assert lay.offsets[0].tolist() == OFFSETS and lay.signs[1].tolist() == [1, 1, -1]
    assert all(v.all() for v in lay.action_valid + lay.state_valid)
    assert lay.raw_masks() == (None, None)
    # raw [L_pose9, L3, R_pose9, R3] -> pose slots, then each finger to its own slot
    assert hand_unify_map(3, 3, lay) == list(range(9)) + [14, 10, 19] + list(range(34, 43)) + [48, 44, 53]
    assert hand_unify_map(3, 3) == list(range(9)) + [10, 11, 12] + list(range(34, 43)) + [44, 45, 46]
    sign = lay.raw_sign()
    assert sign.tolist() == [1] * 9 + [1, -1, -1] + [1] * 9 + [1, 1, -1]
    assert lay.raw_sign(tail=2).shape == (26,)


def test_mask_overrides_by_robot_type_and_bucket(tmp_path):
    d = _write(tmp_path, _spec())
    lay = _resolve([d], "toy_pick", robot_type="toy_b")
    assert lay.action_valid[1].tolist() == [True, False, False] and lay.state_valid[1].tolist() == [True, False, False]
    assert lay.action_valid[0].all() and lay.state_valid[0].all()
    action_mask, state_mask = lay.raw_masks(tail=2)
    assert action_mask.tolist() == [True] * 9 + [True] * 3 + [True] * 9 + [True, False, False] + [True] * 2
    assert np.array_equal(action_mask, state_mask)
    dead = _resolve([d], "toy_dead_state")
    assert all(v.all() for v in dead.action_valid) and not any(v.any() for v in dead.state_valid)
    action_mask, state_mask = dead.raw_masks()
    assert action_mask is None and state_mask.tolist() == [True] * 9 + [False] * 3 + [True] * 9 + [False] * 3


def test_no_specs_keeps_the_old_layout_and_uncovered_hands_are_masked(tmp_path):
    assert _resolve(None, "toy_pick") is None and _resolve([], "toy_pick") is None
    d = _write(tmp_path, _spec())
    lay = _resolve([d], "other_robot_pick")
    assert lay.spec_id is None and not any(v.any() for v in lay.action_valid + lay.state_valid)
    assert hand_unify_map(3, 3, lay) == hand_unify_map(3, 3)
    assert unverified_layout(2, 5).dof == (2, 5)


@pytest.mark.parametrize("mode", ["quantile", "min-max", "z-score"])
def test_orient_stats_equals_flipping_the_normalized_value(mode):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 6)).astype(np.float32) * 3 + np.arange(6, dtype=np.float32)
    stats = {"mean": x.mean(0), "std": x.std(0), "min": x.min(0), "max": x.max(0),
             "q01": np.quantile(x, 0.01, axis=0).astype(np.float32), "q99": np.quantile(x, 0.99, axis=0).astype(np.float32)}
    sign = np.asarray([1, -1, 1, -1, -1, 1], dtype=np.float32)
    oriented = orient_stats(stats, sign)
    np.testing.assert_allclose(apply_normalization(x * sign, oriented, mode), apply_normalization(x, stats, mode) * sign, atol=1e-5)
    assert orient_stats(stats, None) is stats and orient_stats(None, sign) is None
    with pytest.raises(DataContractError):
        orient_stats(stats, sign[:4])


def test_refuses_drafts_changed_files_and_inconsistent_specs(tmp_path):
    with pytest.raises(DataContractError, match="published"):
        load_hand_slot_spec(_write(tmp_path, _spec(status="draft"), name="draft_v1"))
    d = _write(tmp_path, _spec(), name="edited_v1")
    (d / "hand_slot_spec.yaml").write_text((d / "hand_slot_spec.yaml").read_text() + "\n# edited\n")
    with pytest.raises(DataContractError, match="sha256"):
        load_hand_slot_spec(d)
    bad = _spec()
    bad["unified_map"]["left"]["sign"] = [1, 1, 1]
    with pytest.raises(DataContractError, match="disagrees"):
        load_hand_slot_spec(_write(tmp_path, bad, name="bad_sign_v1"))
    bad = _spec()
    bad["unified_map"]["valid_mask_overrides"].append({"where": {"frames": [1, 2]}, "side": "left", "hand_dims": "all", "features": ["action"], "valid": False})
    with pytest.raises(DataContractError, match="cannot interpret"):
        load_hand_slot_spec(_write(tmp_path, bad, name="bad_mask_v1"))
    # Per-episode masks parse (HandColumns applies them) but the per-bucket readers refuse them.
    per_episode = _spec()
    per_episode["unified_map"]["valid_mask_overrides"].append({"where": {"episodes": [1, 2]}, "side": "left", "hand_dims": "all", "features": ["action"], "valid": False})
    d = _write(tmp_path, per_episode, name="per_episode_v1")
    assert load_hand_slot_spec(d).layout("toy_x", "toy_a").episode_invalid
    with pytest.raises(DataContractError, match="per-episode"):
        _resolve([str(d)], "toy_x")


def test_relative_spec_names_need_a_root(tmp_path):
    d = _write(tmp_path, _spec(), name="rel_v1")
    kwargs = dict(bucket="toy_pick", robot_type=None, k_left=3, k_right=3, action_index=((14, 15, 16), (17, 18, 19)),
                  state_index=((14, 15, 16), (17, 18, 19)), features=("action", "observation.state"))
    lay = resolve_hand_slot_layout(["rel_v1"], root=d.parent, **kwargs)
    assert lay.spec_id == "Toy/hand_slots/rel_v1"
    assert resolve_hand_slot_layout([str(d)], root="/nonexistent", **kwargs).spec_id == lay.spec_id  # absolute wins
    with pytest.raises(ValueError, match="hand_slot_spec_root"):
        resolve_hand_slot_layout(["rel_v1"], **kwargs)


def test_bucket_must_match_the_spec(tmp_path):
    d = _write(tmp_path, _spec(), name="a_v1")
    with pytest.raises(DataContractError, match="indices"):
        _resolve([d], "toy_pick", action=((15, 16, 17), (18, 19, 20)))
    with pytest.raises(DataContractError, match="indices"):
        _resolve([d], "toy_pick", state=((14, 15, 16), (20, 21, 22)))
    with pytest.raises(DataContractError, match="DOF"):
        resolve_hand_slot_layout([d], bucket="toy_pick", robot_type=None, k_left=4, k_right=4, action_index=((), ()), state_index=((), ()),
                                 features=("action", "observation.state"))
    other = _write(tmp_path, _spec(), name="b_v1")
    with pytest.raises(DataContractError, match="more than one"):
        _resolve([d, other], "toy_pick")
