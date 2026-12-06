"""hand_slots.HandColumns: hand values of the phase-2 reader in slot convention."""
import hashlib

import numpy as np
import pyarrow as pa
import pytest
import yaml

from touchwam.data.hand_slots import (HandColumns, load_hand_slot_spec, resolve_hand_slot_layout,
                                           select_hand_slot_spec)
from touchwam.data.utils.lerobotv3 import DataContractError

SLOTS = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP", "index_MCP_FE", "index_MCP_AA",
         "index_PIP", "index_DIP", "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP", "ring_MCP_FE",
         "ring_MCP_AA", "ring_PIP", "ring_DIP", "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
         "wrist_FE", "wrist_AA"]
BASE = {"left": 10, "right": 44}


def make_spec(tmp_path, name, *, slots, vec, sign, features, sides=("left", "right"), dataset=None, overrides=(),
              to_slot_value=None):
    joints = []
    for i, slot in enumerate(slots):
        o = SLOTS.index(slot)
        j = {"index_in_hand": i, "vector_index": {s: vec[s][i] for s in sides}, "slot": slot, "slot_offset": o,
             "unified_index": {s: BASE[s] + o for s in sides}, "sign": {s: sign[s][i] for s in sides}}
        if to_slot_value:
            j["to_slot_value"] = to_slot_value
        joints.append(j)
    ds = {"name": "Toy", **(dataset or {})}
    if tuple(sides) != ("left", "right"):
        ds["sides"] = list(sides)
    body = {"schema": "dexhand_slot_spec_v1", "status": "published", "dataset": ds,
            "slot_vocabulary": {"names": SLOTS, "unified_vector": {"width": 80, "left_hand_base": 10, "right_hand_base": 44,
                                                                   "slots_per_hand": 24}},
            "features": features, "joints": joints,
            "unified_map": {**{s: {"target_indices": [j["unified_index"][s] for j in joints],
                                   "sign": [j["sign"][s] for j in joints]} for s in sides},
                            "valid_mask_overrides": list(overrides)}}
    d = tmp_path / "Toy" / "hand_slots" / name
    d.mkdir(parents=True)
    text = yaml.safe_dump(body, sort_keys=False)
    (d / "hand_slot_spec.yaml").write_text(text)
    (d / "SHA256SUMS").write_text(f"{hashlib.sha256(text.encode()).hexdigest()}  ./hand_slot_spec.yaml\n")
    return load_hand_slot_spec(d)


def info(**shapes):
    return {k: {"dtype": "float32", "shape": list(v)} for k, v in shapes.items()}


def test_one_hand_in_the_left_slots(tmp_path):
    spec = make_spec(tmp_path, "one_v1", slots=["index_MCP_AA", "index_MCP_FE"], vec={"left": [2, 3]},
                     sign={"left": [1, -1]}, sides=("left",),
                     features=[{"key": "action", "width": 4, "hand_block": {"left": [2, 4]}},
                               {"key": "observation.state", "width": 5, "hand_block": {"left": [3, 5]}}])
    assert spec.dof == (2, 0) and spec.sides == ("left",)
    cols = HandColumns(spec, spec.layout("b", None), {"state": "observation.state", "action": "action"},
                       info(action=[4], **{"observation.state": [5]}))
    t = pa.table({"action": [[0, 0, 1.0, 2.0], [0, 0, 3.0, 4.0]], "observation.state": [[0, 0, 0, 5.0, 6.0]] * 2})
    np.testing.assert_allclose(cols.read(t, "action", 2), [[1, -2], [3, -4]])
    np.testing.assert_allclose(cols.read(t, "state", 2), [[5, -6], [5, -6]])
    # without per-hand DOF metadata the resolver takes equal hands only
    with pytest.raises(DataContractError, match="DOF"):
        resolve_hand_slot_layout([str(spec.path.parent)], bucket="b", robot_type=None, k_left=2, k_right=2,
                                 action_index=([2, 3], []), state_index=([3, 4], []), features=("action", "observation.state"))


def test_hand_per_column_and_next_state_action(tmp_path):
    spec = make_spec(tmp_path, "cols_v1", slots=["index_MCP_FE", "middle_MCP_FE"], vec={"left": [0, 1], "right": [0, 1]},
                     sign={"left": [1, 1], "right": [1, 1]},
                     features=[{"key": "l", "width": 2, "hand_block": {"left": [0, 2]}},
                               {"key": "r", "width": 2, "hand_block": {"right": [0, 2]}}])
    feats = {**info(l=[2], r=[2]), "l.valid": {"dtype": "bool", "shape": [1]}}
    cols = HandColumns(spec, spec.layout("b", None), {"state": {"left": "l", "right": "r"}, "action": "next_state"}, feats)
    assert set(cols.columns) == {"l", "l.valid", "r"}
    t = pa.table({"l": [[1.0, 1], [2, 2], [3, 3], [4, 4]], "l.valid": [True, True, False, True],
                  "r": [[5.0, 5], [6, 6], [7, 7], [8, 8]]})
    ep = np.array([0, 0, 0, 1])
    s = cols.read(t, "state", 4, episodes=ep)
    assert np.isnan(s[2, :2]).all() and s[2, 2] == 7
    a = cols.read(t, "action", 4, episodes=ep)
    np.testing.assert_allclose(a[0], [2, 2, 6, 6])
    assert np.isnan(a[1, :2]).all() and a[1, 2] == 7  # the next left value is unmeasured
    assert np.isnan(a[2]).all() and np.isnan(a[3]).all()  # episode boundary, last row
    # statistics pass the following rows explicitly
    nxt = cols.read(t.slice(0, 2), "action", 2, episodes=ep[:2], next_frame=t.slice(1, 2), next_episodes=ep[1:3])
    np.testing.assert_allclose(nxt[0], [2, 2, 6, 6])


def test_per_episode_masks_and_value_bounds(tmp_path):
    spec = make_spec(tmp_path, "ep_v1", slots=["index_MCP_FE"], vec={"left": [0], "right": [1]},
                     sign={"left": [-1], "right": [-1]},
                     features=[{"key": "action", "width": 2, "hand_block": {"left": [0, 1], "right": [1, 2]}},
                               {"key": "observation.state", "width": 2, "hand_block": {"left": [0, 1], "right": [1, 2]}}],
                     to_slot_value={"action": "min(action, 1.0)", "state": "as stored"},
                     overrides=[{"feature": "observation.state", "side": "right", "hand_dims": "all",
                                 "where": {"episodes": [7]}, "valid": False}])
    layout = spec.layout("b", None)
    assert layout.episode_invalid and "action" in layout.bounds
    cols = HandColumns(spec, layout, {"state": "observation.state", "action": "action"},
                       info(action=[2], **{"observation.state": [2]}))
    t = pa.table({"action": [[1.5, 0.5], [0.2, 1.7]], "observation.state": [[1.5, 0.5], [0.2, 1.7]]})
    ep = np.array([3, 7])
    np.testing.assert_allclose(cols.read(t, "action", 2, episodes=ep), [[-1.0, -0.5], [-0.2, -1.0]])
    s = cols.read(t, "state", 2, episodes=ep)
    np.testing.assert_allclose(s[0], [-1.5, -0.5])
    assert s[1, 0] == -0.2 and np.isnan(s[1, 1])
    with pytest.raises(DataContractError, match="per-episode"):
        resolve_hand_slot_layout([str(spec.path.parent)], bucket="b", robot_type=None, k_left=1, k_right=1,
                                 action_index=([0], [1]), state_index=([0], [1]), features=("action", "observation.state"))


def test_explicit_joint_order_and_variable_width_rows(tmp_path):
    order = {"left": [0, 1], "right": [3, 2]}
    spec = make_spec(tmp_path, "order_v1", slots=["index_MCP_FE", "middle_MCP_FE"], vec=order,
                     sign={"left": [1, 1], "right": [1, 1]},
                     features=[{"key": "action", "hand_block": {"left": [0, 2], "right": [2, 4]}, "joint_index": order},
                               {"key": "observation.state", "hand_block": {"left": [0, 2], "right": [2, 4]}, "joint_index": order}])
    assert spec.indices("observation.state", "right").tolist() == [3, 2]
    cols = HandColumns(spec, spec.layout("b", None), {"state": "observation.state", "action": "action"},
                       info(action=[-1], **{"observation.state": [-1]}))
    t = pa.table({"action": [[1.0, 2, 3, 4]], "observation.state": [[1.0, 2, 3, 4]]})
    np.testing.assert_allclose(cols.read(t, "state", 1), [[1, 2, 4, 3]])
    ragged = pa.table({"action": [[1.0, 2, 3, 4], [1.0, 2, 3, 4, 5]], "observation.state": [[1.0, 2, 3, 4]] * 2})
    with pytest.raises(DataContractError, match="different widths"):
        cols.read(ragged, "action", 2)


def test_a_spec_without_coverage_belongs_to_its_source(tmp_path):
    free = make_spec(tmp_path, "free_v1", slots=["index_MCP_FE"], vec={"left": [0], "right": [1]},
                     sign={"left": [1], "right": [1]},
                     features=[{"key": "action", "hand_block": {"left": [0, 1], "right": [1, 2]}}])
    covered = make_spec(tmp_path, "covered_v1", slots=["index_MCP_FE"], vec={"left": [0], "right": [1]},
                        sign={"left": [1], "right": [1]}, dataset={"bucket_name_prefixes": ["toy_"]},
                        features=[{"key": "action", "hand_block": {"left": [0, 1], "right": [1, 2]}}])
    assert not free.coverage_declared and select_hand_slot_spec([free], "anything") is free
    assert select_hand_slot_spec([covered], "other") is None and select_hand_slot_spec([covered], "toy_a") is covered
    with pytest.raises(DataContractError, match="only one configured"):
        select_hand_slot_spec([free, covered], "toy_a")
