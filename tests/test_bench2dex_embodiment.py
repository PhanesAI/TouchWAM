"""Bench2Dex robot layouts: derived from URDF + active map + camera mounts, never hand-written."""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from touchwam.data.bench2dex_embodiment import (
    SHARPA, SHARPA_UNIFY_MAP, convert_rows, derive_embodiment, finger_region, sanitized_urdf_text, tactile_layout,
)

ARM = """
  <joint name="{p}j1" type="revolute"><parent link="base"/><child link="{p}l1"/>
    <origin xyz="0 {y} 0.5"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
  <joint name="{p}j2" type="revolute"><parent link="{p}l1"/><child link="{p}l2"/>
    <origin xyz="0 0 0.3"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="{p}j3" type="revolute"><parent link="{p}l2"/><child link="{p}wrist"/>
    <origin xyz="0.3 0 0"/><axis xyz="1 0 0"/><limit lower="-3" upper="3"/></joint>
  <joint name="{p}mount" type="fixed"><parent link="{p}wrist"/><child link="{p}palm"/><origin xyz="0.05 0 0"/></joint>
  <joint name="{p}f1" type="revolute"><parent link="{p}palm"/><child link="{p}f1l"/>
    <axis xyz="0 1 0"/><limit lower="0" upper="1.5"/></joint>
  <joint name="{p}f2.0" type="revolute"><parent link="{p}palm"/><child link="{p}f2l"/>
    <axis xyz="0 1 0"/><limit lower="0" upper="1.5"/></joint>
  <joint name="{p}f3" type="revolute"><parent link="{p}f2l"/><child link="{p}f3l"/>
    <axis xyz="0 1 0"/><limit lower="0" upper="1.5"/><mimic joint="{p}f2.0" multiplier="1.0"/></joint>
  <joint name="tip_joint" type="fixed"><parent link="{p}f1l"/><child link="tip"/></joint>
"""


@pytest.fixture
def robot(tmp_path):
    links = ["base", "tip"] + [f"{p}{n}" for p in ("left_", "right_") for n in ("l1", "l2", "wrist", "palm", "f1l", "f2l", "f3l")]
    text = "<robot name='toy'>" + "".join(f"<link name='{n}'/>" for n in links)
    text += ARM.format(p="left_", y=0.3) + ARM.format(p="right_", y=-0.3) + "</robot>"
    raw = tmp_path / "raw.urdf"
    raw.write_text(text)
    sanitize = {f"{p}f2.0": f"{p}f2_0" for p in ("left_", "right_")}
    removed = []
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(sanitized_urdf_text(raw, sanitize, removed))
    active = [f"{p}{n}" for p in ("left_", "right_") for n in ("j1", "j2", "j3", "f1", "f2_0")]
    amap = {"robots": {"toy": {"active_joint_names": active}}}
    return urdf, amap, removed


def test_site_names_of_every_bench2dex_hand_map_to_fingertips():
    cases = {
        "right_thumb_elastomer": "right.thumb.tip", "left_little_pad": "left.pinky.tip",
        "right_FFJ1": "right.index.tip", "left_LFJ1": "left.pinky.tip", "right_THJ1": "right.thumb.tip",
        "right_MFJ1": "right.middle.tip", "left_RFJ1": "left.ring.tip",
        "right_Thumb_Flexion": "right.thumb.tip", "left_Index_Finger_Distal": "left.index.tip",
        "right_Ring_Finger": "right.ring.tip", "left_Pinky": "left.pinky.tip",
        "right_index_q2": "right.index.tip", "left_middle_J4": "left.middle.tip", "right_ring_3": "right.ring.tip",
    }
    for site, region in cases.items():
        assert finger_region(site) == region
    with pytest.raises(ValueError):
        finger_region("palm_center")


def test_tactile_layout_uses_canonical_order_and_rejects_duplicates():
    sites, regions = tactile_layout(["left_index_2", "right_thumb_2", "right_index_2", "left_thumb_2"])
    assert regions == ["right.thumb.tip", "right.index.tip", "left.thumb.tip", "left.index.tip"]
    assert sites == ["right_thumb_2", "right_index_2", "left_thumb_2", "left_index_2"]
    with pytest.raises(ValueError, match="Two tacmap sites"):
        tactile_layout(["right_FFJ1", "right_index_pad"])


def test_derived_layout_front_aligns_hands_and_drops_ambiguous_leaf_frames(robot):
    urdf, amap, removed = robot
    assert {r["child"] for r in removed} == {"tip"}
    spec = derive_embodiment("toy", urdf, amap, {"left": "left_wrist", "right": "right_wrist"},
                             ["right_thumb_2", "left_thumb_2"])
    assert spec["root_link"] == "base"
    assert spec["sides"]["left"] == dict(wrist_camera_link="left_wrist", end_link="left_palm",
                                         arm_joints=["left_j1", "left_j2", "left_j3"], hand_joints=["left_f1", "left_f2_0"])
    assert spec["hand_dofs"] == [2, 2] and spec["raw_dim"] == 22
    assert spec["unify_action_map"] == ["0-8", "10-11", "34-42", "44-45"]
    assert spec["rot6d_raw_dims"] == [3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19]
    assert "left_f3" not in spec["joint_limits"]  # mimic joints stay with the simulator


def test_label_rows_and_bounded_ik_round_trip(robot):
    from benchmarks.bench2dex.policy import DexKinematics
    from touchwam.kinematics import URDFKinematics

    urdf, amap, _ = robot
    spec = derive_embodiment("toy", urdf, amap, {"left": "left_wrist", "right": "right_wrist"}, ["right_thumb_2"])
    active = amap["robots"]["toy"]["active_joint_names"]
    q = np.array([[0.2, 0.4, -0.3, 0.7, 0.2, -0.1, 0.5, 0.25, 1.1, 0.9]])
    raw = convert_rows(q, active, URDFKinematics(urdf, "base"), spec)
    assert raw.shape == (1, 22)
    np.testing.assert_allclose(raw[0, [9, 10, 20, 21]], [0.7, 0.2, 1.1, 0.9], atol=1e-6)
    amap_path = urdf.parent / "active.yml"
    amap_path.write_text(yaml.safe_dump(amap))
    kin = DexKinematics(urdf, amap_path, embodiment=spec)
    np.testing.assert_allclose(kin.state(q[0], active), raw[0], atol=1e-6)
    seed = q[0] + np.r_[0.05, -0.05, 0.05, 0, 0, -0.05, 0.05, 0.05, 0, 0]
    target = kin.joint_action(raw[0].astype(np.float64), seed, active)
    assert all(d["accepted"] for d in kin.last_diagnostics)
    np.testing.assert_allclose(kin.state(target, active), raw[0], atol=2e-3)
    with pytest.raises(ValueError, match="raw22"):
        kin.joint_action(np.zeros(58), seed, active)


def test_eight_fingertip_history_round_trips_with_named_regions():
    pytest.importorskip("cv2")
    from touchwam.tactile.bench2dex_online import NativeHistory, unpack_observation

    sites, regions = tactile_layout([f"{s}_{f}_3" for s in ("right", "left") for f in ("thumb", "index", "middle", "ring")])
    contract = dict(
        schema="tactile_regions_v1", model_version="touchwam_regions_v1", codec="tactile_intensity_v1",
        history=4, fps=20, future_stride=4, future_frames=8, map_size=32,
        prediction="latent", future_clock="dataset",
        region_names=list(reversed(regions)) + ["right.palm"], sensor_names=["bench2dex_sim"],
        observation_encoder=dict(kind="unified_tactile_v1", sensors=[dict(name="SharpaWave")]))
    history = NativeHistory(contract, sites=sites, regions=regions)
    packet, valid, _ = history.append(0.0, dict(tacmap={s: np.full((240, 240), 255, np.uint8) for s in sites}))
    assert valid.shape == (4, 8) and packet["region_names"] == regions
    fields = unpack_observation(packet, contract)
    assert fields["tactile_maps"].shape == (4, 8, 1, 32, 32)
    assert fields["tactile_region_ids"].tolist() == [7 - i for i in range(8)]


@pytest.mark.skipif(not os.environ.get("BENCH2DEX_ASSETS"), reason="BENCH2DEX_ASSETS is required")
def test_sharpa_derivation_reproduces_the_three_task_release():
    from touchwam.data import bench2dex_eef as b2d_eef
    from touchwam.tactile.bench2dex_online import REGIONS, SITES

    assets = Path(os.environ["BENCH2DEX_ASSETS"])
    amap = yaml.safe_load((assets / "active_dof_maps.yml").read_text())
    spec = derive_embodiment(SHARPA, assets / "robot.urdf", amap, {"left": "link_7", "right": "multi_link_7"},
                             list(reversed(SITES)))
    assert spec["unify_action_map"] == SHARPA_UNIFY_MAP == b2d_eef.UNIFY_MAP
    assert spec["rot6d_raw_dims"] == b2d_eef.ROT_DIMS and spec["root_link"] == b2d_eef.ROOT
    assert (spec["sides"]["left"]["end_link"], spec["sides"]["right"]["end_link"]) == b2d_eef.END_LINKS
    assert spec["tacmap_sites"] == SITES and spec["tactile_regions"] == REGIONS


def test_export_takes_robot_layout_and_single_task_prompt_from_the_release(tmp_path):
    import json

    from benchmarks.bench2dex.export import data_layout, task_prompts

    (tmp_path / "prepared").mkdir()
    task = "64_sports_ball_cup_sort"
    embodiment = dict(robot_key="multi_panda_with_allegro", unify_action_map=["0-8", "10-18", "34-42", "44-52"])
    norm = dict(mean=[-0.99] * 3, std=[0.07] * 3, pre_scale=2, pre_bias=-1)
    data = dict(robot_key=embodiment["robot_key"], embodiment=embodiment, unify_action_map=embodiment["unify_action_map"],
                site_names=["right_thumb_3"], region_names=["right.thumb.tip"], normalization_file="normalization.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(data))
    (tmp_path / "normalization.json").write_text(json.dumps(dict(model_normalization=norm)))
    (tmp_path / "prepared/manifest.json").write_text(json.dumps(dict(episodes=[
        dict(task_name=task, prompt="Place the balls."), dict(task_name=task, prompt="Place the balls.")])))
    cfg = dict(dataloader=dict(unify_action_map=embodiment["unify_action_map"], unify_state_map=embodiment["unify_action_map"]))
    layout = data_layout(manifest, data, cfg)
    assert layout["robot_key"] == "multi_panda_with_allegro" and layout["tactile_normalization"] == norm
    assert layout["tactile_regions"] == ["right.thumb.tip"] and layout["embodiment"] == embodiment
    assert task_prompts(tmp_path / "prepared", task) == {task: "Place the balls."}
    with pytest.raises(ValueError, match="unify_action_map"):
        data_layout(manifest, data, dict(dataloader=dict(unify_action_map=SHARPA_UNIFY_MAP)))


def test_single_sharpa_task_export_and_embodiment_gate():
    from benchmarks.bench2dex.runtime import TASKS, export_tasks

    one = {TASKS[0]: "prompt"}
    assert export_tasks(dict(task_prompts=one, robot_key="multi_iiwa7_with_sharpa")) == (TASKS[0],)
    with pytest.raises(ValueError, match="Sharpa tasks"):
        export_tasks(dict(task_prompts={"64_sports_ball_cup_sort": "p"}, robot_key="multi_panda_with_allegro"))
