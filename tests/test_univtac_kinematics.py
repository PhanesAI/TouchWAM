"""Geometry and source-contract checks for UniVTAC's Franka conversion."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from touchwam.data.utils.franka_kinematics import ARM_JOINT_NAMES, FrankaKinematics


@pytest.fixture
def panda_urdf(tmp_path: Path) -> Path:
    origins = (
        ("0 0 0", "0 0 0.333"),
        ("-1.57079632679 0 0", "0 0 0"),
        ("1.57079632679 0 0", "0 -0.316 0"),
        ("1.57079632679 0 0", "0.0825 0 0"),
        ("-1.57079632679 0 0", "-0.0825 0.384 0"),
        ("1.57079632679 0 0", "0 0 0"),
        ("1.57079632679 0 0", "0.088 0 0"),
    )
    joints = []
    for index, (angles, position) in enumerate(origins, start=1):
        joints.append(
            f'<joint name="panda_joint{index}" type="revolute">'
            f'<parent link="panda_link{index - 1}"/><child link="panda_link{index}"/>'
            f'<origin rpy="{angles}" xyz="{position}"/><axis xyz="0 0 1"/></joint>'
        )
    joints.extend(
        (
            '<joint name="panda_joint8" type="fixed"><parent link="panda_link7"/>'
            '<child link="panda_link8"/><origin xyz="0 0 0.107"/></joint>',
            '<joint name="panda_hand_joint" type="fixed"><parent link="panda_link8"/>'
            '<child link="panda_hand"/><origin rpy="0 0 -0.785398163397"/></joint>',
        )
    )
    path = tmp_path / "panda.urdf"
    path.write_text('<robot name="panda">' + "".join(joints) + "</robot>", encoding="utf-8")
    return path


def test_zero_pose_includes_fixed_hand_transform(panda_urdf):
    result = FrankaKinematics(panda_urdf).to_eef10(np.zeros(8))
    diagonal = np.sqrt(0.5)
    expected = [0.088, 0.0, 0.926, diagonal, diagonal, 0.0, diagonal, -diagonal, 0.0, -1.0]
    np.testing.assert_allclose(result, expected, atol=1e-7)
    assert result.dtype == np.float32


def test_first_joint_rotates_position_and_basis_about_robot_base(panda_urdf):
    values = np.zeros((2, 8))
    values[1, 0] = np.pi / 2
    output = FrankaKinematics(panda_urdf).to_eef10(values)
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for start in (0, 3, 6):
        np.testing.assert_allclose(output[1, start : start + 3], rotation @ output[0, start : start + 3], atol=1e-7)


def test_joint_sample_is_fk_not_a_quaternion(panda_urdf):
    values = np.array(
        [
            -0.03697952255606651,
            0.2414623647928238,
            -0.010131092742085457,
            -2.0129497051239014,
            0.0015390896005555987,
            2.2425897121429443,
            0.7355824112892151,
            0.0062559605576097965,
        ]
    )
    expected = [
        0.5915715473470904,
        -0.02766981581429303,
        0.33350630732409603,
        0.9999276958616574,
        0.002015757780838872,
        -0.01185494704188814,
        0.0020234837653399446,
        -0.999997748113342,
        0.0006397512770134629,
        -0.6791815098661642,
    ]
    np.testing.assert_allclose(FrankaKinematics(panda_urdf).to_eef10(values), expected, atol=1e-7)


def test_gripper_limits_broadcast_and_rigid_hand(panda_urdf):
    values = np.zeros((2, 3, 8))
    values[..., 7] = [[-0.01, 0.0, 0.0195], [0.039, 0.05, 0.00975]]
    output = FrankaKinematics(panda_urdf).to_eef10(values)
    assert output.shape == (2, 3, 10)
    np.testing.assert_allclose(output[..., 9], [[-1.0, -1.0, 0.0], [1.0, 1.0, -0.5]])
    np.testing.assert_allclose(output[..., :9], np.broadcast_to(output[0, 0, :9], (2, 3, 9)))
    custom = FrankaKinematics(panda_urdf, gripper_closed=0.01, gripper_open=0.03)
    values = np.zeros((3, 8))
    values[:, 7] = [0.01, 0.02, 0.03]
    np.testing.assert_allclose(custom.to_eef10(values)[:, 9], [-1.0, 0.0, 1.0], atol=1e-7)


def test_empty_batch_retains_shape(panda_urdf):
    output = FrankaKinematics(panda_urdf).to_eef10(np.empty((2, 0, 8)))
    assert output.shape == (2, 0, 10)
    assert output.dtype == np.float32


@pytest.mark.parametrize("values", [0.0, np.zeros(7), np.zeros((2, 9)), np.full(8, np.nan), np.full(8, np.inf)])
def test_invalid_joint_values_fail(panda_urdf, values):
    with pytest.raises(ValueError):
        FrankaKinematics(panda_urdf).to_eef10(values)


@pytest.mark.parametrize("closed,opened", [(0.0, 0.0), (0.04, 0.0), (np.nan, 0.039), (0.0, np.inf)])
def test_invalid_gripper_limits_fail(panda_urdf, closed, opened):
    with pytest.raises(ValueError):
        FrankaKinematics(panda_urdf, gripper_closed=closed, gripper_open=opened)


def test_missing_endpoint_and_wrong_joint_order_fail(panda_urdf):
    with pytest.raises(ValueError, match="Cannot trace"):
        FrankaKinematics(panda_urdf, ee_link="missing_hand")
    changed = panda_urdf.read_text().replace('name="panda_joint3"', 'name="panda_joint99"')
    panda_urdf.write_text(changed)
    with pytest.raises(ValueError, match="Expected arm joint chain"):
        FrankaKinematics(panda_urdf)


@pytest.mark.parametrize("replacement", ['xyz="0 0 0"', 'xyz="nan 0 1"', 'xyz="0 1"'])
def test_invalid_joint_axes_fail(panda_urdf, replacement):
    changed = panda_urdf.read_text().replace('<axis xyz="0 0 1"/>', f"<axis {replacement}/>", 1)
    panda_urdf.write_text(changed)
    with pytest.raises(ValueError, match="axis"):
        FrankaKinematics(panda_urdf)


def test_metadata_records_geometry_and_physical_conventions(panda_urdf):
    metadata = FrankaKinematics(panda_urdf).metadata()
    assert metadata["urdf_sha256"] == hashlib.sha256(panda_urdf.read_bytes()).hexdigest()
    assert metadata["arm_joint_names"] == list(ARM_JOINT_NAMES)
    assert metadata["base_link"] == "panda_link0"
    assert metadata["ee_link"] == "panda_hand"
    assert metadata["gripper_open"] == 0.039
    assert metadata["gripper_closed"] == 0.0
    assert metadata["gripper_center_offset_applied"] is False
    assert json.loads(json.dumps(metadata)) == metadata
