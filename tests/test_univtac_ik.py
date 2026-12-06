"""CPU regression checks for the historical TouchWAM control contract."""

from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from benchmarks.univtac import policy as eval_policy
from benchmarks.univtac.policy import FrankaInverseKinematics, InverseKinematicsError, Policy, rotation_from_6d
from touchwam.data.utils.franka_kinematics import FrankaKinematics
from tests.test_univtac_kinematics import panda_urdf


@pytest.fixture
def kinematics(panda_urdf):
    tree = ET.parse(panda_urdf)
    limits = [(-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -.0698),
              (-2.8973, 2.8973), (-.0175, 3.7525), (-2.8973, 2.8973)]
    for joint, (lower, upper) in zip(tree.getroot().findall("joint"), limits):
        ET.SubElement(joint, "limit", lower=str(lower), upper=str(upper))
    tree.write(panda_urdf)
    return FrankaKinematics(panda_urdf)


@pytest.fixture
def joint8():
    return np.array([.1, .3, -.1, -1.5, .1, 1.8, .7, .02], dtype=np.float64)


def test_nearby_pose_roundtrip_stays_within_measured_joint_step(kinematics, joint8):
    solver = FrankaInverseKinematics(kinematics)
    desired = joint8 + [.1, -.05, .04, -.08, .05, .08, -.06, -.007]
    target = kinematics.to_eef10(desired)
    result = solver.solve(target, joint8)
    np.testing.assert_allclose(kinematics.to_eef10(result)[:9], target[:9], atol=5e-5)
    assert np.max(np.abs(result[:7] - joint8[:7])) <= .35 + 1e-7
    assert np.all(result[:7] >= solver.lower) and np.all(result[:7] <= solver.upper)
    assert result[7] == pytest.approx(desired[7], abs=1e-7)


def test_locally_unreachable_pose_is_rejected_even_inside_global_workspace(kinematics, joint8):
    desired = joint8.copy()
    desired[0] += .25
    target = kinematics.to_eef10(desired)
    # This pose is globally reachable, but cannot be reached under this step bound.
    FrankaInverseKinematics(kinematics).solve(target, joint8)
    solver = FrankaInverseKinematics(kinematics, max_joint_step=.001)
    with pytest.raises(InverseKinematicsError, match="max_joint_step"):
        solver.solve(target, joint8)
    assert solver._previous is None


def test_warm_start_uses_accepted_solution_and_policy_reset_clears_it(kinematics, joint8, monkeypatch):
    starts = []
    original = eval_policy.least_squares

    def record_start(fun, initial, **kwargs):
        starts.append(np.array(initial, copy=True))
        return original(fun, initial, **kwargs)

    monkeypatch.setattr(eval_policy, "least_squares", record_start)
    solver = FrankaInverseKinematics(kinematics)
    desired = joint8 + [.03, -.02, .01, -.02, .02, .02, -.01, 0]
    target = kinematics.to_eef10(desired)
    solver.solve(target, joint8)
    previous = solver._previous.copy()
    solver.solve(target, joint8)
    np.testing.assert_array_equal(starts[0], joint8[:7])
    np.testing.assert_array_equal(starts[1], previous)
    assert not np.allclose(previous, joint8[:7])

    resets = []
    policy = Policy.__new__(Policy)
    policy.ik = solver
    policy.adapter = SimpleNamespace(reset=lambda: resets.append("adapter"))
    policy.model = SimpleNamespace(reset=lambda: resets.append("model"))
    policy.reset()
    assert resets == ["adapter", "model"] and solver._previous is None
    solver.solve(target, joint8)
    np.testing.assert_array_equal(starts[2], joint8[:7])


def test_measured_joint_state_outside_urdf_is_rejected(kinematics, joint8):
    solver = FrankaInverseKinematics(kinematics)
    target = kinematics.to_eef10(joint8)
    measured = joint8.copy()
    measured[0] = solver.upper[0] + .002
    with pytest.raises(InverseKinematicsError, match="Observed arm state"):
        solver.solve(target, measured)


@pytest.mark.parametrize("action_gripper,expected", [(-2, .01), (0, .02), (2, .03)])
def test_gripper_keeps_checkpoint_physical_range(kinematics, joint8, action_gripper, expected):
    custom = FrankaKinematics(kinematics.urdf_path, gripper_closed=.01, gripper_open=.03)
    target = custom.to_eef10(joint8)
    target[9] = action_gripper
    result = FrankaInverseKinematics(custom).solve(target, joint8)
    assert result[7] == pytest.approx(expected, abs=1e-7)


def test_nearly_parallel_rotation_columns_use_relative_threshold():
    with pytest.raises(ValueError, match="parallel"):
        rotation_from_6d([1, 0, 0, 1e4, .01, 0])
    with pytest.raises(ValueError, match="zero-length"):
        rotation_from_6d([1, 0, 0, 0, 0, 0])
