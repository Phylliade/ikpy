"""The inverse kinematics warn when the solution misses the target, and explain what to do"""
import warnings

import numpy as np
import pytest

import ikpy
from ikpy.chain import Chain
from ikpy.joint import Joint


@pytest.fixture
def arm():
    """A planar 2R arm of reach 1.8"""
    return Chain([
        Joint.origin(),
        Joint("shoulder", [0, 0, 0], rotation=[0, 0, 1], bounds=(-3, 3)),
        Joint("elbow", [1, 0, 0], rotation=[0, 0, 1], bounds=(-3, 3)),
        Joint("tip", [0.8, 0, 0], joint_type="fixed"),
    ])


def test_out_of_reach_target_warns(arm):
    with pytest.warns(ikpy.IKConvergenceWarning, match=r"position error 3\.2 m .*out of reach.*initial_position=") as record:
        solution = arm.inverse_kinematics([5, 0, 0])
    np.testing.assert_allclose(arm.forward_kinematics(solution)[:3, 3], [1.8, 0, 0], atol=1e-6)
    # Attributed to the caller, not to ikpy
    assert record[0].filename == __file__


def test_reached_target_does_not_warn(arm):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ikpy.IKConvergenceWarning)
        arm.inverse_kinematics([1.2, 0.6, 0], initial_position=[0, 0.3, 0.5, 0])


def test_tolerances(arm):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ikpy.IKConvergenceWarning)
        arm.inverse_kinematics([5, 0, 0], max_position_error=None)
        arm.inverse_kinematics([2, 0, 0], max_position_error=0.5)
    with pytest.warns(ikpy.IKConvergenceWarning, match="tolerance 0.1 m"):
        arm.inverse_kinematics([2, 0, 0], max_position_error=0.1)


@pytest.mark.parametrize("unchecked, reported, left_out", [("max_position_error", "orientation error", "position error"),
                                                           ("max_orientation_error", "position error", "orientation error")])
def test_an_unchecked_tolerance_is_left_out_of_the_message(arm, unchecked, reported, left_out):
    # Out of reach, and the Z axis of a planar arm cannot be flipped: both errors are above the default tolerances
    position, orientation = [5, 0, 0], np.diag([1, -1, -1])
    with pytest.warns(ikpy.IKConvergenceWarning) as record:
        arm.inverse_kinematics(position, orientation, "all", **{unchecked: None})
        arm.inverse_kinematics_trajectory([position], [orientation], "all", **{unchecked: None})
    messages = [str(w.message) for w in record if issubclass(w.category, ikpy.IKConvergenceWarning)]
    assert len(messages) == 2
    for message in messages:
        assert reported in message and left_out not in message


def test_orientation_error_is_an_angle(arm):
    target = np.eye(4)
    target[:3, 3] = [1.2, 0.6, 0]
    target[:3, 0] = [0, 0, 1]  # the X axis of a planar arm stays in the plane
    with pytest.warns(ikpy.IKConvergenceWarning, match=r"orientation error 1\.57 rad"):
        arm.inverse_kinematics_frame(target, orientation_mode="X", no_position=True)


def test_can_be_an_error(arm):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ikpy.IKConvergenceWarning)
        with pytest.raises(ikpy.IKConvergenceWarning):
            arm.inverse_kinematics([5, 0, 0])


def test_multi_start_warns_once_on_its_best_solution(arm):
    with pytest.warns(ikpy.IKConvergenceWarning) as record:
        arm.inverse_kinematics([5, 0, 0], initial_position=6)
    assert len([w for w in record if issubclass(w.category, ikpy.IKConvergenceWarning)]) == 1


def test_trajectory_warns_once(arm):
    positions = [[1.2, 0.6, 0], [3, 0, 0], [4, 0, 0], [1.0, 1.0, 0]]
    with pytest.warns(ikpy.IKConvergenceWarning, match=r"2 of the 4 steps .*steps \[1, 2\].*worst one is step 2") as record:
        arm.inverse_kinematics_trajectory(positions, initial_position=[0, 0.3, 0.5, 0])
    assert len([w for w in record if issubclass(w.category, ikpy.IKConvergenceWarning)]) == 1
