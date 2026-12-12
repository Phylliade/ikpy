import numpy as np
import pytest

from ikpy.chain import Chain
from ikpy.link import OriginLink, URDFLink


@pytest.fixture
def arm():
    """One revolute joint around z, with a 1 m link: the tip reaches the unit circle"""
    links = [
        OriginLink(),
        URDFLink("joint", [0, 0, 0], [0, 0, 0], rotation=[0, 0, 1]),
        URDFLink("tip", [1, 0, 0], [0, 0, 0], joint_type="fixed"),
    ]
    return Chain(links, active_links_mask=[0, True, 0])


@pytest.mark.parametrize("optimizer", ["least_squares", "scalar"])
@pytest.mark.parametrize("angle", [1.0, 2.0, -1.0])
def test_joint_motion_weight_pulls_towards_the_initial_position(arm, optimizer, angle):
    """The weight trades accuracy for staying close to the initial position: the solution lies between
    the initial position and the exact one, and gets closer to the initial position as the coefficient grows"""
    target = [np.cos(angle), np.sin(angle), 0]
    solutions = [arm.inverse_kinematics(target, initial_position=[False, 0, False], optimizer=optimizer, joint_motion_weight=coefficient)[1]
                 for coefficient in [None, 0.1, 0.3, 1.0]]
    np.testing.assert_allclose(solutions[0], angle, atol=1e-4)
    # Distance from the initial position along the direction of the exact solution
    progress = np.sign(angle) * np.array(solutions)
    assert np.all(progress >= -1e-6)
    assert np.all(np.diff(progress) < 0)


def _target(angle):
    return [np.cos(angle), np.sin(angle), 0]


def test_regularization_parameter_is_a_deprecated_name(arm):
    expected = arm.inverse_kinematics(_target(2.0), initial_position=[False, 0, False], joint_motion_weight=0.3)
    with pytest.warns(DeprecationWarning, match="joint_motion_weight"):
        deprecated = arm.inverse_kinematics(_target(2.0), initial_position=[False, 0, False], regularization_parameter=0.3)
    np.testing.assert_allclose(deprecated, expected)


def test_regularization_parameter_warns_once_per_trajectory(arm):
    with pytest.warns(DeprecationWarning) as record:
        arm.inverse_kinematics_trajectory(target_positions=[_target(a) for a in [0.1, 0.2, 0.3]], initial_position=[False, 0, False], regularization_parameter=0.1)
    assert len([w for w in record if issubclass(w.category, DeprecationWarning)]) == 1


def test_both_names_are_refused(arm):
    with pytest.raises(ValueError, match="joint_motion_weight only"):
        arm.inverse_kinematics(_target(2.0), joint_motion_weight=0.1, regularization_parameter=0.1)


def test_refused_with_several_starting_points(arm):
    """Each starting point would pull its solution towards itself, not towards the current pose"""
    with pytest.raises(ValueError, match="several starting points"):
        arm.inverse_kinematics(_target(2.0), initial_position=5, joint_motion_weight=0.1)
    with pytest.raises(ValueError, match="several starting points"):
        arm.inverse_kinematics(_target(2.0), initial_position=[[False, 0, False], [False, 1, False]], joint_motion_weight=0.1)
    # A single starting point given as a list of one is fine
    arm.inverse_kinematics(_target(2.0), initial_position=[[False, 0, False]], joint_motion_weight=0.1)


def test_trajectory_pulls_the_first_step_towards_the_initial_position(arm):
    trajectory = arm.inverse_kinematics_trajectory(target_positions=[_target(2.0)], initial_position=[False, 0, False], joint_motion_weight=1.0)
    assert 0 < trajectory[0, 1] < 1.5


def test_trajectory_multi_start_leaves_the_first_step_free(arm):
    """The multi-start of the first step picks the branch without weight, the next steps are pulled"""
    starts = [[False, 0, False], [False, 2.5, False]]
    trajectory = arm.inverse_kinematics_trajectory(target_positions=[_target(2.0), _target(2.5)], initial_position=starts, joint_motion_weight=1.0)
    np.testing.assert_allclose(trajectory[0, 1], 2.0, atol=1e-4)
    assert 2.0 < trajectory[1, 1] < 2.5
