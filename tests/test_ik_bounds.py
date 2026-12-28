import numpy as np
import pytest

# ikpy imports
from ikpy import chain
from ikpy import inverse_kinematics as ik
from ikpy.joint import Joint

XY_TABLE_ARM = "../resources/prismatic/xy_table_arm.urdf"


def test_strictly_inside_bounds():
    bounds = np.array([[-np.inf, np.inf], [0, 3], [0, 3], [-1.25, 1.25], [0, 0.001]])
    x0 = ik.strictly_inside_bounds([0, 0, 3, 0, 0], bounds)
    np.testing.assert_allclose(x0, [0, 1e-3, 3 - 1e-3, 0, 0.00025])
    # Inside the bounds, by more than the margin: untouched
    np.testing.assert_array_equal(ik.strictly_inside_bounds([5, 1, 2, -1, 0.0005], bounds), [5, 1, 2, -1, 0.0005])


def test_outside_initial_position_is_clipped_with_a_warning():
    bounds = np.array([[0, 3], [-1.25, 1.25]])
    with pytest.warns(UserWarning, match="outside the bounds of the joints \\[0, 1\\]"):
        x0 = ik.strictly_inside_bounds([-2, 7], bounds)
    np.testing.assert_allclose(x0, [1e-3, 1.25 - 1e-3])


@pytest.mark.parametrize("optimizer", ["least_squares", "scalar"])
def test_ik_from_the_default_position_with_a_joint_on_its_lower_bound(optimizer):
    """Issue #142: an XY table (prismatic joints with lower="0") carrying a two-link arm. Starting from the default
    initial position, every joint at zero, the optimizer used to stop immediately on the starting point"""
    my_chain = chain.Chain.from_urdf_file(XY_TABLE_ARM, tip_offset=[0, 0, 0.5])
    for target in ([1, 1.5, 1.5], [0.5, 0.5, 1.1], [2.5, 0.2, 0.9]):
        joints = my_chain.inverse_kinematics(target, optimizer=optimizer)
        np.testing.assert_allclose(my_chain.forward_kinematics(joints)[:3, 3], target, atol=1e-4)
        lower, upper = np.array([link.bounds for link in my_chain.joints]).T
        assert np.all(joints >= lower) and np.all(joints <= upper)


def test_ik_with_an_initial_position_outside_the_bounds():
    my_chain = chain.Chain.from_urdf_file(XY_TABLE_ARM, tip_offset=[0, 0, 0.5])
    target = [1, 1.5, 1.5]
    with pytest.warns(UserWarning, match="outside the bounds"):
        joints = my_chain.inverse_kinematics(target, initial_position=[0, -1, 5, 0, 0, 0, 0])
    np.testing.assert_allclose(my_chain.forward_kinematics(joints)[:3, 3], target, atol=1e-4)


def test_active_joint_with_equal_bounds_is_refused():
    """An active joint whose lower and upper bounds are equal should be held in joints_mask instead"""
    joints = [
        Joint(name="j1", origin_translation=[0, 0, 0.2], rotation=[0, 0, 1], bounds=(0.7, 0.7)),
        Joint(name="j2", origin_translation=[0.3, 0, 0], rotation=[0, 1, 0], bounds=(-3, 3)),
        Joint(name="tip", origin_translation=[0.2, 0, 0], joint_type="fixed"),
    ]
    # Default mask
    with pytest.raises(ValueError, match=r"j1 \(0\.7\).*joints_mask"):
        chain.Chain(joints)
    # Explicit mask with True on the equal-bounds joint
    with pytest.raises(ValueError, match=r"j1 \(0\.7\).*joints_mask"):
        chain.Chain(joints, joints_mask=[True, True, 0])
    # Held in joints_mask: works cleanly
    held = chain.Chain(joints, joints_mask=[0.7, True, 0])
    target = held.forward_kinematics([0.7, 0.2, 0])
    for optimizer in ("least_squares", "scalar"):
        sol = held.inverse_kinematics_frame(target, optimizer=optimizer)
        assert sol[0] == 0.7
        np.testing.assert_allclose(held.forward_kinematics(sol), target, atol=1e-4)
    # Equal bounds set after chain creation: refused by inverse_kinematics before calling the optimizer
    mutable = chain.Chain([
        Joint(name="j1", origin_translation=[0, 0, 0.2], rotation=[0, 0, 1], bounds=(-3, 3)),
        Joint(name="j2", origin_translation=[0.3, 0, 0], rotation=[0, 1, 0], bounds=(-3, 3)),
        Joint(name="tip", origin_translation=[0.2, 0, 0], joint_type="fixed"),
    ])
    mutable.joints[0].bounds = (0.7, 0.7)
    for optimizer in ("least_squares", "scalar"):
        with pytest.raises(ValueError, match=r"j1 \(0\.7\).*joints_mask"):
            mutable.inverse_kinematics_frame(target, optimizer=optimizer)
