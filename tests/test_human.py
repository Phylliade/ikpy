import os

import numpy as np
import pytest

# IKPy imports
from ikpy.chain import Chain


@pytest.fixture
def human_right_arm(resources_path):
    return Chain.from_urdf_file(
        os.path.join(resources_path, "human/human.urdf"),
        base="TorsoLink",
        tip="RHandLink",
        name="human_right_arm",
    )


def test_human_right_arm_structure(human_right_arm):
    """The right arm has a 3-DoF shoulder, the elbow, the forearm rotation and a 2-DoF wrist; the elbow link is fixed"""
    assert [link.name for link in human_right_arm.joints] == [
        "Base link", "RArm_0", "RArm_1", "RArm_2", "RElbow", "RForearm_0", "RForearm_1", "RWrist_0", "RWrist_1"
    ]
    assert sum(human_right_arm.active_joints_mask) == 7
    assert not human_right_arm.active_joints_mask[4]
    # Joint limits are read from the URDF
    assert human_right_arm.joints[5].bounds == (0.0, 2.5)


def test_human_right_arm_fk(human_right_arm):
    """In the zero (T-pose) configuration the arm is stretched along -y; the hand is at the sum of the joint origins"""
    frame = human_right_arm.forward_kinematics(np.zeros(len(human_right_arm.joints)))
    np.testing.assert_allclose(frame[:3, 3], [-0.06, -0.69, 0.34], atol=1e-9)
    np.testing.assert_allclose(frame[:3, :3], np.eye(3), atol=1e-9)


def test_human_right_arm_ik(human_right_arm):
    """IK reaches a target produced by FK from a configuration within the joint limits"""
    joints = np.zeros(len(human_right_arm.joints))
    joints[human_right_arm.active_joints_mask] = [0.3, 0.2, 0.5, 1.0, 0.2, 0.3, 0.1]
    target = human_right_arm.forward_kinematics(joints)[:3, 3]

    ik = human_right_arm.inverse_kinematics(target)

    error = np.linalg.norm(human_right_arm.forward_kinematics(ik)[:3, 3] - target)
    assert error < 1e-4
    for link, angle in zip(human_right_arm.joints, ik):
        lower, upper = link.bounds
        assert lower - 1e-6 <= angle <= upper + 1e-6
