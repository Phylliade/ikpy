"""Tests for the MJCF parser module."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest

# ikpy imports
from ikpy import chain
from ikpy.mjcf import MJCF
from ikpy.mjcf import utils as mjcf_utils
from ikpy.utils import plot


# Test fixtures
@pytest.fixture
def resources_path():
    return os.path.join(os.path.dirname(__file__), "../resources")


@pytest.fixture
def simple_arm_mjcf(resources_path):
    return os.path.join(resources_path, "mjcf/simple_arm.xml")


@pytest.fixture
def ur5e_mjcf(resources_path):
    return os.path.join(resources_path, "mjcf/ur5e_simplified.xml")


@pytest.fixture
def prismatic_mjcf(resources_path):
    return os.path.join(resources_path, "mjcf/prismatic_test.xml")


# ==================== Utils Tests ====================

def _rot(axis, angle):
    """Rotation matrix around a coordinate axis"""
    c, s = np.cos(angle), np.sin(angle)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


class TestMJCFUtils:
    """Test MJCF utility functions for rotation conversions."""

    def test_quat_to_rpy_identity(self):
        """Test quaternion to RPY for identity rotation."""
        quat = [1, 0, 0, 0]  # w, x, y, z - identity
        rpy = mjcf_utils.quat_to_rpy(quat)
        np.testing.assert_array_almost_equal(rpy, [0, 0, 0])

    def test_quat_to_rpy_rotation_z(self):
        """Test quaternion to RPY for 90 degree rotation around Z."""
        angle = np.pi / 2
        quat = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]  # 90 deg around Z
        rpy = mjcf_utils.quat_to_rpy(quat)
        # For rotation around Z, yaw should be pi/2
        np.testing.assert_almost_equal(rpy[2], np.pi / 2, decimal=5)

    def test_axisangle_to_rpy(self):
        """Test axis-angle to RPY conversion."""
        # 90 degree rotation around Z axis
        axis = [0, 0, 1]
        angle = np.pi / 2
        rpy = mjcf_utils.axisangle_to_rpy(axis, angle)
        np.testing.assert_almost_equal(rpy[2], np.pi / 2, decimal=5)

    def test_euler_to_rpy(self):
        """Test Euler angles to RPY conversion."""
        # Identity
        euler = [0, 0, 0]
        rpy = mjcf_utils.euler_to_rpy(euler, "xyz")
        np.testing.assert_array_almost_equal(rpy, [0, 0, 0])

    def test_euler_sequence_lowercase_is_intrinsic(self):
        """Lowercase letters rotate around the axes of the rotating frame"""
        a, b, c = 0.4, -0.7, 1.1
        np.testing.assert_allclose(
            mjcf_utils._euler_rotation_matrix([a, b, c], "xyz"), _rot("x", a) @ _rot("y", b) @ _rot("z", c), atol=1e-12)
        np.testing.assert_allclose(
            mjcf_utils._euler_rotation_matrix([a, b, c], "zyx"), _rot("z", a) @ _rot("y", b) @ _rot("x", c), atol=1e-12)

    def test_euler_sequence_uppercase_is_extrinsic(self):
        """Uppercase letters rotate around the axes of the fixed frame, as in the MuJoCo compiler"""
        a, b, c = 0.4, -0.7, 1.1
        np.testing.assert_allclose(
            mjcf_utils._euler_rotation_matrix([a, b, c], "XYZ"), _rot("z", c) @ _rot("y", b) @ _rot("x", a), atol=1e-12)
        np.testing.assert_allclose(
            mjcf_utils._euler_rotation_matrix([a, b, c], "ZYX"), _rot("x", c) @ _rot("y", b) @ _rot("z", a), atol=1e-12)
        # Fixed-axes XYZ and rotating-axes zyx with the angles reversed are the same rotation
        np.testing.assert_allclose(
            mjcf_utils._euler_rotation_matrix([a, b, c], "XYZ"), mjcf_utils._euler_rotation_matrix([c, b, a], "zyx"), atol=1e-12)

    def test_euler_sequence_mixed_case(self):
        """Each letter is applied in turn: after the frame, or before it for an uppercase letter"""
        a, b, c = 0.4, -0.7, 1.1
        np.testing.assert_allclose(
            mjcf_utils._euler_rotation_matrix([a, b, c], "xYz"), _rot("y", b) @ _rot("x", a) @ _rot("z", c), atol=1e-12)

    @pytest.mark.parametrize("sequence,quat", [
        # Quaternions of the body compiled by MuJoCo 4.1 for euler="30 40 50" in degrees
        ("XYZ", [0.860042173698, 0.080804688691, 0.402198493534, 0.303371774471]),
        ("xYz", [0.860042173698, 0.360042173698, 0.196628225529, 0.303371774471]),
    ])
    def test_euler_sequence_matches_mujoco(self, sequence, quat):
        rotation = mjcf_utils._euler_rotation_matrix(np.radians([30, 40, 50]), sequence)
        np.testing.assert_allclose(rotation, mjcf_utils.quat_to_rotation_matrix(quat), atol=1e-10)

    @pytest.mark.parametrize("sequence", ["xy", "xyzx", "xyw", ""])
    def test_invalid_euler_sequence(self, sequence):
        with pytest.raises(ValueError, match="Invalid Euler sequence"):
            mjcf_utils.euler_to_rpy([0.1, 0.2, 0.3], sequence)

    def test_xyaxes_to_rpy(self):
        """Test xyaxes to RPY conversion."""
        # Standard frame (no rotation)
        xyaxes = [1, 0, 0, 0, 1, 0]
        rpy = mjcf_utils.xyaxes_to_rpy(xyaxes)
        np.testing.assert_array_almost_equal(rpy, [0, 0, 0], decimal=5)

    def test_zaxis_to_rpy(self):
        """Test zaxis to RPY conversion."""
        # Z pointing up (no rotation)
        zaxis = [0, 0, 1]
        rpy = mjcf_utils.zaxis_to_rpy(zaxis)
        np.testing.assert_array_almost_equal(rpy, [0, 0, 0], decimal=5)

    def test_rotation_roundtrip(self):
        """Test that rotation matrix conversions are consistent."""
        # Create a rotation matrix from axis-angle
        axis = [1, 1, 1]
        axis = np.array(axis) / np.linalg.norm(axis)
        angle = np.pi / 4

        R = mjcf_utils.axisangle_to_rotation_matrix(axis, angle)
        rpy = mjcf_utils.rotation_matrix_to_rpy(R)

        # Convert RPY back to rotation matrix using numpy implementation
        from ikpy.utils.geometry import rpy_matrix
        R_back = rpy_matrix(*rpy)

        np.testing.assert_array_almost_equal(R, R_back, decimal=5)


# ==================== Parser Tests ====================

class TestMJCFParser:
    """Test MJCF parsing functionality."""

    def test_get_body_names(self, simple_arm_mjcf):
        """Test extracting body names from MJCF."""
        names = MJCF.get_body_names(simple_arm_mjcf)
        assert "base" in names
        assert "link1" in names
        assert "link2" in names
        assert "link3" in names

    def test_get_joint_names(self, simple_arm_mjcf):
        """Test extracting joint names from MJCF."""
        names = MJCF.get_joint_names(simple_arm_mjcf)
        assert "joint1" in names
        assert "joint2" in names
        assert "joint3" in names

    def test_get_mjcf_parameters_simple(self, simple_arm_mjcf):
        """Test parsing simple arm MJCF."""
        links = MJCF.get_mjcf_parameters(simple_arm_mjcf, base="base")
        # Should have: base (fixed), link1 with joint1, link2 with joint2, link3 with joint3
        assert len(links) >= 3  # At least the 3 revolute joints

        # Check that joints are parsed correctly
        joint_names = [link.name for link in links]
        assert "joint1" in joint_names
        assert "joint2" in joint_names
        assert "joint3" in joint_names

    def test_get_mjcf_parameters_ur5e(self, ur5e_mjcf):
        """Test parsing UR5e MJCF."""
        links = MJCF.get_mjcf_parameters(ur5e_mjcf, base="base")
        # UR5e has 6 joints
        joint_names = [link.name for link in links if link.joint_type == "revolute"]
        assert len(joint_names) == 6

        expected_joints = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint"
        ]
        for joint in expected_joints:
            assert joint in joint_names, f"Joint {joint} not found"

    def test_ur5e_nested_default_classes(self, ur5e_mjcf):
        """Joints inherit axis and range through nested default classes, as in MuJoCo Menagerie's UR5e."""
        links = {link.name: link for link in MJCF.get_mjcf_parameters(ur5e_mjcf, base="base", tip="wrist_3_link")}
        z, y = [0, 0, 1], [0, 1, 0]
        expected = {
            "shoulder_pan_joint": (z, 6.28319),
            "shoulder_lift_joint": (y, 6.28319),
            "elbow_joint": (y, 3.1415),
            "wrist_1_joint": (y, 6.28319),
            "wrist_2_joint": (z, 6.28319),
            "wrist_3_joint": (y, 6.28319),
        }
        for name, (axis, limit) in expected.items():
            np.testing.assert_array_equal(links[name].rotation, axis, err_msg=name)
            assert links[name].bounds == (-limit, limit), name

    def test_default_classes(self, tmp_path):
        """main class, inherited childclass, degree ranges from a class, limited flags, undefined classes."""
        mjcf_file = tmp_path / "default_classes.xml"
        mjcf_file.write_text("""
<mujoco model="default_classes">
  <default>
    <joint axis="1 0 0" range="-90 90"/>
    <default class="arm">
      <joint axis="0 1 0"/>
      <default class="slider">
        <joint type="slide" range="-0.5 0.5"/>
      </default>
      <default class="free_spin">
        <joint limited="false"/>
      </default>
    </default>
  </default>
  <worldbody>
    <body name="base">
      <joint name="main_joint"/>
      <body name="b1" childclass="arm">
        <body name="b2">
          <joint name="inherited_childclass" limited="auto"/>
          <body name="b3">
            <joint name="slide" class="slider"/>
            <body name="b4">
              <joint name="spin" class="free_spin"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
        links = {link.name: link for link in MJCF.get_mjcf_parameters(mjcf_file, base="b2", tip="b4")}
        np.testing.assert_array_equal(links["inherited_childclass"].rotation, [0, 1, 0])
        np.testing.assert_allclose(links["inherited_childclass"].bounds, (-np.pi / 2, np.pi / 2))
        assert links["slide"].joint_type == "prismatic"
        np.testing.assert_array_equal(links["slide"].translation, [0, 1, 0])
        assert links["slide"].bounds == (-0.5, 0.5)
        assert links["spin"].bounds == (-np.inf, np.inf)

        links = {link.name: link for link in MJCF.get_mjcf_parameters(mjcf_file, base="base", tip="b1")}
        np.testing.assert_array_equal(links["main_joint"].rotation, [1, 0, 0])

        mjcf_file.write_text(mjcf_file.read_text().replace('class="slider"/>', 'class="missing"/>'))
        with pytest.raises(ValueError, match="missing"):
            MJCF.get_mjcf_parameters(mjcf_file, base="b2", tip="b4")

    def test_prismatic_joint(self, prismatic_mjcf):
        """Test parsing prismatic joints."""
        links = MJCF.get_mjcf_parameters(prismatic_mjcf, base="base")

        # Find the prismatic joint
        prismatic_links = [link for link in links if link.joint_type == "prismatic"]
        assert len(prismatic_links) == 1
        assert prismatic_links[0].name == "slide_joint"

    def test_tip_offset(self, simple_arm_mjcf):
        """Test adding a tip offset."""
        last_vec = [0.1, 0, 0]
        links = MJCF.get_mjcf_parameters(
            simple_arm_mjcf,
            base="base",
            tip_offset=last_vec
        )
        # Last link should be the tip
        assert links[-1].name == "last_joint"
        np.testing.assert_array_equal(links[-1].origin_translation, last_vec)


# ==================== Chain Tests ====================

class TestMJCFChain:
    """Test Chain creation from MJCF files."""

    def test_chain_from_mjcf_explicit_path(self, tmp_path):
        """A tip below a non-first child selects that branch and keeps its transforms."""
        mjcf_file = tmp_path / "branched_arm.xml"
        mjcf_file.write_text("""
<mujoco model="branched_arm">
  <worldbody>
    <body name="base" pos="1 0 0">
      <body name="left_arm" pos="0 -2 0"/>
      <body name="right_arm" pos="0 2 0">
        <joint name="right_shoulder" type="hinge" axis="0 0 1"/>
        <geom type="sphere" size="0.1"/>
        <body name="tool" pos="1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
        my_chain = chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tool")

        assert [link.name for link in my_chain.joints] == [
            "Base link", "base", "right_shoulder", "tool"
        ]
        # A quarter turn moves the one-unit tool offset from +X to +Y.
        frame = my_chain.forward_kinematics([0, 0, np.pi / 2, 0])
        np.testing.assert_allclose(frame[:3, 3], [1, 3, 0], atol=1e-12)

    def test_chain_from_mjcf_simple(self, simple_arm_mjcf):
        """Test creating a chain from simple MJCF."""
        my_chain = chain.Chain.from_mjcf_file(
            simple_arm_mjcf,
            base="base"
        )

        # Should have origin link + parsed links
        assert len(my_chain.joints) >= 4

        # Test forward kinematics with zero configuration
        joints = [0] * len(my_chain.joints)
        fk = my_chain.forward_kinematics(joints)
        assert fk.shape == (4, 4)

    def test_omitted_joint_axis_uses_mjcf_default(self, tmp_path):
        """Joints without an axis rotate around MJCF's default Z axis."""
        mjcf_file = tmp_path / "default_joint_axis.xml"
        mjcf_file.write_text("""
<mujoco model="default_joint_axis">
  <default class="joint_defaults">
    <joint/>
  </default>
  <worldbody>
    <body name="base">
      <body name="upper" pos="0 0 0.5">
        <joint name="shoulder"/>
        <body name="lower" pos="0.5 0 0">
          <joint name="elbow" class="joint_defaults"/>
          <body name="tip" pos="0.5 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
        my_chain = chain.Chain.from_mjcf_file(
            mjcf_file,
            base="base",
            tip="tip",
        )

        frame = my_chain.forward_kinematics([0, 0, 0.7, -0.4, 0])
        expected_position = [
            0.5 * np.cos(0.7) + 0.5 * np.cos(0.3),
            0.5 * np.sin(0.7) + 0.5 * np.sin(0.3),
            0.5,
        ]
        np.testing.assert_allclose(frame[:3, 3], expected_position, atol=1e-12)

    def test_uppercase_eulerseq_is_extrinsic(self, tmp_path):
        """A body oriented with an uppercase eulerseq is placed like MuJoCo places it."""
        mjcf_file = tmp_path / "extrinsic_eulerseq.xml"
        mjcf_file.write_text("""
<mujoco model="extrinsic_eulerseq">
  <compiler angle="degree" eulerseq="XYZ"/>
  <worldbody>
    <body name="base" pos="0.1 0.2 0.3" euler="30 40 50">
      <joint name="j" axis="0 0 1"/>
      <body name="tip" pos="0.5 0 0"/>
    </body>
  </worldbody>
</mujoco>
""")
        my_chain = chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

        frame = my_chain.forward_kinematics([0, 0.7, 0])
        # Position of the tip body computed by MuJoCo 4.1 with the joint at 0.7 rad
        np.testing.assert_allclose(frame[:3, 3], [0.14115793676, 0.683026190026, 0.177559304191], atol=1e-10)
        rotation = _rot("z", np.radians(50)) @ _rot("y", np.radians(40)) @ _rot("x", np.radians(30)) @ _rot("z", 0.7)
        np.testing.assert_allclose(frame[:3, :3], rotation, atol=1e-12)

    @pytest.mark.parametrize("axis", ["0 0 2", "0 3 0", "1 1 0", "0 0 0.25"])
    def test_non_unit_joint_axis_is_normalized(self, tmp_path, axis):
        """MuJoCo normalizes the joint axis: its length must not change the kinematics."""
        axis_vector = np.array([float(x) for x in axis.split()])
        unit_axis = axis_vector / np.linalg.norm(axis_vector)
        mjcf_file = tmp_path / "non_unit_axis.xml"
        mjcf_file.write_text(f"""
<mujoco model="non_unit_axis">
  <worldbody>
    <body name="base">
      <body name="link1" pos="0 0 0.1">
        <joint name="hinge" type="hinge" axis="{axis}"/>
        <body name="link2" pos="0.5 0 0">
          <joint name="slider" type="slide" axis="{axis}" range="-1 1"/>
          <body name="tip" pos="0.5 0 0"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
        my_chain = chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

        angle, distance = 0.7, 0.3
        joints = [0, 0, angle, distance, 0]
        frame = my_chain.forward_kinematics(joints)

        # Rodrigues rotation about the unit axis
        k = np.array([[0, -unit_axis[2], unit_axis[1]],
                      [unit_axis[2], 0, -unit_axis[0]],
                      [-unit_axis[1], unit_axis[0], 0]])
        rotation = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
        expected_position = np.array([0, 0, 0.1]) + rotation @ (np.array([0.5, 0, 0]) + distance * unit_axis + np.array([0.5, 0, 0]))
        np.testing.assert_allclose(frame[:3, :3], rotation, atol=1e-12)
        np.testing.assert_allclose(frame[:3, 3], expected_position, atol=1e-12)

    def test_zero_joint_axis_is_rejected(self, tmp_path):
        mjcf_file = tmp_path / "zero_axis.xml"
        mjcf_file.write_text("""
<mujoco model="zero_axis">
  <worldbody>
    <body name="base">
      <body name="link1" pos="0 0 0.1">
        <joint name="hinge" type="hinge" axis="0 0 0"/>
        <body name="tip" pos="0.5 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
        with pytest.raises(ValueError, match="zero axis"):
            chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

    def test_chain_from_mjcf_ur5e(self, ur5e_mjcf):
        """Test creating a chain from UR5e MJCF."""
        my_chain = chain.Chain.from_mjcf_file(
            ur5e_mjcf,
            base="base",
            name="ur5e"
        )

        assert my_chain.name == "ur5e"

        # Test forward kinematics
        joints = [0] * len(my_chain.joints)
        fk = my_chain.forward_kinematics(joints)
        assert fk.shape == (4, 4)

    def test_chain_forward_kinematics(self, simple_arm_mjcf):
        """Test forward kinematics calculation."""
        my_chain = chain.Chain.from_mjcf_file(
            simple_arm_mjcf,
            base="base"
        )

        # Zero configuration
        joints_zero = [0] * len(my_chain.joints)
        fk_zero = my_chain.forward_kinematics(joints_zero)

        # Non-zero configuration
        joints_moved = joints_zero.copy()
        # Find the first active joint and move it
        for i, link in enumerate(my_chain.joints):
            if link.joint_type == "revolute":
                joints_moved[i] = np.pi / 4
                break

        fk_moved = my_chain.forward_kinematics(joints_moved)

        # The end effector position should be different
        assert not np.allclose(fk_zero[:3, 3], fk_moved[:3, 3])

    def test_chain_inverse_kinematics(self, simple_arm_mjcf):
        """Test inverse kinematics calculation."""
        my_chain = chain.Chain.from_mjcf_file(
            simple_arm_mjcf,
            base="base",
            tip_offset=[0.1, 0, 0]
        )

        # Create active links mask (first and last are fixed)
        active_mask = [False] + [link.joint_type != "fixed" for link in my_chain.joints[1:-1]] + [False]
        my_chain.active_joints_mask = np.array(active_mask)

        # Get a target from forward kinematics
        joints_target = [0] * len(my_chain.joints)
        for i, link in enumerate(my_chain.joints):
            if link.joint_type == "revolute":
                joints_target[i] = 0.3
        fk_target = my_chain.forward_kinematics(joints_target)
        target_position = fk_target[:3, 3]

        # Compute inverse kinematics
        ik_result = my_chain.inverse_kinematics(target_position=target_position)

        # Forward kinematics of the result should be close to target
        fk_result = my_chain.forward_kinematics(ik_result)
        np.testing.assert_array_almost_equal(
            fk_result[:3, 3],
            target_position,
            decimal=2  # Allow some tolerance
        )

    def test_chain_with_prismatic(self, prismatic_mjcf):
        """Test chain with prismatic joints."""
        my_chain = chain.Chain.from_mjcf_file(
            prismatic_mjcf,
            base="base"
        )

        # Check that we have a prismatic joint
        has_prismatic = any(link.joint_type == "prismatic" for link in my_chain.joints)
        assert has_prismatic

        # Test forward kinematics
        joints = [0] * len(my_chain.joints)
        fk = my_chain.forward_kinematics(joints)
        assert fk.shape == (4, 4)

    def test_chain_full_kinematics(self, simple_arm_mjcf):
        """Test full kinematics (all intermediate frames)."""
        my_chain = chain.Chain.from_mjcf_file(
            simple_arm_mjcf,
            base="base"
        )

        joints = [0] * len(my_chain.joints)
        frames = my_chain.forward_kinematics(joints, full_kinematics=True)

        assert len(frames) == len(my_chain.joints)
        for frame in frames:
            assert frame.shape == (4, 4)


# ==================== Integration Tests ====================

class TestMJCFIntegration:
    """Integration tests comparing MJCF results with expected behavior."""

    def test_simple_arm_geometry(self, simple_arm_mjcf):
        """Test that simple arm geometry is parsed correctly."""
        my_chain = chain.Chain.from_mjcf_file(
            simple_arm_mjcf,
            base="base"
        )

        # At zero configuration, the arm should extend along X axis
        joints = [0] * len(my_chain.joints)
        fk = my_chain.forward_kinematics(joints)

        # The end effector should be at positive X (since all links extend in X)
        # This is a sanity check based on the model structure
        assert fk[0, 3] > 0, "End effector should be at positive X"

    def test_ur5e_inverse_kinematics(self, ur5e_mjcf, interactive):
        """Test inverse kinematics on UR5e robot and plot the result."""
        # Create UR5e chain with proper active links mask
        # Links: Origin, base(fixed), shoulder_pan, shoulder_lift, elbow,
        #        wrist_1, wrist_2, wrist_3
        ur5e_chain = chain.Chain.from_mjcf_file(
            ur5e_mjcf,
            base="base",
            name="ur5e",
            # Origin and base are fixed, 6 revolute joints active, last inactive
            joints_mask=[False, False, True, True, True, True, True, True]
        )

        print(f"\nUR5e chain has {len(ur5e_chain.joints)} links:")
        for i, link in enumerate(ur5e_chain.joints):
            print(f"  [{i}] {link.name}: {link.joint_type}")

        # Define a target position (reachable point in workspace)
        target_position = np.array([0.4, 0.2, 0.5])

        # Compute inverse kinematics
        ik_result = ur5e_chain.inverse_kinematics(target_position=target_position)

        print("\nIK result (joint angles in radians):")
        for link, angle in zip(ur5e_chain.joints, ik_result):
            if link.joint_type == "revolute":
                print(f"  {link.name}: {angle:.4f} rad ({np.degrees(angle):.2f} deg)")

        # Verify with forward kinematics
        fk_result = ur5e_chain.forward_kinematics(ik_result)
        reached_position = fk_result[:3, 3]

        print(f"\nTarget position: {target_position}")
        print(f"Reached position: {reached_position}")
        print(f"Position error: {np.linalg.norm(target_position - reached_position):.6f} m")

        # Assert that we reached close to the target
        np.testing.assert_array_almost_equal(
            reached_position,
            target_position,
            decimal=2,
            err_msg="IK did not converge to target position"
        )

        # Create the plot
        fig, ax = plot.init_3d_figure()

        # Plot the robot at IK solution
        ur5e_chain.plot(ik_result, ax)

        # Plot the target
        ax.scatter(*target_position, c='red', s=100, marker='*', label='Target')

        ax.set_title("UR5e Inverse Kinematics (MJCF)")
        ax.legend()

        # Ensure output directory exists
        os.makedirs("out", exist_ok=True)
        plt.savefig("out/ur5e_ik_test.png", dpi=150, bbox_inches='tight')
        print("\nPlot saved to out/ur5e_ik_test.png")

        if interactive:
            plt.show()

        plt.close()


# ==================== Ball Joint Tests ====================

BALL_JOINT_MJCF = """
<mujoco model="ball_joint">
  <compiler angle="{angle}"/>
  <worldbody>
    <body name="base">
      <body name="upper" pos="0.1 0 0.3" euler="0 {pitch} 0">
        <joint name="shoulder" type="ball" {range}/>
        <body name="tip" pos="0 0 0.4"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _write_ball_joint_mjcf(tmp_path, angle="degree", pitch="20", range='range="0 60"'):
    mjcf_file = tmp_path / "ball_joint.xml"
    mjcf_file.write_text(BALL_JOINT_MJCF.format(angle=angle, pitch=pitch, range=range))
    return mjcf_file


class TestMJCFBallJoint:
    """Ball joints are expanded into three revolute links around X, Y and Z."""

    def test_ball_joint_links(self, tmp_path, recwarn):
        mjcf_file = _write_ball_joint_mjcf(tmp_path)
        my_chain = chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

        assert [link.name for link in my_chain.joints] == [
            "Base link", "base", "shoulder_x", "shoulder_y", "shoulder_z", "tip"]
        ball_links = my_chain.joints[2:5]
        assert [link.joint_type for link in ball_links] == ["revolute"] * 3
        for link, axis in zip(ball_links, np.eye(3)):
            np.testing.assert_array_equal(link.rotation, axis)
            np.testing.assert_allclose(link.bounds, (-np.radians(60), np.radians(60)))
        # The joint frame is the body frame: the body transform is on the first link only
        np.testing.assert_allclose(ball_links[0].origin_translation, [0.1, 0, 0.3])
        np.testing.assert_allclose(ball_links[0].origin_orientation, [0, np.radians(20), 0], atol=1e-12)
        for link in ball_links[1:]:
            np.testing.assert_array_equal(link.origin_translation, [0, 0, 0])
            np.testing.assert_array_equal(link.origin_orientation, [0, 0, 0])
        np.testing.assert_array_equal(my_chain.active_joints_mask, [False, False, True, True, True, False])
        assert not [w for w in recwarn if "Ball joint" in str(w.message)]

    @pytest.mark.parametrize("angle, pitch, joint_range, expected_bounds", [
        ("radian", "0.2", 'range="0 0.5"', (-0.5, 0.5)),
        ("degree", "20", "", (-np.inf, np.inf)),
        ("degree", "20", 'range="0 60" limited="false"', (-np.inf, np.inf)),
    ])
    def test_ball_joint_bounds(self, tmp_path, angle, pitch, joint_range, expected_bounds):
        mjcf_file = _write_ball_joint_mjcf(tmp_path, angle=angle, pitch=pitch, range=joint_range)
        links = MJCF.get_mjcf_parameters(mjcf_file, base="base", tip="tip", symbolic=False)
        assert [link.name for link in links[1:4]] == ["shoulder_x", "shoulder_y", "shoulder_z"]
        for link in links[1:4]:
            assert link.bounds == expected_bounds

    def test_ball_joint_forward_kinematics(self, tmp_path):
        """The ball joint rotates the child body by the rotation of its quaternion, around the joint frame."""
        mjcf_file = _write_ball_joint_mjcf(tmp_path)
        my_chain = chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

        angles = [0.3, -0.5, 0.9]
        frame = my_chain.forward_kinematics([0, 0] + angles + [0])

        body_rotation = mjcf_utils.quat_to_rotation_matrix([np.cos(np.radians(10)), 0, np.sin(np.radians(10)), 0])
        joint_rotation = mjcf_utils.quat_to_rotation_matrix(mjcf_utils.ball_joint_angles_to_quat(angles))
        expected_rotation = body_rotation @ joint_rotation
        np.testing.assert_allclose(frame[:3, :3], expected_rotation, atol=1e-12)
        np.testing.assert_allclose(frame[:3, 3], [0.1, 0, 0.3] + expected_rotation @ [0, 0, 0.4], atol=1e-12)

    def test_ball_joint_inverse_kinematics(self, tmp_path):
        """The tip of a ball joint can reach any point of its sphere, which the old fixed treatment could not."""
        mjcf_file = _write_ball_joint_mjcf(tmp_path, range="")
        my_chain = chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

        target_position = [0.1 + 0.4 * np.sin(0.4) * np.cos(0.7), 0.4 * np.sin(0.4) * np.sin(0.7), 0.3 + 0.4 * np.cos(0.4)]
        ik_result = my_chain.inverse_kinematics(target_position=target_position)
        np.testing.assert_allclose(my_chain.forward_kinematics(ik_result)[:3, 3], target_position, atol=1e-4)

        target_orientation = mjcf_utils.quat_to_rotation_matrix(mjcf_utils.ball_joint_angles_to_quat([0.2, 0.3, -0.4]))
        ik_result = my_chain.inverse_kinematics(target_orientation=target_orientation, orientation_mode="all")
        np.testing.assert_allclose(my_chain.forward_kinematics(ik_result)[:3, :3], target_orientation, atol=1e-4)

    def test_free_joint_still_unsupported(self, tmp_path):
        mjcf_file = tmp_path / "free_joint.xml"
        mjcf_file.write_text("""
<mujoco model="free_joint">
  <worldbody>
    <body name="base">
      <joint name="floating" type="free"/>
      <body name="tip" pos="0 0 0.4"/>
    </body>
  </worldbody>
</mujoco>
""")
        with pytest.warns(UserWarning, match="Free joint 'floating' not supported"):
            links = MJCF.get_mjcf_parameters(mjcf_file, base="base", tip="tip", symbolic=False)
        assert links[0].joint_type == "fixed"

    @pytest.mark.parametrize("angles", [
        [0, 0, 0],
        [0.3, -0.5, 0.9],
        [-3.0, 1.2, 2.5],
        [0.4, np.pi / 2, 0.0],
        [0.4, -np.pi / 2, 0.0],
    ])
    def test_ball_joint_angles_quat_roundtrip(self, angles):
        quat = mjcf_utils.ball_joint_angles_to_quat(angles)
        assert np.isclose(np.linalg.norm(quat), 1)
        assert quat[0] >= 0
        np.testing.assert_allclose(
            mjcf_utils.quat_to_rotation_matrix(quat),
            mjcf_utils._euler_rotation_matrix(angles, "xyz"),
            atol=1e-12,
        )
        np.testing.assert_allclose(mjcf_utils.quat_to_ball_joint_angles(quat), angles, atol=1e-7)

    def test_ball_joint_angles_of_axis_rotations(self):
        """A rotation around a single axis of the joint frame moves a single link."""
        for axis_index in range(3):
            quat = np.zeros(4)
            quat[0] = np.cos(0.35)
            quat[1 + axis_index] = np.sin(0.35)
            expected = np.zeros(3)
            expected[axis_index] = 0.7
            np.testing.assert_allclose(mjcf_utils.quat_to_ball_joint_angles(quat), expected, atol=1e-12)
            np.testing.assert_allclose(mjcf_utils.ball_joint_angles_to_quat(expected), quat, atol=1e-12)

    @pytest.mark.parametrize("quat", [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0.1, 0.7, -0.7, 0.1],
        [-0.5, 0.5, 0.5, -0.5],
    ])
    def test_rotation_matrix_to_quat(self, quat):
        quat = np.array(quat, dtype=float) / np.linalg.norm(quat)
        result = mjcf_utils.rotation_matrix_to_quat(mjcf_utils.quat_to_rotation_matrix(quat))
        # q and -q are the same rotation: the result has w >= 0
        np.testing.assert_allclose(result, quat if quat[0] >= 0 else -quat, atol=1e-12)


# ==================== Joint Anchor Tests ====================

ANCHOR_MJCF = """
<mujoco model="joint_anchor">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <body name="arm" pos="0.1 -0.05 0.3" euler="0.5 -0.3 1.2">
        {arm_joints}
        <body name="tip" pos="0.02 0.2 0.1" euler="0.1 0.2 0.3">
          {tip_joints}
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _homogeneous(rotation=None, translation=(0, 0, 0)):
    if rotation is None:
        rotation = np.eye(3)
    frame = np.eye(4)
    frame[:3, :3] = rotation
    frame[:3, 3] = translation
    return frame


def _mujoco_body_frame(pos, euler, joints):
    """The frame of a body relative to its parent, computed like MuJoCo's mj_kinematics.

    joints: list of (anchor, motion) where motion is the 4x4 transform of the joint around/along its axis.
    MuJoCo applies T(anchor) @ motion @ T(-anchor) for each joint, in order, in the body frame.
    """
    frame = _homogeneous(mjcf_utils._euler_rotation_matrix(euler, "xyz"), pos)
    for anchor, motion in joints:
        frame = frame @ _homogeneous(translation=anchor) @ motion @ _homogeneous(translation=-np.array(anchor))
    return frame


def _hinge(axis, angle):
    return _homogeneous(mjcf_utils.axisangle_to_rotation_matrix(np.array(axis) / np.linalg.norm(axis), angle))


def _slide(axis, value):
    return _homogeneous(translation=value * np.array(axis) / np.linalg.norm(axis))


class TestMJCFJointAnchor:
    """A joint rotates its body around its anchor (pos) without moving the body frame, like in MuJoCo."""

    def _chain(self, tmp_path, arm_joints, tip_joints=""):
        mjcf_file = tmp_path / "anchor.xml"
        mjcf_file.write_text(ANCHOR_MJCF.format(arm_joints=arm_joints, tip_joints=tip_joints))
        return chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

    @pytest.mark.parametrize("angle", [0, 0.8, -2.1])
    def test_hinge_rotates_around_its_anchor(self, tmp_path, angle):
        my_chain = self._chain(tmp_path, '<joint name="j" axis="0 0 1" pos="0.1 0.05 -0.02"/>')
        expected = (_mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [([0.1, 0.05, -0.02], _hinge([0, 0, 1], angle))])
                    @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], []))
        frame = my_chain.forward_kinematics([0, 0, angle, 0])
        np.testing.assert_allclose(frame, expected, atol=1e-12)

    def test_anchor_does_not_move_the_body(self, tmp_path):
        """At zero, the anchor of a joint changes nothing"""
        without_anchor = self._chain(tmp_path, '<joint name="j" axis="0 1 0"/>')
        for joint in ['<joint name="j" axis="0 1 0" pos="0.1 0.2 0.3"/>',
                      '<joint name="j" type="slide" axis="0 1 0" pos="0.1 0.2 0.3" range="-1 1"/>']:
            with_anchor = self._chain(tmp_path, joint)
            np.testing.assert_allclose(with_anchor.forward_kinematics([0] * 4), without_anchor.forward_kinematics([0] * 4), atol=1e-12)

    def test_slide_anchor_has_no_effect(self, tmp_path):
        my_chain = self._chain(tmp_path, '<joint name="j" type="slide" axis="1 1 0" pos="0.1 0.2 0.3" range="-1 1"/>')
        expected = (_mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [([0, 0, 0], _slide([1, 1, 0], 0.15))])
                    @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], []))
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0, 0.15, 0]), expected, atol=1e-12)

    def test_several_joints_with_anchors_in_a_body(self, tmp_path):
        my_chain = self._chain(tmp_path, '<joint name="j1" axis="1 0 0" pos="0.1 0 0"/>'
                                         '<joint name="j2" axis="0 1 0" pos="0 0.05 0.2"/>'
                                         '<joint name="j3" type="slide" axis="0 0 1" pos="0.3 0 0" range="-1 1"/>')
        expected = (_mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [
            ([0.1, 0, 0], _hinge([1, 0, 0], 0.4)),
            ([0, 0.05, 0.2], _hinge([0, 1, 0], -0.7)),
            ([0.3, 0, 0], _slide([0, 0, 1], 0.05)),
        ]) @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], []))
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0, 0.4, -0.7, 0.05, 0]), expected, atol=1e-12)

    def test_ball_joint_rotates_around_its_anchor(self, tmp_path):
        my_chain = self._chain(tmp_path, '<joint name="j" type="ball" pos="0 0.1 -0.05"/>')
        angles = [0.3, -0.5, 0.9]
        ball = _homogeneous(mjcf_utils._euler_rotation_matrix(angles, "xyz"))
        expected = (_mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [([0, 0.1, -0.05], ball)])
                    @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], []))
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0] + angles + [0]), expected, atol=1e-12)

    def test_anchor_in_the_last_body(self, tmp_path):
        """When the chain ends in a body whose joint has an anchor, the last frame is still the body frame"""
        my_chain = self._chain(tmp_path, '<joint name="j1" axis="0 0 1"/>', '<joint name="j2" axis="1 0 0" pos="0 0.1 0"/>')
        assert [link.name for link in my_chain.joints] == ["Base link", "base", "j1", "j2"]
        expected = (_mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [([0, 0, 0], _hinge([0, 0, 1], 0.6))])
                    @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], [([0, 0.1, 0], _hinge([1, 0, 0], -1.1))]))
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0, 0.6, -1.1]), expected, atol=1e-12)

    def test_frames_are_body_frames(self, tmp_path):
        """The frame after each joint is the frame of its body, as the xpos and xmat of MuJoCo, even with anchors"""
        my_chain = self._chain(tmp_path, '<joint name="j1" axis="0 0 1" pos="0.05 0 0.1"/>', '<joint name="j2" axis="1 0 0" pos="0 0.1 0"/>')
        frames = my_chain.forward_kinematics([0, 0, 0.6, -1.1], full_kinematics=True)
        arm = _mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [([0.05, 0, 0.1], _hinge([0, 0, 1], 0.6))])
        np.testing.assert_allclose(frames[2], arm, atol=1e-12)
        tip = arm @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], [([0, 0.1, 0], _hinge([1, 0, 0], -1.1))])
        np.testing.assert_allclose(frames[3], tip, atol=1e-12)

    def test_no_extra_link_without_anchor(self, tmp_path):
        my_chain = self._chain(tmp_path, '<joint name="j1" axis="0 0 1"/>', '<joint name="j2" axis="1 0 0"/>')
        assert [link.name for link in my_chain.joints] == ["Base link", "base", "j1", "j2"]



class TestMJCFJointRef:
    """MuJoCo moves a joint by its value minus ref: at the value ref, the body has the pose given in the file."""

    def _chain(self, tmp_path, arm_joints):
        mjcf_file = tmp_path / "ref.xml"
        mjcf_file.write_text(ANCHOR_MJCF.format(arm_joints=arm_joints, tip_joints=""))
        return chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")

    @pytest.mark.parametrize("value", [0, 0.8, -2.1])
    def test_hinge_ref(self, tmp_path, value):
        my_chain = self._chain(tmp_path, '<joint name="j" axis="0 1 1" pos="0.1 0.05 -0.02" ref="0.5"/>')
        expected = (_mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [([0.1, 0.05, -0.02], _hinge([0, 1, 1], value - 0.5))])
                    @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], []))
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0, value, 0]), expected, atol=1e-12)

    @pytest.mark.parametrize("value", [0, 0.15, -0.3])
    def test_slide_ref(self, tmp_path, value):
        my_chain = self._chain(tmp_path, '<joint name="j" type="slide" axis="1 1 0" ref="0.2" range="-1 1"/>')
        expected = (_mujoco_body_frame([0.1, -0.05, 0.3], [0.5, -0.3, 1.2], [([0, 0, 0], _slide([1, 1, 0], value - 0.2))])
                    @ _mujoco_body_frame([0.02, 0.2, 0.1], [0.1, 0.2, 0.3], []))
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0, value, 0]), expected, atol=1e-12)

    def test_hinge_ref_in_degrees(self, tmp_path):
        mjcf_file = tmp_path / "ref_degree.xml"
        mjcf_file.write_text("""
<mujoco model="ref_degree">
  <worldbody>
    <body name="base">
      <body name="arm" pos="0 0 0.3">
        <joint name="j" axis="0 0 1" ref="90"/>
        <body name="tip" pos="1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
        my_chain = chain.Chain.from_mjcf_file(mjcf_file, base="base", tip="tip")
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0, np.pi / 2, 0])[:3, 3], [1, 0, 0.3], atol=1e-12)
        np.testing.assert_allclose(my_chain.forward_kinematics([0, 0, 0, 0])[:3, 3], [0, -1, 0.3], atol=1e-12)


class TestMJCFFrames:
    """A <frame> only moves its children: MuJoCo removes it when it compiles the model."""

    MODEL = """<mujoco>
      <compiler angle="degree"/>
      <default>
        <default class="tilted"><joint axis="0 1 0" range="-45 45"/></default>
        <default class="sliding"><joint type="slide" axis="1 0 0" range="0 0.1"/></default>
      </default>
      <worldbody>
        <body name="base" pos="0 0 0.5">
          <frame pos="0.1 0.2 0" euler="0 0 90">
            <joint name="shoulder" type="hinge" pos="0 0 0.3" axis="1 0 0"/>
            <frame pos="0 0 1" euler="90 0 0" childclass="tilted">
              <body name="arm" pos="0.4 0 0" euler="0 30 0">
                <joint name="elbow"/>
                <frame childclass="sliding"><joint name="slider"/></frame>
                <body name="tool" pos="0 0 0.25"/>
              </body>
            </frame>
          </frame>
        </body>
      </worldbody>
    </mujoco>"""

    def test_bodies_and_joints_in_frames(self, tmp_path):
        """The pose of the tip is the product of the frames, bodies and joints written out by hand."""
        mjcf_file = tmp_path / "frames.xml"
        mjcf_file.write_text(self.MODEL)
        arm_chain = chain.Chain.from_mjcf_file(str(mjcf_file), base="base", tip="tool")

        moving = [joint for joint in arm_chain.joints if joint.joint_type != "fixed"]
        assert [(joint.name, joint.joint_type) for joint in moving] == [
            ("shoulder", "revolute"), ("elbow", "revolute"), ("slider", "prismatic")]
        # The childclass of the closest frame gives the limits
        np.testing.assert_allclose(moving[1].bounds, np.radians([-45, 45]))
        np.testing.assert_allclose(moving[2].bounds, [0, 0.1])

        shoulder, elbow, slider = 0.7, -0.4, 0.06
        outer = _homogeneous(_rot("z", np.pi / 2), (0.1, 0.2, 0))
        anchor = outer @ _homogeneous(translation=(0, 0, 0.3))
        expected = (
            _homogeneous(translation=(0, 0, 0.5))
            # The shoulder turns about the x axis of the outer frame, at its anchor in that frame
            @ anchor @ _homogeneous(_rot("x", shoulder)) @ np.linalg.inv(anchor)
            @ outer @ _homogeneous(_rot("x", np.pi / 2), (0, 0, 1))
            @ _homogeneous(_rot("y", np.radians(30)), (0.4, 0, 0))
            @ _homogeneous(_rot("y", elbow)) @ _homogeneous(translation=(slider, 0, 0))
            @ _homogeneous(translation=(0, 0, 0.25))
        )
        values = {"shoulder": shoulder, "elbow": elbow, "slider": slider}
        joints = [values.get(joint.name, 0) for joint in arm_chain.joints]
        np.testing.assert_allclose(arm_chain.forward_kinematics(joints), expected, atol=1e-12)
