"""The orientation of a link's origin, stored as a rotation matrix."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ikpy import JAX_AVAILABLE
from ikpy.chain import Chain
from ikpy.link import OriginLink, URDFLink
from ikpy.utils import geometry

# Pitch close to +-90 degrees: the singularity of roll, pitch, yaw angles
NEAR_POLE_ANGLES = [
    [0.4, direction * (np.pi / 2 - distance), -0.7]
    for direction in (-1, 1)
    for distance in (0.0, 1e-5, 1e-8)
]


@pytest.mark.parametrize("symbolic", [False, True])
def test_rotation_and_rpy_give_the_same_link(symbolic):
    angles = [0.3, -0.5, 1.2]
    from_rpy = URDFLink("a", [0.1, 0.2, 0.3], angles, rotation=[0, 0, 1], use_symbolic_matrix=symbolic)
    from_matrix = URDFLink("b", [0.1, 0.2, 0.3], origin_rotation=geometry.rpy_matrix(*angles), rotation=[0, 0, 1],
                           use_symbolic_matrix=symbolic)
    np.testing.assert_allclose(from_matrix.get_link_frame_matrix(0.8), from_rpy.get_link_frame_matrix(0.8), atol=1e-15)
    np.testing.assert_allclose(from_matrix.origin_orientation, angles, atol=1e-12)
    np.testing.assert_allclose(from_rpy.origin_rotation, geometry.rpy_matrix(*angles))


def test_origin_orientation_keeps_the_given_angles():
    link = URDFLink("a", [0, 0, 0], [0.1, 0.2, 0.3], rotation=[0, 0, 1])
    np.testing.assert_array_equal(link.origin_orientation, [0.1, 0.2, 0.3])


def test_default_orientation_is_identity():
    link = URDFLink("a", [0, 0, 1], rotation=[0, 0, 1])
    np.testing.assert_array_equal(link.origin_rotation, np.eye(3))
    np.testing.assert_array_equal(link.origin_orientation, [0, 0, 0])


def test_setting_one_representation_updates_the_other():
    link = URDFLink("a", [0, 0, 0], [0, 0, 0], rotation=[0, 0, 1], use_symbolic_matrix=False)
    link.origin_orientation = [0, 0, np.pi / 2]
    np.testing.assert_allclose(link.origin_rotation, geometry.rz_matrix(np.pi / 2), atol=1e-15)
    link.origin_rotation = geometry.rx_matrix(0.4)
    np.testing.assert_allclose(link.origin_orientation, [0.4, 0, 0], atol=1e-15)
    np.testing.assert_allclose(link.get_link_frame_matrix(0)[:3, :3], geometry.rx_matrix(0.4), atol=1e-15)


def test_both_representations_are_rejected():
    with pytest.raises(ValueError, match="not both"):
        URDFLink("a", [0, 0, 0], [0, 0, 0], origin_rotation=np.eye(3), rotation=[0, 0, 1])


def test_origin_rotation_must_be_3x3():
    with pytest.raises(ValueError, match="3x3"):
        URDFLink("a", [0, 0, 0], origin_rotation=np.eye(4), rotation=[0, 0, 1])


def _near_pole_chain(angles, symbolic):
    rotation = Rotation.from_euler("xyz", angles).as_matrix()
    links = [
        OriginLink(),
        URDFLink("base", [1, 2, 3], origin_rotation=rotation, joint_type="fixed", use_symbolic_matrix=symbolic),
        URDFLink("tool", [0.7, 0.2, -0.1], [0, 0, 0], joint_type="fixed", use_symbolic_matrix=symbolic),
    ]
    expected = np.eye(4)
    expected[:3, :3] = rotation
    expected[:3, 3] = np.array([1, 2, 3]) + rotation @ np.array([0.7, 0.2, -0.1])
    return Chain(links), expected


@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("angles", NEAR_POLE_ANGLES)
def test_near_pole_rotation_is_exact(angles, symbolic):
    chain, expected = _near_pole_chain(angles, symbolic)
    np.testing.assert_allclose(chain.forward_kinematics([0, 0, 0]), expected, atol=1e-14, rtol=0)


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed")
@pytest.mark.parametrize("angles", NEAR_POLE_ANGLES)
def test_near_pole_rotation_jax(angles):
    chain, expected = _near_pole_chain(angles, symbolic=False)
    # JAX computes in float32 unless x64 is enabled
    np.testing.assert_allclose(chain.forward_kinematics([0, 0, 0], backend="jax"), expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("orientation", ["quat", "euler", "xyaxes", "axisangle"])
@pytest.mark.parametrize("angles", NEAR_POLE_ANGLES)
def test_mjcf_near_pole_body(tmp_path, angles, orientation, symbolic):
    """A body tilted close to the vertical keeps its orientation, and its child its position."""
    rotation = Rotation.from_euler("xyz", angles)
    matrix = rotation.as_matrix()
    if orientation == "quat":
        values = rotation.as_quat()[[3, 0, 1, 2]]
    elif orientation == "euler":
        values = angles
    elif orientation == "xyaxes":
        values = np.concatenate([matrix[:, 0], matrix[:, 1]])
    else:
        rotvec = rotation.as_rotvec()
        values = list(rotvec / np.linalg.norm(rotvec)) + [np.linalg.norm(rotvec)]
    attribute = " ".join(repr(float(value)) for value in values)
    model_file = tmp_path / "near_pole.xml"
    model_file.write_text(
        f"""<mujoco>
            <compiler angle="radian" eulerseq="XYZ"/>
            <worldbody>
                <body name="base" pos="1 2 3" {orientation}="{attribute}">
                    <body name="tool" pos="0.7 0.2 -0.1"/>
                </body>
            </worldbody>
        </mujoco>""",
        encoding="utf-8",
    )
    chain = Chain.from_mjcf_file(str(model_file), base="base", tip="tool", symbolic=symbolic)
    expected = np.eye(4)
    expected[:3, :3] = matrix
    expected[:3, 3] = np.array([1, 2, 3]) + matrix @ np.array([0.7, 0.2, -0.1])
    np.testing.assert_allclose(chain.forward_kinematics(np.zeros(len(chain.links))), expected, atol=1e-12, rtol=0)
