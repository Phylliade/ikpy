import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ikpy.chain import Chain
from ikpy.mjcf.utils import rotation_matrix_to_rpy


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("distance", [0.0, 1e-4, 1e-5, 1e-7, 1e-8])
@pytest.mark.parametrize("roll,yaw", [(0.0, 0.0), (0.4, -0.7), (-1.3, 2.4)])
def test_rpy_roundtrip_near_vertical_pitch(direction, distance, roll, yaw):
    """Near-vertical rotations retain their tilt instead of snapping to a pole."""
    pitch = direction * (np.pi / 2 - distance)
    expected = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
    restored = Rotation.from_euler("xyz", rotation_matrix_to_rpy(expected)).as_matrix()
    np.testing.assert_allclose(restored, expected, atol=2e-12, rtol=0)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("orientation", ["quat", "euler", "xyaxes"])
def test_mjcf_near_vertical_body_transform(tmp_path, direction, symbolic, orientation):
    """Loading a body preserves both its orientation and its descendant's position."""
    angles = [0.4, direction * (np.pi / 2 - 1e-5), -0.7]
    rotation = Rotation.from_euler("xyz", angles)
    matrix = rotation.as_matrix()
    if orientation == "quat":
        quaternion = rotation.as_quat()
        values = quaternion[[3, 0, 1, 2]]
    elif orientation == "euler":
        values = angles
    else:
        values = np.concatenate([matrix[:, 0], matrix[:, 1]])
    attribute = " ".join(str(value) for value in values)
    model_file = tmp_path / "near_vertical.xml"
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
    actual = chain.forward_kinematics(np.zeros(len(chain.links)))
    expected = np.eye(4)
    expected[:3, :3] = matrix
    expected[:3, 3] = np.array([1, 2, 3]) + matrix @ np.array([0.7, 0.2, -0.1])
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)
