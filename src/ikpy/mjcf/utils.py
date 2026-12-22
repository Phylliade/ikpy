"""
Utility functions for MJCF parsing.
Contains the conversions between the orientation representations of MJCF and rotation matrices, which the joints of
IKPy keep. The RPY (roll-pitch-yaw) variants are kept for compatibility.

MJCF supports multiple ways to specify frame orientations:

- quat: quaternion (w, x, y, z)
- axisangle: axis (x, y, z) and angle
- euler: Euler angles with configurable sequence
- xyaxes: X and Y axes of the frame
- zaxis: Z axis of the frame (minimal rotation from [0, 0, 1])
"""

import numpy as np

from ikpy.utils import geometry


def quat_to_rotation_matrix(quat):
    """
    Convert a quaternion to a 3x3 rotation matrix.

    Parameters
    ----------
    quat: list or numpy.array
        Quaternion in (w, x, y, z) format (MuJoCo convention)

    Returns
    -------
    numpy.array
        3x3 rotation matrix
    """
    w, x, y, z = quat

    # Normalize quaternion
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-10:
        return np.eye(3)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    # Rotation matrix from quaternion
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    ])


def rotation_matrix_to_rpy(R):
    """
    Convert a rotation matrix to roll-pitch-yaw (RPY) angles.

    Uses the convention: R = Rz(yaw) * Ry(pitch) * Rx(roll), the inverse of :func:`ikpy.utils.geometry.rpy_matrix`.

    The MJCF parser no longer needs this conversion: joints keep the rotation matrix of their frame.

    Parameters
    ----------
    R: numpy.array
        3x3 rotation matrix

    Returns
    -------
    list
        [roll, pitch, yaw] in radians
    """
    return geometry.rotation_matrix_to_rpy(R).tolist()


def quat_to_rpy(quat):
    """
    Convert a quaternion to RPY angles.

    Parameters
    ----------
    quat: list or numpy.array
        Quaternion in (w, x, y, z) format

    Returns
    -------
    list
        [roll, pitch, yaw] in radians
    """
    R = quat_to_rotation_matrix(quat)
    return rotation_matrix_to_rpy(R)


def axisangle_to_rotation_matrix(axis, angle):
    """
    Convert axis-angle representation to rotation matrix.

    Parameters
    ----------
    axis: list or numpy.array
        Rotation axis (will be normalized)
    angle: float
        Rotation angle in radians

    Returns
    -------
    numpy.array
        3x3 rotation matrix
    """
    axis = np.array(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-10:
        return np.eye(3)
    axis = axis / norm

    x, y, z = axis
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1 - c

    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c]
    ])


def axisangle_to_rpy(axis, angle):
    """
    Convert axis-angle to RPY angles.

    Parameters
    ----------
    axis: list or numpy.array
        Rotation axis
    angle: float
        Rotation angle in radians

    Returns
    -------
    list
        [roll, pitch, yaw] in radians
    """
    R = axisangle_to_rotation_matrix(axis, angle)
    return rotation_matrix_to_rpy(R)


def _euler_rotation_matrix(angles, sequence):
    """
    Build rotation matrix from Euler angles with given sequence.

    Follows the ``eulerseq`` convention of the MuJoCo compiler: a lowercase letter rotates around an axis of the
    rotating frame (intrinsic), an uppercase letter around an axis of the fixed parent frame (extrinsic).
    The two can be mixed.

    Parameters
    ----------
    angles: list
        Three Euler angles in radians
    sequence: str
        Three-letter sequence like 'xyz' or 'zyx' (intrinsic), 'XYZ' (extrinsic), etc.

    Returns
    -------
    numpy.array
        3x3 rotation matrix
    """
    def rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    rotations = {'x': rx, 'y': ry, 'z': rz}

    if len(sequence) != 3 or any(axis not in "xyzXYZ" for axis in sequence):
        raise ValueError(f"Invalid Euler sequence '{sequence}': expected three letters among x, y, z, X, Y and Z")

    R = np.eye(3)
    for angle, axis in zip(angles, sequence):
        rotation = rotations[axis.lower()](angle)
        if axis.islower():
            # Axis of the rotating frame: the new rotation is applied first
            R = R @ rotation
        else:
            # Axis of the fixed frame: the new rotation is applied last
            R = rotation @ R

    return R


def euler_to_rotation_matrix(euler, sequence="xyz"):
    """
    Convert Euler angles to a rotation matrix.

    Parameters
    ----------
    euler: list
        Three Euler angles in radians
    sequence: str
        Euler sequence, as in the ``eulerseq`` attribute of the MJCF compiler: lowercase letters for the axes of
        the rotating frame (e.g., 'xyz', 'zyx'), uppercase letters for the axes of the fixed frame (e.g., 'XYZ')

    Returns
    -------
    numpy.array
        3x3 rotation matrix
    """
    return _euler_rotation_matrix(euler, sequence)


def euler_to_rpy(euler, sequence="xyz"):
    """
    Convert Euler angles to RPY.

    Parameters
    ----------
    euler: list
        Three Euler angles in radians
    sequence: str
        Euler sequence, as in the ``eulerseq`` attribute of the MJCF compiler: lowercase letters for the axes of
        the rotating frame (e.g., 'xyz', 'zyx'), uppercase letters for the axes of the fixed frame (e.g., 'XYZ')

    Returns
    -------
    list
        [roll, pitch, yaw] in radians
    """
    R = _euler_rotation_matrix(euler, sequence)
    return rotation_matrix_to_rpy(R)


def xyaxes_to_rotation_matrix(xyaxes):
    """
    Convert xyaxes representation to rotation matrix.
    The X and Y axes are given, Y is orthogonalized, Z is computed as cross product.

    Parameters
    ----------
    xyaxes: list
        6 values: [x_axis(3), y_axis(3)]

    Returns
    -------
    numpy.array
        3x3 rotation matrix
    """
    x_axis = np.array(xyaxes[:3])
    y_axis = np.array(xyaxes[3:])

    # Normalize X axis
    x_axis = x_axis / np.linalg.norm(x_axis)

    # Make Y orthogonal to X
    y_axis = y_axis - np.dot(y_axis, x_axis) * x_axis
    y_axis = y_axis / np.linalg.norm(y_axis)

    # Z is cross product
    z_axis = np.cross(x_axis, y_axis)

    # Build rotation matrix (columns are the axes)
    return np.column_stack([x_axis, y_axis, z_axis])


def xyaxes_to_rpy(xyaxes):
    """
    Convert xyaxes to RPY angles.

    Parameters
    ----------
    xyaxes: list
        6 values: [x_axis(3), y_axis(3)]

    Returns
    -------
    list
        [roll, pitch, yaw] in radians
    """
    R = xyaxes_to_rotation_matrix(xyaxes)
    return rotation_matrix_to_rpy(R)


def zaxis_to_rotation_matrix(zaxis):
    """
    Convert zaxis representation to rotation matrix.
    Finds the minimal rotation that maps [0, 0, 1] to the given Z axis.

    Parameters
    ----------
    zaxis: list
        3 values defining the Z axis

    Returns
    -------
    numpy.array
        3x3 rotation matrix
    """
    z_target = np.array(zaxis)
    z_target = z_target / np.linalg.norm(z_target)

    z_default = np.array([0, 0, 1])

    # If already aligned
    dot = np.dot(z_default, z_target)
    if dot > 1 - 1e-10:
        return np.eye(3)
    if dot < -1 + 1e-10:
        # Rotate 180 degrees around X
        return np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])

    # Rotation axis is cross product
    axis = np.cross(z_default, z_target)
    axis = axis / np.linalg.norm(axis)

    # Rotation angle
    angle = np.arccos(dot)

    return axisangle_to_rotation_matrix(axis, angle)


def zaxis_to_rpy(zaxis):
    """
    Convert zaxis to RPY angles.

    Parameters
    ----------
    zaxis: list
        3 values defining the Z axis

    Returns
    -------
    list
        [roll, pitch, yaw] in radians
    """
    R = zaxis_to_rotation_matrix(zaxis)
    return rotation_matrix_to_rpy(R)


def rotation_matrix_to_quat(R):
    """
    Convert a 3x3 rotation matrix to a quaternion.

    Parameters
    ----------
    R: numpy.array
        3x3 rotation matrix

    Returns
    -------
    numpy.array
        Unit quaternion in (w, x, y, z) format (MuJoCo convention), with ``w >= 0``
    """
    R = np.asarray(R, dtype=float)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    # Compute the largest component first, to divide by a number far from zero
    if trace > 0:
        s = 2 * np.sqrt(1 + trace)
        quat = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2 * np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2])
        quat = [(R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2 * np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2])
        quat = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1])
        quat = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4]
    quat = np.array(quat)
    quat /= np.linalg.norm(quat)
    if quat[0] < 0:
        quat = -quat
    return quat


def ball_joint_angles_to_quat(angles):
    """
    Convert the angles of the three joints of the chain made from a MJCF ball joint to the joint's quaternion.

    The MJCF parser expands a ball joint into three revolute joints ``<joint>_x``, ``<joint>_y`` and ``<joint>_z``,
    whose rotation is ``Rx(angle_x) @ Ry(angle_y) @ Rz(angle_z)``. This gives the quaternion of this rotation, as
    MuJoCo stores it in ``qpos``.

    Parameters
    ----------
    angles: list
        [angle_x, angle_y, angle_z] in radians

    Returns
    -------
    numpy.array
        Unit quaternion in (w, x, y, z) format, with ``w >= 0``
    """
    return rotation_matrix_to_quat(_euler_rotation_matrix(angles, "xyz"))


def quat_to_ball_joint_angles(quat):
    """
    Convert the quaternion of a MJCF ball joint to the angles of the three joints of the chain made from it.

    This is the inverse of :func:`ball_joint_angles_to_quat`, e.g. to start the inverse kinematics from the ``qpos``
    of a MuJoCo model. ``angle_y`` is in [-pi/2, pi/2]; at +-pi/2 (gimbal lock), ``angle_z`` is set to 0.

    Parameters
    ----------
    quat: list or numpy.array
        Quaternion in (w, x, y, z) format (MuJoCo convention)

    Returns
    -------
    list
        [angle_x, angle_y, angle_z] in radians
    """
    R = quat_to_rotation_matrix(quat)
    # R = Rx(a) @ Ry(b) @ Rz(c): R[0, 2] = sin(b)
    if abs(R[0, 2]) >= 1 - 1e-10:
        # Gimbal lock: only a + c (b = pi/2) or a - c (b = -pi/2) is defined, choose c = 0
        angle_y = np.sign(R[0, 2]) * np.pi / 2
        angle_x = np.arctan2(R[2, 1], R[1, 1])
        angle_z = 0.0
    else:
        angle_y = np.arcsin(R[0, 2])
        angle_x = np.arctan2(-R[1, 2], R[2, 2])
        angle_z = np.arctan2(-R[0, 1], R[0, 0])
    return [angle_x, angle_y, angle_z]
