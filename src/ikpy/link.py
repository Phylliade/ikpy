"""
.. module:: link
This module implements the Link class.
"""

import numpy as np
import sympy

# Ikpy imports
from ikpy.utils import geometry


class Link:
    """
    Base Link class.

    Parameters
    ----------
    name: string
        The name of the link
    bounds: tuple
        Optional : The bounds of the link. Defaults to None

    Attributes
    ----------
    has_rotation: bool
        Whether the link provides a rotation
    length: float
        Length of the link
    """

    def __init__(self, name, length, bounds=None, is_final=False):
        if bounds is None:
            self.bounds = (-np.inf, np.inf)
        else:
            self.bounds = bounds
        self.name = name
        self.length = length
        self.axis_length = length
        self.is_final = is_final
        self.has_rotation = False
        self.has_translation = False
        self.joint_type = None
        # Mimic relation (URDF "mimic" element): only URDFLink fills these
        self.mimic_joint = None
        self.mimic_multiplier = 1.0
        self.mimic_offset = 0.0

    def __repr__(self):
        return f"Link name={self.name} bounds={self.bounds}"

    def get_rotation_axis(self):
        """

        Returns
        -------
        coords:
            coordinates of the rotation axis in the frame of the joint

        """
        # Defaults to None
        raise ValueError("This Link doesn't have a rotation axis")

    def get_link_frame_matrix(self, actuator_parameters: dict):
        """
        Return the frame matrix corresponding to the link, parameterized with theta

        Parameters
        ----------
        actuator_parameters: dict
            Values for the actuator movements

        Note
        ----
        Theta works for rotations, and for other one-dimensional actuators (ex: prismatic joints), even if the name can be misleading
        """
        raise NotImplementedError


class URDFLink(Link):
    """Link in URDF representation.

    Parameters
    ----------
    name: str
        The name of the link
    bounds: tuple
        Optional : The bounds of the link. Defaults to None
    origin_translation: numpy.array
        The translation vector. (In URDF, attribute "xyz" of the "origin" element)
    origin_orientation: numpy.array
        Optional: the orientation of the link, as roll, pitch, yaw angles. (In URDF, attribute "rpy" of the
        "origin" element)
    origin_rotation: numpy.array
        Optional: the orientation of the link, as a 3x3 rotation matrix. Give either ``origin_orientation`` or
        ``origin_rotation``; without any, the orientation is the identity. The link stores this matrix and uses it as
        is: unlike roll, pitch, yaw angles, it has no singularity.
    rotation: numpy.array
        The rotation axis of the link. (In URDF, attribute "xyz" of the "axis" element)
    angle_representation: str
        Optional : The representation used by the angle. Currently supported representations : rpy. Defaults to rpy, the URDF standard.
    use_symbolic_matrix: bool
        whether the transformation matrix is stored as a Numpy array or as a Sympy symbolic matrix.
    joint_type: str
        The URDF "type" attribute of the joint. Only support for revolute, continuous and prismatic joint for the moment
    mimic_joint: str
        Optional: the name of the joint this joint mimics (the URDF "mimic" element). The value of a
        mimicking joint is derived from its master joint: ``value = mimic_multiplier * value(master) + mimic_offset``.
        Defaults to None (not a mimicking joint).
    mimic_multiplier: float
        The multiplier of the mimic relation. Defaults to 1.
    mimic_offset: float
        The offset of the mimic relation. Defaults to 0.

    Returns
    -------
    URDFLink
        The link object

    Example
    -------

    URDFlink()
    """

    def __init__(self,
                 name: str,
                 origin_translation: np.ndarray,
                 origin_orientation: np.ndarray | None = None,
                 rotation: np.ndarray | None = None,
                 translation: np.ndarray | None = None,
                 bounds=None,
                 angle_representation="rpy",
                 use_symbolic_matrix=True,
                 joint_type: str = "revolute",
                 mimic_joint: str | None = None,
                 mimic_multiplier: float = 1.0,
                 mimic_offset: float = 0.0,
                 origin_rotation: np.ndarray | None = None
                 ):
        Link.__init__(self, name=name, bounds=bounds, length=np.linalg.norm(origin_translation))
        self.use_symbolic_matrix = use_symbolic_matrix
        self.origin_translation = np.array(origin_translation)
        if origin_orientation is not None and origin_rotation is not None:
            raise ValueError("Give either origin_orientation or origin_rotation, not both")
        if origin_rotation is not None:
            self.origin_rotation = origin_rotation
        else:
            self.origin_orientation = [0, 0, 0] if origin_orientation is None else origin_orientation
        if rotation is not None:
            self.rotation = np.array(rotation)
            self.has_rotation = True
        else:
            self.rotation = None
            self.has_rotation = False
        # FIXME: We cast to np array, but the type already asks for a np array
        if translation is not None:
            self.has_translation = True
            self.translation = np.array(translation)
        else:
            self.has_translation = False
            self.translation = None

        # Check that the given joint type matches the given parameters
        if joint_type in ("revolute", "continuous"):
            # A continuous joint rotates like a revolute joint, but without limits
            if not (self.has_rotation and not self.has_translation):
                raise ValueError(f"Joint type is '{joint_type}' but rotation axis = {self.has_rotation} and translation axis = {self.has_translation}")
        elif joint_type == "prismatic":
            if not (not self.has_rotation and self.has_translation):
                raise ValueError(f"Joint type is 'prismatic' but rotation axis = {self.has_rotation} and translation axis = {self.has_translation}")
        elif joint_type == "fixed":
            if not (not self.has_rotation and not self.has_translation):
                raise ValueError(f"Joint type is 'fixed' but rotation axis = {self.has_rotation} and translation axis = {self.has_translation}")

        else:
            raise ValueError(f"Unknown joint type: {joint_type}")
        self.joint_type = joint_type
        self.mimic_joint = mimic_joint
        self.mimic_multiplier = float(mimic_multiplier)
        self.mimic_offset = float(mimic_offset)

        if use_symbolic_matrix:
            # Symbolic angle parametrizing the rotation of the current joint
            theta = sympy.symbols("theta")
            mu = sympy.symbols("mu")
            self.symbolic_transformation_matrix = self._apply_geometric_transformations(theta=theta, mu=mu, symbolic=True)

    @property
    def origin_rotation(self):
        """The orientation of the link, as a 3x3 rotation matrix"""
        return self._origin_rotation

    @origin_rotation.setter
    def origin_rotation(self, matrix):
        matrix = np.array(matrix, dtype=float)
        if matrix.shape != (3, 3):
            raise ValueError(f"origin_rotation must be a 3x3 matrix, got shape {matrix.shape}")
        self._origin_rotation = matrix
        self._origin_orientation = None

    @property
    def origin_orientation(self):
        """The orientation of the link, as roll, pitch, yaw angles (computed from the rotation matrix if needed)"""
        if self._origin_orientation is None:
            self._origin_orientation = geometry.rotation_matrix_to_rpy(self._origin_rotation)
        return self._origin_orientation

    @origin_orientation.setter
    def origin_orientation(self, angles):
        angles = np.array(angles)
        self._origin_rotation = geometry.rpy_matrix(*angles)
        self._origin_orientation = angles

    def __repr__(self):
        return (f"""URDF Link {self.name} :
    Type : {self.joint_type}
    Bounds : {self.bounds}
    Origin Translation : {self.origin_translation}
    Origin Orientation : {self.origin_orientation}
    Rotation : {self.rotation}
    Translation: {self.translation}""")

    def get_rotation_axis(self):
        if self.rotation is not None:
            return np.dot(
                geometry.homogeneous_translation_matrix(*self.origin_translation),
                np.dot(
                    geometry.cartesian_to_homogeneous(self.origin_rotation),
                    geometry.cartesian_to_homogeneous_vectors(self.rotation * self.axis_length)
                )
            )
        else:
            raise ValueError("This link doesn't provide a rotation")

    def get_translation_axis(self):
        if self.has_translation:
            return np.dot(
                geometry.homogeneous_translation_matrix(*self.origin_translation),
                np.dot(
                    geometry.cartesian_to_homogeneous(self.origin_rotation),
                    geometry.cartesian_to_homogeneous_vectors(self.translation * self.axis_length)
                )
            )
        else:
            raise ValueError("This link doesn't provide a translation")

    def get_link_frame_matrix(self, parameters):
        if self.joint_type in ("revolute", "continuous"):
            theta = parameters
            mu = None
        elif self.joint_type == "prismatic":
            theta = None
            mu = parameters
        elif self.joint_type == "fixed":
            theta = None
            mu = None
        else:
            raise ValueError
        if self.use_symbolic_matrix:
            frame_matrix = self.symbolic_transformation_matrix(theta, mu)
        else:
            frame_matrix = self._apply_geometric_transformations(theta, mu, symbolic=False)

        return frame_matrix

    def _apply_geometric_transformations(self, theta, mu, symbolic):

        if symbolic:
            # Symbolic angle parametrizing the rotation of the current joint
            symbolic_frame_matrix = np.eye(4)

            # Apply translation matrix
            symbolic_frame_matrix = symbolic_frame_matrix * sympy.Matrix(geometry.homogeneous_translation_matrix(*self.origin_translation))

            # Apply orientation matrix
            symbolic_frame_matrix = symbolic_frame_matrix * geometry.cartesian_to_homogeneous(self.origin_rotation)

            # Apply rotation matrix
            if self.has_rotation:
                symbolic_frame_matrix = symbolic_frame_matrix * geometry.cartesian_to_homogeneous(geometry.symbolic_axis_rotation_matrix(self.rotation, theta), matrix_type="sympy")

            # Apply translation
            if self.has_translation:
                translation_vector = self.translation * mu
                symbolic_frame_matrix = symbolic_frame_matrix * geometry.get_symbolic_translation_matrix(translation_vector)

            symbolic_frame_matrix = sympy.lambdify([theta, mu], symbolic_frame_matrix, "numpy")

            return symbolic_frame_matrix

        else:
            # Init the transformation matrix
            frame_matrix = np.eye(4)

            # First, apply translation matrix
            frame_matrix = np.dot(frame_matrix, geometry.homogeneous_translation_matrix(*self.origin_translation))

            # Apply orientation
            frame_matrix = np.dot(frame_matrix, geometry.cartesian_to_homogeneous(self.origin_rotation))

            # Apply rotation matrix
            if self.has_rotation:
                frame_matrix = np.dot(frame_matrix, geometry.cartesian_to_homogeneous(geometry.axis_rotation_matrix(self.rotation, theta)))

            # Apply translation
            if self.has_translation:
                translation_vector = self.translation * mu
                frame_matrix = np.dot(frame_matrix, geometry.get_translation_matrix(translation_vector))

            return frame_matrix


class DHLink(Link):
    """Link in Denavit-Hartenberg representation.

    Parameters
    ----------
    name: str
        The name of the link
    bounds: tuple
        Optional : The bounds of the link. Defaults to None
    d: float
        offset along previous z to the common normal
    a: float
        length of the common normal (do not confuse with alpha)
        Assuming a revolute joint, this is the radius about previous z
    alpha: float
        angle about common normal, from old z axis to new z axis
    theta: float
        angle about previous z, from old x to new x
    use_symbolic_matrix: bool
        whether the transformation matrix is stored as Numpy array or as a Sympy symbolic matrix.
    convention: str
        The DH convention: "classic" (Denavit-Hartenberg, the default) or "modified" (Craig).
        With the classic convention, the link frame is Rz(theta) Tz(d) Tx(a) Rx(alpha).
        With the modified convention, the link frame is Rx(alpha) Tx(a) Rz(theta) Tz(d).

    Returns
    -------
    DHLink:
        The link object
    """

    def __init__(self, name=None, d=0, a=0, alpha=0, theta=0, bounds=None, use_symbolic_matrix=True, length=0, convention="classic"):
        Link.__init__(self, name=name, length=length, bounds=bounds)
        self.use_symbolic_matrix = use_symbolic_matrix
        self.d = d
        self.a = a
        self.alpha = alpha
        self.theta = theta
        if convention not in ("classic", "modified"):
            raise ValueError(f"Unknown DH convention: {convention}. Expected 'classic' or 'modified'")
        self.convention = convention
        self.joint_type = "revolute"

    def __repr__(self):
        return f"DH Link name={self.name} convention={self.convention} d={self.d} a={self.a} alpha={self.alpha} theta={self.theta} bounds={self.bounds}"

    def get_link_frame_matrix(self, parameters):
        """ Computes the homogeneous transformation matrix for this link. """
        theta = parameters
        ct = np.cos(theta + self.theta)
        st = np.sin(theta + self.theta)
        ca = np.cos(self.alpha)
        sa = np.sin(self.alpha)

        if self.convention == "classic":
            # Rz(theta) Tz(d) Tx(a) Rx(alpha)
            return np.array(((ct, -st * ca, st * sa, self.a * ct),
                             (st, ct * ca, -ct * sa, self.a * st),
                             (0, sa, ca, self.d),
                             (0, 0, 0, 1)))
        else:
            # Rx(alpha) Tx(a) Rz(theta) Tz(d)
            return np.array(((ct, -st, 0, self.a),
                             (st * ca, ct * ca, -sa, -sa * self.d),
                             (st * sa, ct * sa, ca, ca * self.d),
                             (0, 0, 0, 1)))


class OriginLink(Link):
    """The link at the origin of the robot"""
    def __init__(self):
        Link.__init__(self, name="Base link", length=1)
        self.has_rotation = False
        self.has_translation = False
        self.joint_type = "fixed"

    def get_rotation_axis(self):
        return [0, 0, 0, 1]

    def get_link_frame_matrix(self, theta):
        return np.eye(4)
