"""
This module implements the joints of a kinematic chain.

Every element of a chain is a :class:`Joint`: a fixed transformation (its origin), the motion of the joint, then an
optional fixed transformation after the motion. A joint is built from the description of a URDF joint (its
constructor), from Denavit-Hartenberg parameters (:meth:`Joint.from_dh`), or is the fixed joint at the base of a
chain (:meth:`Joint.origin`). :class:`BaseJoint` is the base class of the custom representations.

The transformation of a joint is precomputed when it is built, as four constant 4x4 matrices: for a joint value q,

    M(q) = W[0] + q * W[1] + sin(q) * W[2] + cos(q) * W[3]

(:attr:`Joint.coefficients`: ``W[k]`` multiplies, in that order, 1, q, sin(q) and cos(q); for a revolute joint
W[1] = 0, for a prismatic joint W[2] = W[3] = 0, for a fixed joint only W[0] is left). The kinematics then
only compute sin(q) and cos(q) and a weighted sum, for every joint of a chain at once.
"""

import itertools
import math
import warnings

import numpy as np

# Ikpy imports
from ikpy.utils import geometry

# Incremented on every change of the geometry of a joint, so that a chain knows when to restack the coefficients of
# its joints (see :meth:`ikpy.chain.Chain._coefficients`)
_geometry_generation = itertools.count()
geometry_generation = next(_geometry_generation)

# Incremented on every change of the geometry or the bounds of a joint, so that a chain knows when to check whether
# its JAX cache must be rebuilt (see :attr:`ikpy.chain.Chain.jax_cache`)
_joint_generation = itertools.count()
joint_generation = next(_joint_generation)


def _bump_generation():
    global geometry_generation, joint_generation
    geometry_generation = next(_geometry_generation)
    joint_generation = next(_joint_generation)


def _bump_joint_generation():
    global joint_generation
    joint_generation = next(_joint_generation)


def _frozen(array):
    """A read-only float copy: the geometry of a joint is changed by assigning its attributes, not in place"""
    array = np.array(array, dtype=float)
    array.setflags(write=False)
    return array


def _skew(axis):
    """The 4x4 homogeneous matrix of the cross product by ``axis``"""
    x, y, z = axis
    return np.array([[0, -z, y, 0], [z, 0, -x, 0], [-y, x, 0, 0], [0, 0, 0, 0]], dtype=float)


class BaseJoint:
    """
    The base class of the joints of a chain.

    Subclass it for a representation of your own, implementing :meth:`get_frame_matrix`: the chain then computes
    its kinematics joint by joint, calling it, rather than with the precomputed coefficients of :class:`Joint`.

    Parameters
    ----------
    name: string
        The name of the joint
    length: float
        The length of the joint, used by the plots
    bounds: tuple
        Optional : The bounds of the joint value. Defaults to None, no bound
    is_final: bool
        Unused by IKPy, kept for compatibility with the subclasses written for former versions. Defaults to False

    Attributes
    ----------
    has_rotation: bool
        Whether the joint provides a rotation
    length: float
        Length of the joint
    """

    def __init__(self, name, length, bounds=None, is_final=False):
        self.bounds = bounds
        self.name = name
        self.length = length
        self.axis_length = length
        self.is_final = is_final
        self.has_rotation = False
        self.has_translation = False
        self.joint_type = None
        # Mimic relation (URDF "mimic" element)
        self.mimic_joint = None
        self.mimic_multiplier = 1.0
        self.mimic_offset = 0.0

    @property
    def bounds(self):
        """The (lower, upper) limits of the joint value, as a tuple"""
        return self._bounds

    @bounds.setter
    def bounds(self, bounds):
        if bounds is None:
            self._bounds = (-np.inf, np.inf)
        else:
            lower, upper = bounds
            self._bounds = (lower, upper)
        _bump_joint_generation()

    def __repr__(self):
        return f"{type(self).__name__} name={self.name} bounds={self.bounds}"

    def get_rotation_axis(self):
        """

        Returns
        -------
        coords:
            coordinates of the rotation axis in the frame of the joint

        """
        # Defaults to None
        raise ValueError("This joint doesn't have a rotation axis")

    def get_frame_matrix(self, q):
        """
        Return the 4x4 frame of the joint relative to the previous one, for the joint value `q`

        Parameters
        ----------
        q: float
            The value of the joint

        Note
        ----
        q is an angle for a rotation, and the value of other one-dimensional actuators (ex: a displacement for a
        prismatic joint)
        """
        if type(self).get_link_frame_matrix is not BaseJoint.get_link_frame_matrix:
            # A subclass written before IKPy 5.0, which only implements the former name
            warnings.warn(f"{type(self).__name__} implements get_link_frame_matrix, which is deprecated since IKPy 5.0 and will be removed in IKPy 6.0: "
                          "implement get_frame_matrix instead", DeprecationWarning, stacklevel=2)
            return self.get_link_frame_matrix(q)
        raise NotImplementedError

    def get_link_frame_matrix(self, q):
        """Deprecated since IKPy 5.0, removed in IKPy 6.0: use :meth:`get_frame_matrix`"""
        warnings.warn("get_link_frame_matrix is deprecated since IKPy 5.0 and will be removed in IKPy 6.0: use get_frame_matrix instead",
                      DeprecationWarning, stacklevel=2)
        if type(self).get_frame_matrix is BaseJoint.get_frame_matrix:
            # Neither name is implemented: calling get_frame_matrix would come back here
            raise NotImplementedError
        return self.get_frame_matrix(q)


class Joint(BaseJoint):
    """A joint of a kinematic chain: a fixed origin, the motion of the joint, then an optional fixed transformation

    The frame of the joint, relative to the previous one, is ``T(origin_translation) R(origin_rotation) J(q) P``,
    with ``J(q)`` the rotation by ``q`` about ``rotation`` (revolute and continuous joints), the translation by
    ``q`` along ``translation`` (prismatic joints) or the identity (fixed joints), and ``P`` the
    ``post_transform`` (the identity by default).

    The constructor takes the description of a URDF joint: the origin is its ``<origin>``. The post transform only
    serves the descriptions where a fixed transformation comes after the motion, as the classic
    Denavit-Hartenberg convention: see :meth:`from_dh`. :meth:`origin` builds the fixed joint at the base of a chain.

    Parameters
    ----------
    name: str
        The name of the joint
    origin_translation: numpy.array
        The translation of the origin, (3,)
    origin_orientation: numpy.array
        The orientation of the origin, as roll, pitch, yaw angles (the ``rpy`` of a URDF ``<origin>``). Give either
        this or `origin_rotation`. Defaults to no rotation
    rotation: numpy.array
        The rotation axis of a revolute or continuous joint, (3,)
    translation: numpy.array
        The translation axis of a prismatic joint, (3,)
    bounds: tuple
        The bounds of the joint value. Defaults to (-inf, inf)
    angle_representation: str
        Only "rpy" is supported
    use_symbolic_matrix: bool
        Ignored: the transformation is always precomputed, without sympy
    joint_type: str
        "revolute", "continuous", "prismatic" or "fixed"
    mimic_joint: str
        The name of the joint mimicked by this one, which then takes the value
        ``mimic_multiplier * master + mimic_offset``
    mimic_multiplier: float
    mimic_offset: float
    origin_rotation: numpy.array
        The orientation of the origin, as a 3x3 rotation matrix. Give either this or `origin_orientation`
    post_transform: numpy.array
        A fixed 4x4 transformation applied after the motion of the joint. Defaults to the identity
    """

    #: The Denavit-Hartenberg convention of a joint built by :meth:`from_dh` ("classic" or "modified"), None otherwise.
    #: Such a joint also keeps its parameters ``d``, ``a``, ``alpha`` and ``theta``, shown by its repr
    convention = None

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
                 origin_rotation: np.ndarray | None = None,
                 post_transform: np.ndarray | None = None,
                 ):
        BaseJoint.__init__(self, name=name, bounds=bounds, length=math.hypot(*(float(x) for x in origin_translation)))
        if angle_representation != "rpy":
            raise ValueError(f"Unknown angle representation: {angle_representation}")
        self.use_symbolic_matrix = use_symbolic_matrix
        self._coefficients = None
        self.origin_translation = origin_translation
        if origin_orientation is not None and origin_rotation is not None:
            raise ValueError("Give either origin_orientation or origin_rotation, not both")
        if origin_rotation is not None:
            self.origin_rotation = origin_rotation
        else:
            self.origin_orientation = [0, 0, 0] if origin_orientation is None else origin_orientation
        self.post_transform = post_transform

        self.has_rotation = rotation is not None
        self.has_translation = translation is not None
        self.rotation = rotation
        self.translation = translation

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

    # ------------------------------------------------------------------ geometry
    def _changed(self):
        self._coefficients = None
        _bump_generation()

    @property
    def origin_translation(self):
        """The translation of the origin of the joint, (3,)"""
        return self._origin_translation

    @origin_translation.setter
    def origin_translation(self, vector):
        vector = _frozen(vector)
        if vector.shape != (3,):
            raise ValueError(f"origin_translation must be a vector of 3 values, got shape {vector.shape}")
        self._origin_translation = vector
        self._changed()

    @property
    def origin_rotation(self):
        """The orientation of the origin of the joint, as a 3x3 rotation matrix"""
        return self._origin_rotation

    @origin_rotation.setter
    def origin_rotation(self, matrix):
        matrix = _frozen(matrix)
        if matrix.shape != (3, 3):
            raise ValueError(f"origin_rotation must be a 3x3 matrix, got shape {matrix.shape}")
        self._origin_rotation = matrix
        self._origin_orientation = None
        self._changed()

    @property
    def origin_orientation(self):
        """The orientation of the origin of the joint, as roll, pitch, yaw angles (computed from the rotation matrix if needed)"""
        if self._origin_orientation is None:
            self._origin_orientation = _frozen(geometry.rotation_matrix_to_rpy(self._origin_rotation))
        return self._origin_orientation

    @origin_orientation.setter
    def origin_orientation(self, angles):
        angles = _frozen(angles)
        self.origin_rotation = geometry.rpy_matrix(*angles)
        self._origin_orientation = angles

    @property
    def post_transform(self):
        """The fixed 4x4 transformation applied after the motion of the joint, or None for the identity"""
        return self._post_transform

    @post_transform.setter
    def post_transform(self, matrix):
        if matrix is not None:
            matrix = _frozen(matrix)
            if matrix.shape != (4, 4):
                raise ValueError(f"post_transform must be a 4x4 matrix, got shape {matrix.shape}")
        self._post_transform = matrix
        self._changed()

    @property
    def rotation(self):
        """The rotation axis of a revolute or continuous joint, or None"""
        return self._rotation

    @rotation.setter
    def rotation(self, axis):
        self._rotation = None if axis is None else _frozen(axis)
        self._changed()

    @property
    def translation(self):
        """The translation axis of a prismatic joint, or None"""
        return self._translation

    @translation.setter
    def translation(self, axis):
        self._translation = None if axis is None else _frozen(axis)
        self._changed()

    @property
    def origin_matrix(self):
        """The 4x4 transformation of the origin, before the motion of the joint"""
        return geometry.to_transformation_matrix(self.origin_translation, self.origin_rotation)

    @property
    def coefficients(self):
        """The precomputed transformation of the joint, a (4, 4, 4) array W

        For a joint value q, the frame of the joint is ``W[0] + q * W[1] + sin(q) * W[2] + cos(q) * W[3]``:
        ``coefficients[k]`` is the 4x4 matrix multiplying, in that order, 1, q, sin(q) and cos(q).
        """
        if self._coefficients is None:
            self._coefficients = _frozen(self._compute_coefficients())
        return self._coefficients

    def _compute_coefficients(self):
        before = self.origin_matrix
        after = np.eye(4) if self.post_transform is None else self.post_transform
        W = np.zeros((4, 4, 4))
        if self.has_rotation:
            # Rodrigues: J(q) = I + sin(q) K + (1 - cos(q)) K^2 = (I + K^2) + sin(q) K + cos(q) (-K^2)
            axis = self.rotation / np.linalg.norm(self.rotation)
            K = _skew(axis)
            K2 = K @ K
            W[0] = before @ (np.eye(4) + K2) @ after
            W[2] = before @ K @ after
            W[3] = -before @ K2 @ after
        elif self.has_translation:
            # J(q) = I + q P, with P the translation by the axis
            P = np.zeros((4, 4))
            P[:3, 3] = self.translation
            W[0] = before @ after
            W[1] = before @ P @ after
        else:
            W[0] = before @ after
        return W

    # ------------------------------------------------------------------ kinematics
    def __repr__(self):
        if self.convention is not None:
            return f"DH Joint name={self.name} convention={self.convention} d={self.d} a={self.a} alpha={self.alpha} theta={self.theta} bounds={self.bounds}"
        return (f"""Joint {self.name} :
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
            raise ValueError("This joint doesn't provide a rotation")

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
            raise ValueError("This joint doesn't provide a translation")

    def get_frame_matrix(self, q):
        """The 4x4 frame of the joint relative to the previous one, for the joint value `q`"""
        q = 0.0 if q is None else float(q)
        W = self.coefficients
        return W[0] + q * W[1] + np.sin(q) * W[2] + np.cos(q) * W[3]

    # ------------------------------------------------------------------ other descriptions
    @classmethod
    def from_dh(cls, name=None, d=0, a=0, alpha=0, theta=0, bounds=None, use_symbolic_matrix=True, length=0, convention="classic"):
        """A revolute joint described by its Denavit-Hartenberg parameters

        The joint rotates about z by the joint value, added to `theta`. With the modified convention, the joint is
        an origin ``Rx(alpha) Tx(a) Rz(theta) Tz(d)`` then the rotation about z; with the classic one, an origin
        ``Tz(d) Rz(theta)``, the rotation about z, then the post transform ``Tx(a) Rx(alpha)``.

        The arguments come in the order of the former ``ikpy.link.DHLink``, so that ``DHLink(`` can be replaced by
        ``Joint.from_dh(`` in a call, positional arguments included.

        Parameters
        ----------
        name: str
            The name of the joint
        d: float
            offset along previous z to the common normal
        a: float
            length of the common normal (do not confuse with alpha)
            Assuming a revolute joint, this is the radius about previous z
        alpha: float
            angle about common normal, from old z axis to new z axis
        theta: float
            angle about previous z, from old x to new x
        bounds: tuple
            Optional : The bounds of the joint. Defaults to None
        use_symbolic_matrix: bool
            Ignored: the transformation is always precomputed, without sympy
        length: float
            The length of the joint, used by the plots
        convention: str
            The DH convention: "classic" (Denavit-Hartenberg, the default) or "modified" (Craig).
            With the classic convention, the frame of the joint is Rz(theta) Tz(d) Tx(a) Rx(alpha).
            With the modified convention, the frame of the joint is Rx(alpha) Tx(a) Rz(theta) Tz(d).

        Returns
        -------
        Joint:
            The joint, which keeps `d`, `a`, `alpha`, `theta` and `convention` as attributes
        """
        if convention not in ("classic", "modified"):
            raise ValueError(f"Unknown DH convention: {convention}. Expected 'classic' or 'modified'")
        Tz = geometry.homogeneous_translation_matrix(0, 0, d)
        Tx = geometry.homogeneous_translation_matrix(a, 0, 0)
        Rz = geometry.cartesian_to_homogeneous(geometry.rz_matrix(theta))
        Rx = geometry.cartesian_to_homogeneous(geometry.rx_matrix(alpha))
        if convention == "classic":
            # Rz(q + theta) Tz(d) Tx(a) Rx(alpha) = [Tz(d) Rz(theta)] Rz(q) [Tx(a) Rx(alpha)], Tz commuting with Rz
            origin, post = Tz @ Rz, Tx @ Rx
        else:
            # Rx(alpha) Tx(a) Rz(q + theta) Tz(d) = [Rx(alpha) Tx(a) Rz(theta) Tz(d)] Rz(q)
            origin, post = Rx @ Tx @ Rz @ Tz, None
        joint = cls(name=name, origin_translation=origin[:3, 3], origin_rotation=origin[:3, :3],
                    rotation=[0, 0, 1], bounds=bounds, use_symbolic_matrix=use_symbolic_matrix,
                    joint_type="revolute", post_transform=post)
        joint.length = length
        joint.axis_length = length
        joint.d = d
        joint.a = a
        joint.alpha = alpha
        joint.theta = theta
        joint.convention = convention
        return joint

    @classmethod
    def origin(cls):
        """The fixed joint at the base of a chain, the identity, named "Base link"

        The parsers (:meth:`ikpy.chain.Chain.from_urdf_file`...) start the chains with it.
        """
        joint = cls(name="Base link", origin_translation=[0, 0, 0], joint_type="fixed")
        joint.length = 1
        joint.axis_length = 1
        return joint
