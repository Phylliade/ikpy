"""
This module implements the Chain class.
"""
import json
import os
import warnings

import numpy as np

from . import inverse_kinematics as ik
from . import joint as joint_lib
from . import logs
from .bvh import BVH
from .mjcf import MJCF

# IKPY imports
from .urdf import URDF

# Check for JAX availability
try:
    from . import jax_backend
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


# Default of the deprecated symbolic argument, to tell whether the caller gave it
_NOT_GIVEN = object()


def _symbolic_argument(symbolic):
    """Warn when the deprecated symbolic argument is given, and return the value to pass on to the parsers"""
    if symbolic is _NOT_GIVEN:
        return True
    warnings.warn("The symbolic argument is ignored since IKPy 5.0, the kinematics are always precomputed, without sympy: "
                  "it will be removed in a future version", DeprecationWarning, stacklevel=3)
    return symbolic


def _renamed_argument(old_name, old_value, new_name, new_value, stacklevel=3):
    """The value of an argument renamed in IKPy 5.0, given either under its new name or, with a DeprecationWarning,
    under its former one (`old_value` is _NOT_GIVEN when it was not given)"""
    if old_value is _NOT_GIVEN:
        return new_value
    if new_value is not None:
        raise TypeError(f"Give {new_name} or {old_name}, its deprecated former name, not both")
    warnings.warn(f"The {old_name} argument is deprecated since IKPy 5.0 and will be removed in IKPy 6.0: use {new_name} instead",
                  DeprecationWarning, stacklevel=stacklevel)
    return old_value


def _resolve_joints_mask_argument(joints_mask, active_joints_mask, active_links_mask, stacklevel=3):
    """Resolve the joints_mask argument and its deprecated former names (active_joints_mask, active_links_mask)"""
    given = [
        name for name, value in (
            ("joints_mask", joints_mask),
            ("active_joints_mask", active_joints_mask),
            ("active_links_mask", active_links_mask),
        )
        if value is not _NOT_GIVEN and not (name == "joints_mask" and value is None)
    ]
    if len(given) > 1:
        raise TypeError(f"Give only one of {', '.join(given[:-1])} or {given[-1]}")
    if active_joints_mask is not _NOT_GIVEN:
        warnings.warn(
            "The active_joints_mask argument is deprecated since IKPy 5.1 and will be removed in IKPy 6.0: "
            "use joints_mask instead",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return active_joints_mask
    if active_links_mask is not _NOT_GIVEN:
        warnings.warn(
            "The active_links_mask argument is deprecated since IKPy 5.0 and will be removed in IKPy 6.0: "
            "use joints_mask instead",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return active_links_mask
    return joints_mask


def _deprecated_name(old_name, new_name):
    warnings.warn(f"Chain.{old_name} is deprecated since IKPy 5.0 and will be removed in IKPy 6.0: use Chain.{new_name} instead",
                  DeprecationWarning, stacklevel=3)


def _joint_values(joints):
    """The joint values as a float array, a None (the value of a fixed joint in old code) counting as 0"""
    values = np.array(joints, dtype=float)
    if np.isnan(values).any():
        # numpy reads None as nan: only the None become 0, a genuine nan stays
        values = np.array([0.0 if value is None else value for value in joints], dtype=float)
    return values


def _is_bool(value):
    return isinstance(value, (bool, np.bool_))


def _parse_joints_mask(joints_mask, joints):
    """Split a joints_mask into the active joints and the values of the held ones

    Returns
    -------
    numpy.array, numpy.array
        The boolean mask of the active joints, and the value of every held joint (NaN for the other joints)
    """
    active = np.zeros(len(joints), dtype=bool)
    fixed_values = np.full(len(joints), np.nan)
    legacy = []
    for index, value in enumerate(joints_mask):
        if value is None:
            if joints[index].mimic_joint is None:
                raise ValueError(
                    f"None in joints_mask is only for mimic joints (whose value is derived from another joint), "
                    f"got None for joint {joints[index].name} (index: {index}). "
                    f"Give True for an active joint or a number to hold it at that value"
                )
        elif _is_bool(value):
            if value:
                active[index] = True
            else:
                legacy.append(index)
        elif isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
            fixed_values[index] = float(value)
        else:
            raise ValueError(f"The joints_mask takes True for an active joint, a number for a held one, or None for a mimic joint, got {value!r} for joint {joints[index].name} (index: {index})")
    if not active.any() and not np.isnan(fixed_values).all():
        raise ValueError(f"The joints_mask {list(joints_mask)} has no active joint: an active joint is True, a number holds the joint at that value (1 is not True)")
    if legacy:
        warnings.warn(f"False in the joints_mask is deprecated (joints {[joints[index].name for index in legacy]}): give the value at which to hold the joint instead, e.g. 0 (or None for a mimic joint). With False, the value is read from the starting point of the inverse kinematics", FutureWarning, stacklevel=3)
    for index in np.flatnonzero(~np.isnan(fixed_values)):
        lower, upper = joints[index].bounds
        if not lower <= fixed_values[index] <= upper:
            warnings.warn(f"Joint {joints[index].name} (index: {index}) is held at {fixed_values[index]}, outside of its bounds {joints[index].bounds}")
    return active, fixed_values


def _is_unbounded_prismatic(joint):
    return joint.joint_type == "prismatic" and not np.all(np.isfinite(joint.bounds))


def _default_joints_mask(joints, skip_unbounded_warning_for=()):
    """The joints_mask of a chain created without one: every joint active, except the fixed joints, held at 0,
    and the prismatic joints without a bound, held at 0 clipped to their bounds

    Returns
    -------
    numpy.array, numpy.array
        The boolean mask of the active joints, and the value of every held joint (NaN for the other joints)
    """
    held = np.array([joint.joint_type == "fixed" or _is_unbounded_prismatic(joint) for joint in joints], dtype=bool)
    unbounded = [joint.name for index, joint in enumerate(joints)
                 if _is_unbounded_prismatic(joint) and index not in skip_unbounded_warning_for]
    if unbounded:
        warnings.warn(f"The prismatic joints {unbounded} have no bound on one side or both, so they are held at 0, clipped to their bounds: give them bounds to move them", stacklevel=4)
    values = [float(np.clip(0.0, *joint.bounds)) if _is_unbounded_prismatic(joint) else 0.0 for joint in joints]
    return ~held, np.where(held, values, np.nan)


def _expand_joints_mask_dict(mask_dict, joints):
    """Expand a dict ``{joint_name_or_index: mask_value}`` on top of the default mask of the chain

    Returns
    -------
    list, set[int]
        The full mask list and the set of joint indices explicitly given in `mask_dict`
    """
    indices_by_name = {}
    for index, joint in enumerate(joints):
        indices_by_name.setdefault(joint.name, []).append(index)
    n_joints = len(joints)
    overrides = {}
    for key, value in mask_dict.items():
        if isinstance(key, str):
            matches = indices_by_name.get(key)
            if not matches:
                raise ValueError(f"Unknown joint {key!r} in joints_mask. Available joints: {[joint.name for joint in joints]}")
            if len(matches) > 1:
                raise ValueError(f"Joint name {key!r} appears at several indices ({matches}) in the chain: use its integer index in joints_mask")
            index = matches[0]
        elif isinstance(key, (int, np.integer)) and not _is_bool(key):
            index = int(key)
            if index < 0:
                index += n_joints
            if not 0 <= index < n_joints:
                raise IndexError(f"Joint index {key} in joints_mask is out of range for a chain of {n_joints} joints")
        else:
            raise TypeError(f"Keys of a joints_mask dict must be joint names (str) or indices (int), got {key!r}")
        overrides[index] = value

    active, fixed_values = _default_joints_mask(joints, skip_unbounded_warning_for=overrides)
    mask = [
        None if joint.mimic_joint is not None else (True if is_active else float(value))
        for is_active, value, joint in zip(active, fixed_values, joints)
    ]
    for index, value in overrides.items():
        mask[index] = value
    return mask, set(overrides)


def _mask_bytes(mask):
    """The active mask as immutable bool bytes, avoiding a copy when it is already a bool ndarray"""
    if type(mask) is np.ndarray and mask.dtype == bool:
        return mask.tobytes()
    return np.asarray(mask, dtype=bool).tobytes()


def _same_jax_inputs(old, new):
    """Whether a JAX cache built from the inputs ``old`` still matches those of the chain, ``new`` (see
    :meth:`Chain._jax_inputs`): the same coefficient arrays, bounds and active mask. The coefficients are compared by
    identity, not only with ``ikpy.joint.joint_generation``, which counts the edits of every chain: an edit of another
    chain must not recompile this one"""
    old_coefficients, old_bounds, old_mask = old
    new_coefficients, new_bounds, new_mask = new
    return (old_mask == new_mask and old_bounds == new_bounds
            and all(a is b for a, b in zip(old_coefficients, new_coefficients)))


class Chain:
    """The base Chain class

    Parameters
    ----------
    joints: list[ikpy.joint.Joint]
        List of the joints of the chain
    joints_mask: list or dict
        Controls which joints are moved by the inverse kinematics and which are held. Can be given either as:

        * a list, one element per joint: ``True`` for an active joint, a number for a held joint (stays at that
          value), or ``None`` for a mimic joint (value derived from its master);
        * a dict mapping joint names (or integer indices) to ``True`` or a held value, overriding only those
          joints on top of the default mask (e.g. ``{"r_shoulder_x": 0.3}``).

        An active prismatic joint must have finite bounds, and an active joint cannot have equal lower and upper
        bounds. Defaults to every joint active, except the fixed joints and the prismatic joints without a bound
        (held at 0, clipped to their bounds) and the mimic joints (``None``); the resulting mask is
        :attr:`joints_mask`, which can be edited and given back.
        ``False`` (an inactive joint whose value is read from the starting point) is deprecated: give the value
        instead (or ``None`` for a mimic joint).
    name: str
        The name of the Chain
    urdf_metadata
        Technical attribute
    jax_precompile: bool
        If True (default), the forward kinematics of the JAX backend are compiled when the backend is first used.
        If False, they are compiled on their first call. Either way, the inverse kinematics of the JAX backend are
        compiled on their first call, for each mode (orientation mode, weighted, multi-start, scipy solver): see
        :class:`ikpy.jax_backend.JaxKinematicsCache`
    links: list
        Deprecated since IKPy 5.0, removed in IKPy 6.0: the former name of `joints`
    active_joints_mask: list
        Deprecated since IKPy 5.1, removed in IKPy 6.0: the former name of `joints_mask`
    active_links_mask: list
        Deprecated since IKPy 5.0, removed in IKPy 6.0: the former name of `joints_mask`

    Attributes
    ----------
    joints: list[ikpy.joint.Joint]
        The joints of the chain
    active_joints_mask: numpy.array
        Boolean, one element per joint: whether the inverse kinematics move the joint. The form given to the
        constructor is :attr:`joints_mask`
    fixed_values: numpy.array
        The value of each held joint, NaN for the other joints
    mimic_dependencies: list
        The joints whose value is derived from another joint of the chain (URDF ``mimic``), as tuples
        ``(index, master_index, multiplier, offset)``: the joint at `index` takes the value
        ``multiplier * joints[master_index] + offset``, whatever is given for it. Ordered so that a master comes
        before the joints mimicking it. Empty for a chain without mimic joints
    """
    def __init__(self, joints=None, joints_mask=None, name="chain", urdf_metadata=None, jax_precompile=True, **kwargs):
        joints = _renamed_argument("links", kwargs.pop("links", _NOT_GIVEN), "joints", joints)
        if joints is None:
            raise TypeError("Chain() missing the required argument: 'joints'")
        joints_mask = _resolve_joints_mask_argument(
            joints_mask,
            kwargs.pop("active_joints_mask", _NOT_GIVEN),
            kwargs.pop("active_links_mask", _NOT_GIVEN),
        )
        if kwargs:
            unexpected = ", ".join(repr(key) for key in sorted(kwargs))
            raise TypeError(f"Chain() got unexpected keyword argument(s): {unexpected}")
        self.name = name
        self.joints = joints
        self._length = sum([joint.length for joint in joints])
        # Avoid length of zero in a joint
        for (index, joint) in enumerate(self.joints):
            if joint.length == 0:
                joint.axis_length = self.joints[index - 1].axis_length
        # Optional argument
        self._urdf_metadata = urdf_metadata

        # JAX backend cache (lazily initialized), its inputs (see _jax_inputs) and the joint_generation then
        self._jax_cache = None
        self._jax_cache_inputs = None
        self._jax_cache_generation = None
        self._jax_precompile = jax_precompile

        # Build the boolean active mask and held values
        explicit_indices = None
        if isinstance(joints_mask, dict):
            expanded_mask, explicit_indices = _expand_joints_mask_dict(joints_mask, self.joints)
            self.active_joints_mask, self.fixed_values = _parse_joints_mask(expanded_mask, self.joints)
        elif joints_mask is not None:
            if len(joints_mask) != len(self.joints):
                raise ValueError(f"Your joints mask length of {len(joints_mask)} is different from the number of your joints, which is {len(self.joints)}")
            self.active_joints_mask, self.fixed_values = _parse_joints_mask(joints_mask, self.joints)
        else:
            self.active_joints_mask, self.fixed_values = _default_joints_mask(self.joints)

        # The last joint is usually the end effector, which is not meant to be an optimization variable. Only warn,
        # without overriding: it can also be a genuine joint, e.g. in a chain without a tip link. As for mimic
        # joints below, the default mask stays silent, and a fixed last joint is already reported by the next check.
        last_explicit = joints_mask is not None and (explicit_indices is None or (len(self.joints) - 1) in explicit_indices)
        if last_explicit and self.active_joints_mask[-1] and self.joints[-1].joint_type != "fixed":
            warnings.warn(f"The last joint {self.joints[-1].name} (index: {len(self.joints) - 1}) is set as active in the joints_mask. The last joint is usually the end effector, which is not meant to be active: check that this is intended")

        # Check that none of the active joints are fixed
        for joint_index, (joint_active, joint) in enumerate(zip(self.active_joints_mask, self.joints)):
            if joint.joint_type == "fixed" and joint_active:
                warnings.warn(f"Joint {joint.name} (index: {joint_index}) is of type 'fixed' but set as active in the joints_mask. In practice, this fixed joint doesn't provide any transformation so is as it were inactive")

        # Mimic joints are dependent: a mimicking joint is not a degree of freedom of the robot, its value is
        # derived from its master joint (see _resolve_mimic_dependencies). So it is never active, i.e. never an
        # optimization variable, whether its master is in the chain or not. With the default mask this is
        # silent; it is only worth a warning when the user explicitly asked for the joint to be active.
        self.mimic_dependencies, orphan_mimics = self._resolve_mimic_dependencies()
        for index in [dependency[0] for dependency in self.mimic_dependencies] + orphan_mimics:
            if self.active_joints_mask[index]:
                if joints_mask is not None and (explicit_indices is None or index in explicit_indices):
                    warnings.warn(f"Joint {self.joints[index].name} (index: {index}) mimics joint {self.joints[index].mimic_joint} but is set as active in the joints_mask: a mimicking joint is never active, its value is derived from its master joint. Overriding and setting to None")
                self.active_joints_mask[index] = False
            elif not np.isnan(self.fixed_values[index]):
                warnings.warn(f"Joint {self.joints[index].name} (index: {index}) mimics joint {self.joints[index].mimic_joint} but is held at {self.fixed_values[index]} in the joints_mask: a mimicking joint takes the value derived from its master joint. Ignoring the given value")
                self.fixed_values[index] = np.nan
        self._tighten_mimic_master_bounds()

        # A prismatic joint without a bound is either the position of the robot in the world (e.g. the root of a
        # BVH skeleton) or a missing limit: it is not meant to be moved by the inverse kinematics, and leaves no
        # range to draw starting points from. Checked after the bounds of the mimic masters are tightened.
        unbounded = [joint.name for joint, active in zip(self.joints, self.active_joints_mask) if active and _is_unbounded_prismatic(joint)]
        if unbounded:
            raise ValueError(f"The prismatic joints {unbounded} are active without a bound on one side or both: give them bounds, or hold them in the joints_mask with a number, e.g. 0")

        # An active joint whose lower and upper bounds are equal cannot move: hold it in joints_mask instead.
        ik.check_active_bounds(self)

    def _resolve_mimic_dependencies(self):
        """Resolve the mimic relations of the chain's joints

        Returns
        -------
        dependencies: list of (index, master_index, multiplier, offset)
            The joint at `index` takes the value
            `multiplier * joints[master_index] + offset`. The entries are
            ordered so that a master always comes before the joints
            mimicking it, which also handles a joint mimicking another
            mimicking joint.
        orphans: list of int
            The indices of the mimicking joints whose master is not part of
            this chain (the fingers of a gripper are typically siblings, so
            a chain to one finger never contains the other). Their value
            cannot be derived: it is the one given in the joints vector,
            like for any inactive joint. A warning says so.
        """
        index_by_name = {}
        for index, joint in enumerate(self.joints):
            index_by_name.setdefault(joint.name, index)

        relations = {}
        orphans = []
        for index, joint in enumerate(self.joints):
            master_name = joint.mimic_joint
            if master_name is None:
                continue
            if master_name == joint.name:
                raise ValueError(f"Joint {joint.name} mimics itself")
            if master_name not in index_by_name:
                warnings.warn(f"Joint {joint.name} mimics joint {master_name}, which is not part of this chain: its value cannot be derived, it is kept inactive and takes the value given in the joints vector")
                orphans.append(index)
                continue
            relations[index] = (index_by_name[master_name], joint.mimic_multiplier, joint.mimic_offset)

        ordered = []
        resolved = set()
        pending = dict(relations)
        while pending:
            progressed = False
            for index in list(pending):
                master_index, multiplier, offset = pending[index]
                if master_index not in relations or master_index in resolved:
                    ordered.append((index, master_index, multiplier, offset))
                    resolved.add(index)
                    del pending[index]
                    progressed = True
            if not progressed:
                raise ValueError(f"Circular mimic relation between joints: {[self.joints[index].name for index in pending]}")
        return ordered, orphans

    def _tighten_mimic_master_bounds(self):
        """Narrow the bounds of each master joint so that the joints mimicking it stay within their own limits

        The optimizer only sees the master, so the limits of a mimicking joint would otherwise be ignored:
        with ``value = multiplier * master + offset`` they translate into ``master`` within
        ``[(lower - offset) / multiplier, (upper - offset) / multiplier]`` (swapped for a negative multiplier).
        The dependencies are walked from the last to the first, so that the limits of a joint mimicking
        another mimicking joint reach the root master.
        """
        for (index, master_index, multiplier, offset) in reversed(self.mimic_dependencies):
            if multiplier == 0:
                # The mimicking joint is constant, it says nothing about its master
                continue
            lower, upper = self.joints[index].bounds
            lower, upper = (lower - offset) / multiplier, (upper - offset) / multiplier
            if multiplier < 0:
                lower, upper = upper, lower
            master = self.joints[master_index]
            new_bounds = (max(master.bounds[0], lower), min(master.bounds[1], upper))
            if new_bounds[0] > new_bounds[1]:
                warnings.warn(f"The limits of joint {master.name} and of joint {self.joints[index].name}, which mimics it, cannot both be satisfied: the limits of {self.joints[index].name} are ignored")
                continue
            if new_bounds != tuple(master.bounds):
                logs.logger.info(f"Bounds of joint {master.name} narrowed to {new_bounds} by the limits of joint {self.joints[index].name}, which mimics it")
                master.bounds = new_bounds

    def _derive_mimic_joints(self, joints):
        """Set each mimicking joint to ``multiplier * master + offset``, in place, and return the joints"""
        for (index, master_index, multiplier, offset) in self.mimic_dependencies:
            joints[index] = multiplier * joints[master_index] + offset
        return joints

    def __repr__(self):
        return f"Kinematic chain name={self.name} joints={[joint.name for joint in self.joints]} active_joints={self.active_joints_mask}"

    def __len__(self):
        return len(self.joints)

    @property
    def jax_cache(self):
        """
        Get or initialize the JAX kinematics cache.

        The cache is rebuilt, and so recompiled, when the geometry, the bounds or the active mask of the chain changed
        since it was built, as the NumPy backend follows these edits. An unchanged chain keeps its cache.

        Returns
        -------
        JaxKinematicsCache
            The JAX cache for this chain

        Raises
        ------
        ImportError
            If JAX is not installed
        """
        if not JAX_AVAILABLE:
            raise ImportError("JAX is not installed. Install it with: pip install jax jaxlib")

        generation = joint_lib.joint_generation
        mask_bytes = _mask_bytes(self.active_joints_mask)
        if (self._jax_cache is not None
                and self._jax_cache_generation == generation
                and self._jax_cache_inputs[2] == mask_bytes
                and len(self._jax_cache_inputs[0]) == len(self.joints)):
            return self._jax_cache

        inputs = self._jax_inputs(mask_bytes)
        if self._jax_cache is None or not _same_jax_inputs(self._jax_cache_inputs, inputs):
            cache = jax_backend.JaxKinematicsCache(self, precompile=self._jax_precompile)
            # Recorded once the cache is built, so that a failed build is tried again on the next use
            self._jax_cache, self._jax_cache_inputs = cache, inputs
        self._jax_cache_generation = generation

        return self._jax_cache

    def _jax_inputs(self, mask_bytes=None):
        """What the JAX cache copies from the chain: the coefficients of the joints, their bounds and the active mask.
        Checked only when ``ikpy.joint.joint_generation`` or the active mask changed since the last use. The
        coefficients are the arrays of :attr:`ikpy.joint.Joint.coefficients`, which a change of geometry replaces, so
        they are compared by identity."""
        coefficients = [joint.coefficients if isinstance(joint, joint_lib.Joint) else None for joint in self.joints]
        # As bytes, so that a NaN bound equals itself
        bounds = [np.asarray(joint.bounds, dtype=float).tobytes() for joint in self.joints]
        return coefficients, bounds, _mask_bytes(self.active_joints_mask) if mask_bytes is None else mask_bytes

    def forward_kinematics(self, joints: list, full_kinematics=False, backend: str = "numpy"):
        """Returns the transformation matrix of the forward kinematics

        Parameters
        ----------
        joints: list
            The list of the positions of each joint. Note : Inactive joints must be in the list. The value
            given for a joint mimicking another joint of the chain is ignored: it is derived from its master,
            see :attr:`mimic_dependencies`.
        full_kinematics: bool
            Return the transformation matrices of each joint
        backend: str
            The computational backend to use: "numpy" (default) or "jax".
            The JAX backend provides JIT compilation and automatic differentiation.

        Returns
        -------
        frame_matrix:
            The transformation matrix
        """
        if len(self.joints) != len(joints):
            raise ValueError(f"Your joints vector length is {len(joints)} but you have {len(self.joints)} joints")

        # Use JAX backend if requested
        if backend == "jax":
            return self.jax_cache.forward_kinematics(joints, full_kinematics=full_kinematics)

        # Default numpy implementation
        q = _joint_values(joints)
        if self.mimic_dependencies:
            # The dependent (mimic) joints take the value derived from their master, whatever was given for them
            q = self._derive_mimic_joints(q)
        frames = self._joint_frames(q)

        frame_matrix = frames[0]
        if full_kinematics:
            frame_matrixes = [frame_matrix]
            for frame in frames[1:]:
                frame_matrix = frame_matrix @ frame
                frame_matrixes.append(frame_matrix)
            return frame_matrixes
        for frame in frames[1:]:
            frame_matrix = frame_matrix @ frame
        return frame_matrix

    def _coefficients(self):
        """The precomputed transformations of the joints, stacked: (n_joints, 4, 4, 4), see :attr:`ikpy.joint.Joint.coefficients`

        Restacked when the geometry of a joint changed since the last call."""
        if getattr(self, "_coefficients_generation", None) != joint_lib.geometry_generation or len(self._stacked_coefficients) != len(self.joints):
            self._stacked_coefficients = np.stack([joint.coefficients for joint in self.joints])
            self._coefficients_generation = joint_lib.geometry_generation
        return self._stacked_coefficients

    def _forward_kinematics_and_jacobian(self, joints):
        """The frame of the end effector and its derivative with respect to each active joint

        Parameters
        ----------
        joints: numpy.array
            The values of all the joints, (n_joints,). The mimic joints are derived from their masters

        Returns
        -------
        frame: numpy.array
            The 4x4 frame of the end effector
        derivatives: numpy.array
            (n_active, 4, 4): the derivative of the frame with respect to each active joint, the joints mimicking it
            included
        """
        q = _joint_values(joints)
        if self.mimic_dependencies:
            q = self._derive_mimic_joints(q)
        frames = self._joint_frames(q)
        # d/dq of W[0] + q W[1] + sin(q) W[2] + cos(q) W[3]
        basis = np.stack([np.zeros_like(q), np.ones_like(q), np.cos(q), -np.sin(q)], axis=1)
        frame_derivatives = np.einsum("nk,nkij->nij", basis, self._coefficients())
        n_joints = len(frames)
        # The end effector is P[i] @ frames[i] @ S[i], with P the products before joint i and S the products after
        prefixes = np.empty_like(frames)
        suffixes = np.empty_like(frames)
        prefixes[0] = np.eye(4)
        for i in range(1, n_joints):
            prefixes[i] = prefixes[i - 1] @ frames[i - 1]
        suffixes[-1] = np.eye(4)
        for i in range(n_joints - 2, -1, -1):
            suffixes[i] = frames[i + 1] @ suffixes[i + 1]
        frame = prefixes[-1] @ frames[-1]
        derivatives = prefixes @ frame_derivatives @ suffixes
        # A mimicking joint moves with its master: dq_index / dq_master = multiplier. Walked from the last
        # dependency, so that a joint mimicking another mimicking joint reaches the root master
        for (index, master_index, multiplier, _) in reversed(self.mimic_dependencies):
            derivatives[master_index] = derivatives[master_index] + multiplier * derivatives[index]
        return frame, derivatives[self.active_joints_mask]

    def _all_precomputed(self):
        """Whether every joint is a :class:`ikpy.joint.Joint`, with precomputed coefficients. A joint of another class
        (a subclass of :class:`ikpy.joint.BaseJoint` implementing get_frame_matrix) is computed joint by joint"""
        return all(isinstance(joint, joint_lib.Joint) for joint in self.joints)

    def _joint_frames(self, q):
        """The frame of each joint relative to the previous one, for the joint values q: (n_joints, 4, 4)"""
        if not self._all_precomputed():
            return np.stack([np.asarray(joint.get_frame_matrix(value), dtype=float) for joint, value in zip(self.joints, q)])
        basis = np.stack([np.ones_like(q), q, np.sin(q), np.cos(q)], axis=1)
        return np.einsum("nk,nkij->nij", basis, self._coefficients())

    @staticmethod
    def _target_frame(target_position, target_orientation, orientation_mode):
        """Build the 4x4 target frame of inverse_kinematics. Returns (frame, no_position)"""
        frame_target = np.eye(4)

        # Compute orientation
        if orientation_mode is not None:
            if orientation_mode == "X":
                frame_target[:3, 0] = target_orientation
            elif orientation_mode == "Y":
                frame_target[:3, 1] = target_orientation
            elif orientation_mode == "Z":
                frame_target[:3, 2] = target_orientation
            elif orientation_mode == "all":
                frame_target[:3, :3] = target_orientation
            else:
                raise ValueError(f"Unknown orientation mode: {orientation_mode}")

        # Compute target
        if target_position is None:
            no_position = True
        else:
            no_position = False
            frame_target[:3, 3] = target_position

        return frame_target, no_position

    def inverse_kinematics(self, target_position=None, target_orientation=None, orientation_mode=None, backend: str = "numpy", **kwargs):
        """Computes the inverse kinematics on a target position and, optionally, orientation

        Parameters
        ----------
        target_position: numpy.array
            Vector of shape (3,): the target point, or None to target an orientation only
        target_orientation: numpy.array
            The target orientation: the targeted axis, a vector of shape (3,), for the "X", "Y" and "Z" modes, or
            the whole rotation, a 3x3 matrix, for the "all" mode
        orientation_mode: str
            Orientation to target. Choices:

            * None: No orientation
            * "X": Target the X axis
            * "Y": Target the Y axis
            * "Z": Target the Z axis
            * "all": Target the entire frame (i.e. the three axes)
        backend: str
            The computational backend to use: "numpy" (default) or "jax".
        kwargs:
            See :meth:`inverse_kinematics_frame`, initial_position, max_position_error and max_orientation_error
            included

        Returns
        -------
        numpy.array
            The value of each joint according to the target, of shape (n_joints,). The inactive joints are
            included.
        """
        ik.take_joint_motion_weight(kwargs)
        frame_target, no_position = self._target_frame(target_position, target_orientation, orientation_mode)
        kwargs.setdefault("_warning_stacklevel", 3)
        return self.inverse_kinematics_frame(target=frame_target, orientation_mode=orientation_mode, no_position=no_position, backend=backend, **kwargs)

    def sample_initial_positions(self, n_samples, seed=None, around=None, radius=None):
        """Draw starting points for the inverse kinematics, inside the joint limits

        See :func:`ikpy.inverse_kinematics.sample_initial_positions`. The result can be given as the
        `initial_position` of :meth:`inverse_kinematics`, which then keeps the best of the solutions reached
        from every point::

            starts = chain.sample_initial_positions(10, seed=0)

        `around` and `radius` are deprecated: give the values of the held joints in the active_joints_mask, and
        the starting points to keep as `initial_position` (a list of configurations, or a dict with ``points``)
        """
        return ik.sample_initial_positions(self, n_samples, seed=seed, around=around, radius=radius)

    @property
    def links(self):
        """The former name of joints, deprecated since IKPy 5.0 and removed in IKPy 6.0

        Use :attr:`joints` instead.
        """
        _deprecated_name("links", "joints")
        return self.joints

    @links.setter
    def links(self, joints):
        _deprecated_name("links", "joints")
        self.joints = joints

    @property
    def active_links_mask(self):
        """The former name of active_joints_mask, deprecated since IKPy 5.0 and removed in IKPy 6.0

        Use :attr:`active_joints_mask` instead.
        """
        _deprecated_name("active_links_mask", "active_joints_mask")
        return self.active_joints_mask

    @active_links_mask.setter
    def active_links_mask(self, mask):
        _deprecated_name("active_links_mask", "active_joints_mask")
        self.active_joints_mask = mask

    @property
    def links_mask(self):
        """The former name of joints_mask, deprecated since IKPy 5.0 and removed in IKPy 6.0

        Use :attr:`joints_mask` instead.
        """
        _deprecated_name("links_mask", "joints_mask")
        return self.joints_mask

    @property
    def joints_mask(self):
        """The mask of the chain, in the form given to the constructor

        ``True`` for an active joint, a number for a held joint, ``None`` for a mimic joint (whose value is derived
        from its master), or ``False`` for the deprecated inactive joints that read their value from the starting
        point.

        To change it, edit it and create the chain again with it (or pass a dict with only the joints to override)::

            mask = chain.joints_mask
            mask[4] = 0
            chain = Chain.from_urdf_file(urdf_file, joints_mask=mask)
        """
        return [
            True if active else (
                float(value) if not np.isnan(value) else (None if joint.mimic_joint is not None else False)
            )
            for active, value, joint in zip(self.active_joints_mask, self.fixed_values, self.joints)
        ]

    def _parse_starts(self, starts, name="initial_position"):
        """Read one configuration or several, mirroring the active_joints_mask

        An active joint takes a number, its starting value. A held joint takes False, or the number at which the
        active_joints_mask holds it, so that a previous solution or any full configuration (an output of the
        inverse kinematics) can be given back as it is. Another number for a held joint warns: the value of
        the mask is used.

        Returns
        -------
        numpy.array
            The configurations, of shape (n_joints,) or (n_starts, n_joints), with the values of the held joints
        """
        n_joints = len(self.joints)
        if isinstance(starts, np.ndarray) and starts.dtype.kind in "fiu":
            values = starts.astype(float)
            given_false = np.zeros(values.shape, dtype=bool)
        else:
            # Through object, not to lose False among numbers: np.array([False, 0.1]) is [0., 0.1]
            raw = np.asarray(starts, dtype=object)
            if raw.ndim not in (1, 2) or raw.shape[-1] != n_joints:
                values = raw
            else:
                if any(_is_bool(value) and value for value in raw.flat):
                    raise ValueError(f"{name} takes a number for an active joint and False for a held one, not True")
                given_false = np.vectorize(_is_bool, otypes=[bool])(raw)
                try:
                    values = np.where(given_false, 0.0, raw).astype(float)
                except (TypeError, ValueError):
                    raise ValueError(f"{name} must contain numbers, or False for the held joints, got {starts!r}") from None
        if values.ndim not in (1, 2) or values.shape[-1] != n_joints:
            raise ValueError(f"{name} must be a configuration of shape (n_joints,), an int, a dict, or an array of starting points of shape (n_starts, n_joints); got an array of shape {np.shape(values)} for {n_joints} joints")
        false_on_active = given_false[..., self.active_joints_mask]
        if false_on_active.any():
            names = [joint.name for joint, active in zip(self.joints, self.active_joints_mask) if active]
            raise ValueError(f"{name} gives False for the active joints {sorted({names[index] for index in np.argwhere(false_on_active)[:, -1]})}: they need a starting value")
        held = ~np.isnan(self.fixed_values)
        if held.any():
            given = values[..., held]
            # The value of the mask itself is fine: it is what a solution of the inverse kinematics holds there
            same_value = np.isfinite(given) & (np.abs(given - self.fixed_values[held]) <= 1e-12)
            other_number = ~given_false[..., held] & ~same_value
            if other_number.any():
                held_names = [joint.name for joint, is_held in zip(self.joints, held) if is_held]
                warnings.warn(f"{name} gives numbers for the held joints {sorted({held_names[index] for index in np.argwhere(other_number)[:, -1]})} "
                              f"that differ from the values of the active_joints_mask: the mask's values are used. Give False for them, or the mask's value", stacklevel=4)
            values[..., held] = self.fixed_values[held]
        return values

    def _as_mirror(self, configurations):
        """Configurations with False for the held joints, to be given back as initial_position without warning"""
        mirror = np.array(configurations, dtype=object)
        mirror[..., ~np.isnan(self.fixed_values)] = False
        return mirror

    def _resolve_initial_position(self, initial_position):
        """Turn the initial_position argument of the inverse kinematics into starting points

        Returns
        -------
        numpy.array
            A single starting point, of shape (n_joints,), or several, of shape (n_starts, n_joints)
        """
        if initial_position is None:
            held = ~np.isnan(self.fixed_values)
            return np.where(held, np.nan_to_num(self.fixed_values), 0.0)
        if isinstance(initial_position, (int, np.integer)) and not _is_bool(initial_position):
            return self.sample_initial_positions(int(initial_position))
        if isinstance(initial_position, dict):
            spec = dict(initial_position)
            unknown = set(spec) - {"points", "n", "seed", "around", "radius"}
            if unknown:
                raise ValueError(f"Unknown keys in initial_position: {sorted(unknown)}. Expected points, n, seed")
            points = spec.pop("points", None)
            if points is None or len(points) == 0:
                points = np.zeros((0, len(self.joints)))
            else:
                points = self._parse_starts(points, name="initial_position['points']")
                if points.ndim != 2:
                    raise ValueError(f"initial_position['points'] must be an array of shape (n_points, n_joints), got {points.shape} for {len(self.joints)} joints")
            n_samples = spec.pop("n", 0)
            sampled = self.sample_initial_positions(n_samples, **spec) if n_samples > 0 else np.zeros((0, len(self.joints)))
            starts = np.concatenate([points, sampled])
            if len(starts) == 0:
                raise ValueError("initial_position gives no starting point: add n (points to draw) or points (given ones)")
            return starts
        return self._parse_starts(initial_position)

    def _inverse_kinematics_solutions_frame(self, target, initial_position=10, distinct_tol=1e-2, max_error=None, backend: str = "numpy", **kwargs):
        """Computes the distinct solutions of the inverse kinematics on a frame, reached from several starting points

        The optimizer is local: it converges to the solution closest to its starting point. Running it from
        several starting points spread inside the joint limits finds the other solutions of a target (elbow up
        and elbow down, wrist flipped...), and the best one when a single start lands in a poor local minimum.

        This is the engine of the multi-start mode of :meth:`inverse_kinematics_frame`, which returns the first
        row of its result. It is kept out of the main API, but it is meant to be called when all the solutions
        are wanted, to pick one on a criterion of your own (closest to the current configuration, elbow up...)::

            frame = chain.forward_kinematics(joints)
            solutions = chain._inverse_kinematics_solutions_frame(frame, initial_position=20, max_error=1e-3, orientation_mode="all")

        Parameters
        ----------
        target: numpy.array
            The 4x4 target frame
        initial_position: numpy.array, int or dict
            The starting points, in the forms accepted by :meth:`inverse_kinematics_frame`: a configuration
            (a single start), an int, a dict, or an array of shape (n_starts, n_joints). Defaults to 10 points
            drawn anywhere in the joint limits
        distinct_tol: float
            Two solutions whose active joints differ by less than this (infinity norm) are the same solution
        max_error: float
            Optional : drop the solutions whose error against the target (the norm of the residual, in meters
            for the position part) is above this value, typically the starting points that ended in a local
            minimum away from the target. By default every distinct local minimum is returned, so an
            unreachable target still gives its best approximations
        backend: str
            The computational backend to use: "numpy" (default) or "jax"
        kwargs: See :meth:`inverse_kinematics_frame`. `joint_motion_weight` is refused with several starting
            points

        Returns
        -------
        numpy.array
            The distinct solutions, of shape (n_solutions, n_joints), sorted by increasing error against the
            target. The first row is the best one.
        """
        target = np.array(target)
        if target.shape != (4, 4):
            raise ValueError("Your target must be a 4x4 transformation matrix")
        ik.check_active_bounds(self)
        ik.take_joint_motion_weight(kwargs)
        starts = np.atleast_2d(self._resolve_initial_position(initial_position))
        if len(starts) > 1 and kwargs.get("joint_motion_weight") is not None:
            raise ValueError("joint_motion_weight pulls the solution towards its single starting point: it cannot be "
                             "combined with several starting points, which would each pull towards themselves")
        orientation_mode = kwargs.get("orientation_mode")
        no_position = kwargs.get("no_position", False)

        batched = (backend == "jax" and len(starts) > 1
                   and set(kwargs) <= {"orientation_mode", "no_position", "tol", "optimizer_budget", "solver"}
                   and kwargs.get("solver", "lm") == "lm")
        if batched:
            # The compiled LM solver of the JAX backend solves all the starting points at once
            options = {key: value for key, value in kwargs.items() if key != "solver"}
            # The starting points already hold the values of the held joints
            solutions = list(self.jax_cache.inverse_kinematics_starts(target, np.asarray(starts, dtype=float), **options).astype(float))
        else:
            solutions = [np.array(self._inverse_kinematics_frame(target, initial_position=self._as_mirror(start), backend=backend, **kwargs), dtype=float)
                         for start in starts]
        errors = [np.linalg.norm(ik.target_error(self, solution, target, orientation_mode, no_position)) for solution in solutions]

        # Keep the distinct solutions, best first
        distinct = []
        for index in np.argsort(errors, kind="stable"):
            if max_error is not None and errors[index] > max_error:
                break
            candidate = solutions[index]
            if all(np.max(np.abs(self.active_from_full(candidate - kept))) > distinct_tol for kept in distinct):
                distinct.append(candidate)
        return np.array(distinct).reshape((len(distinct), len(self.joints)))

    def inverse_kinematics_trajectory(self, target_positions=None, target_orientations=None, orientation_mode=None, initial_position=None, backend: str = "numpy", **kwargs):
        """Computes the inverse kinematics along a sequence of targets, each solution starting from the previous one

        Same conventions as :meth:`inverse_kinematics`, with one target per step. See
        :meth:`inverse_kinematics_trajectory_frame` for the behaviour and the returned value.

        Parameters
        ----------
        target_positions: numpy.array
            The target positions, of shape (n_steps, 3), or None to target orientations only
        target_orientations: numpy.array
            The target orientations, one per step: of shape (n_steps, 3) for the "X", "Y" and "Z" modes,
            (n_steps, 3, 3) for the "all" mode, or None
        orientation_mode: str
            See :meth:`inverse_kinematics`
        initial_position: numpy.array, int or dict
            Optional : where the first step starts, as in :meth:`inverse_kinematics_frame`. Defaults to 0 for
            each active joint, the held joints starting at their value in the active_joints_mask
        backend: str
            The computational backend to use: "numpy" (default) or "jax"
        kwargs: See :meth:`inverse_kinematics_trajectory_frame`
        """
        ik.take_joint_motion_weight(kwargs)
        if target_positions is None and target_orientations is None:
            raise ValueError("Give target_positions, target_orientations or both")
        n_steps = len(target_positions) if target_positions is not None else len(target_orientations)
        if target_positions is not None and len(target_positions) != n_steps:
            raise ValueError("target_positions and target_orientations must have the same length")
        if target_orientations is not None and len(target_orientations) != n_steps:
            raise ValueError("target_positions and target_orientations must have the same length")

        frames = []
        no_position = False
        for step in range(n_steps):
            position = None if target_positions is None else target_positions[step]
            orientation = None if target_orientations is None else target_orientations[step]
            frame, no_position = self._target_frame(position, orientation, orientation_mode)
            frames.append(frame)
        kwargs.setdefault("_warning_stacklevel", 3)
        return self.inverse_kinematics_trajectory_frame(frames, initial_position=initial_position, orientation_mode=orientation_mode, no_position=no_position, backend=backend, **kwargs)

    def inverse_kinematics_trajectory_frame(self, targets, initial_position=None, backend: str = "numpy", max_position_error=ik.MAX_POSITION_ERROR,
                                            max_orientation_error=ik.MAX_ORIENTATION_ERROR, **kwargs):
        """Computes the inverse kinematics along a sequence of target frames, each solution starting from the previous one

        Solving each target from the solution of the previous one keeps the motion continuous: the optimizer is
        local, so it returns the configuration closest to where the chain already is, instead of jumping to
        another branch of solutions. To move between two frames, interpolate them first with
        :func:`ikpy.utils.geometry.interpolate_frames`.

        Parameters
        ----------
        targets: numpy.array
            The target frames, of shape (n_steps, 4, 4)
        initial_position: numpy.array, int or dict
            Optional : where the first step starts, as in :meth:`inverse_kinematics_frame`. Defaults to 0 for
            each active joint, the held joints starting at their value in the active_joints_mask. An int or a dict runs the multi-start on the first step, which picks the branch of
            solutions the trajectory then follows
        backend: str
            The computational backend to use: "numpy" (default) or "jax"
        kwargs: See :meth:`inverse_kinematics_frame`. `joint_motion_weight` pulls every step towards the
            previous solution, which keeps the solver on the same branch of solutions where a starting point
            alone does not (an orientation out of reach, a singularity), at the price of some accuracy. The
            first step is pulled towards `initial_position`, unless it runs the multi-start.

        Returns
        -------
        numpy.array
            The configurations, of shape (n_steps, n_joints), one row per target. A target out of reach gets
            the closest configuration, as :meth:`inverse_kinematics_frame` does; check it with
            :meth:`forward_kinematics` if needed.
        """
        kwargs_stacklevel = kwargs.pop("_warning_stacklevel", 2)
        targets = np.asarray(targets, dtype=float)
        if targets.ndim != 3 or targets.shape[1:] != (4, 4):
            raise ValueError("targets must be an array of 4x4 transformation matrices, of shape (n_steps, 4, 4)")
        if len(targets) == 0:
            return np.zeros((0, len(self.joints)))
        ik.take_joint_motion_weight(kwargs)
        # Resolved once, so the points drawn for a multi-start are the ones solved
        starts = self._resolve_initial_position(initial_position)
        first_kwargs = dict(kwargs)
        if starts.ndim == 2 and len(starts) > 1:
            # The multi-start of the first step has no single point to pull towards: it picks the branch freely
            first_kwargs.pop("joint_motion_weight", None)
        trajectory = np.zeros((len(targets), len(self.joints)))
        previous = self._as_mirror(starts)
        for step, target in enumerate(targets):
            trajectory[step] = self._inverse_kinematics_frame(target, initial_position=previous, backend=backend, **(first_kwargs if step == 0 else kwargs))
            previous = self._as_mirror(trajectory[step])
        # One warning for the whole trajectory, rather than one per step
        errors = [ik.target_errors(self, joints, target, kwargs.get("orientation_mode"), kwargs.get("no_position", False)) for joints, target in zip(trajectory, targets)]
        missed = [step for step, step_errors in enumerate(errors) if ik.not_reached(step_errors, max_position_error, max_orientation_error)]
        if missed:
            worst = max(missed, key=lambda step: ((errors[step][0] or 0) / (max_position_error or np.inf), (errors[step][1] or 0) / (max_orientation_error or np.inf)))
            warnings.warn(f"{len(missed)} of the {len(targets)} steps of the trajectory did not reach their target (steps {missed[:10]}{'...' if len(missed) > 10 else ''}), "
                          f"the worst one is step {worst}. " + ik.convergence_message(errors[worst], max_position_error, max_orientation_error),
                          ik.IKConvergenceWarning, stacklevel=kwargs_stacklevel)
        return trajectory

    def inverse_kinematics_frame(self, target, initial_position=None, backend: str = "numpy", max_position_error=ik.MAX_POSITION_ERROR,
                                 max_orientation_error=ik.MAX_ORIENTATION_ERROR, **kwargs):
        """Computes the inverse kinematic on the specified target

        When the solution misses the target by more than `max_position_error` (meters) or `max_orientation_error`
        (radians), an :class:`ikpy.IKConvergenceWarning <ikpy.inverse_kinematics.IKConvergenceWarning>` says so and explains what to do. Give None to not check a
        tolerance.

        Parameters
        ----------
        target: numpy.array
            The frame target of the inverse kinematic, in meters. It must be 4x4 transformation matrix
        initial_position: numpy.array, int or dict
            Where the optimizer starts. Defaults to 0 for each active joint, the held joints starting at their
            value in the active_joints_mask. The optimizer is local and converges to
            the solution closest to its starting point, so this argument also drives the multi-start mode:

            * a configuration, of shape (n_joints,): a single start, the usual case. It mirrors the
              active_joints_mask: a number for each active joint, and for each held joint False or the value
              of the mask, so a previous solution can be given back as it is (another number for a held joint
              warns, and the mask's value is used);
            * an int: that many starting points drawn anywhere in the joint limits, the best solution is
              returned;
            * a dict combining given points and drawn ones: ``points``, a list of configurations, plus ``n``
              points drawn by :meth:`sample_initial_positions` with ``seed``. For example
              ``{"points": [current_joints], "n": 9, "seed": 0}`` starts from the current configuration and 9
              drawn points. ``n`` defaults to 0;
            * a list of configurations, of shape (n_starts, n_joints): the starting points themselves.

            To get every solution rather than the best one, see :meth:`_inverse_kinematics_solutions_frame`.
        backend: str
            The computational backend to use: "numpy" (default) or "jax".
            The JAX backend solves with a Levenberg-Marquardt written in JAX, compiled on first use for each
            mode, and solves all the starting points of a multi-start at once. See
            :meth:`ikpy.jax_backend.JaxKinematicsCache.inverse_kinematics` for its options: ``solver="scipy"``
            selects scipy's least_squares with the JAX jacobian, and so does giving ``optimizer_kwargs`` or one
            of its ``scipy_*`` options
        max_position_error: float
            The position error, in meters, above which the target counts as not reached. Defaults to 1e-4
        max_orientation_error: float
            The orientation error, in radians, above which the target counts as not reached. Defaults to 1e-3
        kwargs:
            The options of the optimizer, see :func:`ikpy.inverse_kinematics.inverse_kinematic_optimization`
            (orientation_mode, no_position, optimizer_budget, tol, optimizer_kwargs, joint_motion_weight...)

        Returns
        -------
        numpy.array
            The value of each joint according to the target, of shape (n_joints,). The inactive joints are
            included.
        """
        stacklevel = kwargs.pop("_warning_stacklevel", 2)
        solution = self._inverse_kinematics_frame(target, initial_position, backend, **kwargs)
        errors = ik.target_errors(self, solution, np.asarray(target, dtype=float), kwargs.get("orientation_mode"), kwargs.get("no_position", False))
        if ik.not_reached(errors, max_position_error, max_orientation_error):
            warnings.warn(ik.convergence_message(errors, max_position_error, max_orientation_error), ik.IKConvergenceWarning, stacklevel=stacklevel)
        return solution

    def _inverse_kinematics_frame(self, target, initial_position=None, backend: str = "numpy", **kwargs):
        """:meth:`inverse_kinematics_frame`, without the convergence check"""
        ik.take_joint_motion_weight(kwargs)
        # Checks on input
        target = np.array(target)
        if target.shape != (4, 4):
            raise ValueError("Your target must be a 4x4 transformation matrix")
        ik.check_active_bounds(self)

        starts = self._resolve_initial_position(initial_position)
        if starts.ndim == 2:
            # Multi-start: the best of the solutions reached from every starting point
            return self._inverse_kinematics_solutions_frame(target, self._as_mirror(starts), backend=backend, **kwargs)[0]
        initial_position = starts

        # Use JAX backend if requested - delegate to jax_cache for pre-compiled functions
        if backend == "jax":
            # Extract JAX-specific kwargs
            jax_kwargs = {}
            jax_specific_keys = ['tol', 'optimizer_budget', 'optimizer_kwargs', 'solver', 'joint_motion_weight',
                                 'use_analytical_jacobian', 'scipy_method',
                                 'scipy_x_scale', 'scipy_loss', 'scipy_gtol',
                                 'scipy_max_nfev', 'scipy_tr_solver', 'scipy_tr_options',
                                 'scipy_verbose']
            for key in jax_specific_keys:
                if key in kwargs:
                    jax_kwargs[key] = kwargs.pop(key)

            # Map common kwargs
            if 'orientation_mode' in kwargs:
                jax_kwargs['orientation_mode'] = kwargs.pop('orientation_mode')
            if 'no_position' in kwargs:
                jax_kwargs['no_position'] = kwargs.pop('no_position')

            if kwargs:
                # Anything left over was destined for the numpy optimizer and used to be dropped
                # here without a word, which is exactly how max_iter went unnoticed for years.
                # This will raise in the next major version.
                warnings.warn(
                    "Ignored by the \"jax\" backend: {}. Use optimizer_budget and tol, which both "
                    "backends understand. Passing them will raise in a future version.".format(
                        ", ".join(sorted(kwargs))),
                    UserWarning,
                    stacklevel=2)

            # Use the jax_cache which has pre-compiled functions
            return self.jax_cache.inverse_kinematics(
                target, initial_position, **jax_kwargs
            )

        # Default numpy/scipy implementation
        return ik.inverse_kinematic_optimization(self, target, starting_nodes_angles=initial_position, **kwargs)

    def plot(self, joints, ax, target=None, show=False):
        """Plots the Chain using Matplotlib

        Parameters
        ----------
        joints: list
            The list of the positions of each joint
        ax: matplotlib.axes.Axes
            A matplotlib axes
        target: numpy.array
            An optional target
        show: bool
            Display the axe. Defaults to False
        """
        from ikpy.utils import plot

        if ax is None:
            # If ax is not given, create one
            _, ax = plot.init_3d_figure()
        plot.plot_chain(self, joints, ax, name=self.name)

        # Plot the goal position
        if target is not None:
            plot.plot_target(target, ax)
        if show:
            plot.show_figure()

    @property
    def _json_path(self):
        """Path where the JSON is expected to be"""
        return os.path.join(os.path.dirname(self._urdf_metadata["urdf_file"]), self.name + ".json")

    @classmethod
    def from_json_file(cls, json_file):
        """
        Load a chain serialized in the JSON format.
        This is basically a URDF file with some metadata

        Parameters
        ----------
        json_file: str
            Path to the json file serializing the robot

        Returns
        -------

        """
        with open(json_file) as fd:
            chain_config = json.load(fd)

        # The path where is stored the URDF file
        chain_basedir = os.path.dirname(json_file)

        # Get the different attributes
        urdf_file = os.path.join(chain_basedir, chain_config["urdf_file"])
        # Files written before IKPy 5.1 name it active_joints_mask (or active_links_mask before 5.0): keep loading silently
        joints_mask = chain_config.get(
            "joints_mask",
            chain_config.get("active_joints_mask", chain_config.get("active_links_mask")),
        )
        if joints_mask == "":
            joints_mask = None
        name = chain_config["name"]

        if "base" in chain_config or "tip" in chain_config:
            # Format v2: the chain is selected with base and tip
            return cls.from_urdf_file(
                urdf_file=urdf_file,
                base=chain_config.get("base"),
                tip=chain_config.get("tip"),
                tip_offset=chain_config.get("tip_offset"),
                joints_mask=joints_mask,
                name=name
            )

        # Format v1: the chain is selected with "elements", a list of names completed by following the first child
        # of each element down to a leaf, and "last_link_vector", the tip offset. This is our own file format: it
        # keeps loading silently, translated into the base and tip of the same chain
        elements = chain_config["elements"]
        if elements == "":
            elements = None
        tip_offset = chain_config.get("last_link_vector")
        if tip_offset == "":
            tip_offset = None
        base, tip = URDF._v1_base_and_tip(urdf_file, elements)
        return cls.from_urdf_file(
            urdf_file=urdf_file,
            base=base,
            tip=tip,
            tip_offset=tip_offset,
            joints_mask=joints_mask,
            name=name
        )

    def to_json_file(self, force=False):
        """
        Serialize the chain into a json that will be saved next to the original URDF, with the name of the chain

        Parameters
        ----------
        force: bool
            Overwrite if existing

        Returns
        -------
        str:
            Path of the exported JSON

        """
        metadata = self._urdf_metadata
        tip_offset = metadata.get("tip_offset")
        chain_dict = {
            "base": metadata.get("base"),
            "tip": metadata.get("tip"),
            "tip_offset": None if tip_offset is None else [float(x) for x in tip_offset],
            "urdf_file": os.path.basename(metadata["urdf_file"]),
            "joints_mask": self.joints_mask,
            "name": self.name,
            "version": "v2"
        }

        if os.path.exists(self._json_path) and not force:
            raise OSError(f"File {self._json_path} exists")

        # And create the json file
        with open(self._json_path, "w") as fd:
            json.dump(chain_dict, fd, indent=2)

        return self._json_path

    @classmethod
    def from_urdf_file(cls, urdf_file, *, base=None, tip=None, tip_offset=None, joints_mask=None, name="chain", symbolic=_NOT_GIVEN, jax_precompile=True, active_joints_mask=_NOT_GIVEN, active_links_mask=_NOT_GIVEN):
        """Creates a chain from an URDF file

        A URDF describes a tree of links connected by joints; the chain is the path from `base` to `tip`, which
        is unique, so the two names are all it takes to select it.

        Parameters
        ----------
        urdf_file: str
            The path of the URDF file
        base: str or dict
            The name of the link or joint where the chain starts. Defaults to the root link of the file. The
            chain starts with the joints under a base link, or with a base joint itself. When a link and a joint
            share a name, the name means the link; ``{"name": ..., "type": "joint"}`` or
            ``{"name": ..., "type": "link"}`` says which one is meant.
        tip: str or dict
            The name of the link or joint where the chain ends, as a string or a dict like base; the path from
            base to tip is found automatically. Defaults to the only leaf under base; when there are several,
            the error lists them to choose from.
        tip_offset: numpy.array
            Optional : a translation added at the end of the chain, in the frame of its last joint, as a fixed
            joint named ``last_joint``. Typically the tool center point.
        joints_mask: list or dict
            One element per joint of the chain (the origin joint included), or a dict mapping joint names or
            indices to ``True`` or a held value, see :class:`Chain`
        name: str
            The name of the Chain
        symbolic: bool
            Deprecated and ignored since IKPy 5.0: the kinematics are always precomputed, without sympy
        active_joints_mask: list
            Deprecated since IKPy 5.1, removed in IKPy 6.0: the former name of `joints_mask`
        active_links_mask: list
            Deprecated since IKPy 5.0, removed in IKPy 6.0: the former name of `joints_mask`
        jax_precompile: bool
            If True (default), the forward kinematics of the JAX backend are compiled when the backend is first
            used, if False on their first call. The inverse kinematics are compiled on their first call, for each
            mode: see :class:`Chain`

        Example
        -------
        >>> from ikpy.chain import Chain
        >>> chain = Chain.from_urdf_file("baxter.urdf", base="base", tip="left_gripper", tip_offset=[0, 0, 0.1])
        >>> chain = Chain.from_urdf_file("baxter.urdf", base={"name": "left_hand", "type": "joint"}, tip="left_gripper")

        Note
        ----
        Each URDF joint of the path becomes a :class:`ikpy.joint.Joint` of the chain, after the origin joint
        :meth:`ikpy.joint.Joint.origin`. The URDF links only serve to find the path: they are thrown away when parsing
        """
        joints_mask = _resolve_joints_mask_argument(joints_mask, active_joints_mask, active_links_mask)
        joints = URDF.get_urdf_parameters(urdf_file, base=base, tip=tip, tip_offset=tip_offset, symbolic=_symbolic_argument(symbolic))
        urdf_metadata = {
            "base": base,
            "tip": tip,
            "tip_offset": tip_offset,
            "urdf_file": urdf_file
        }

        # Add an origin joint at the beginning
        chain = cls([joint_lib.Joint.origin()] + joints, joints_mask=joints_mask, name=name, urdf_metadata=urdf_metadata, jax_precompile=jax_precompile)

        # Save some useful metadata
        # FIXME: We have attributes specific to objects created in this style, not great...
        chain.urdf_file = urdf_file
        chain.base = base
        chain.tip = tip

        return chain

    def active_to_full(self, active_joints, initial_position):
        full_joints = np.array(initial_position, copy=True, dtype=np.float64)
        np.place(full_joints, self.active_joints_mask, active_joints)
        # The forward kinematics derives the dependent (mimic) joints by itself; doing it here too makes the
        # returned configuration readable as it is, with the right value in every slot
        return self._derive_mimic_joints(full_joints)

    def active_from_full(self, joints):
        return np.compress(self.active_joints_mask, joints, axis=0)

    @classmethod
    def from_mjcf_file(cls, mjcf_file, *, base=None, tip=None, tip_offset=None, joints_mask=None, name="chain", symbolic=_NOT_GIVEN, active_joints_mask=_NOT_GIVEN, active_links_mask=_NOT_GIVEN):
        """Creates a chain from a MuJoCo MJCF file

        MJCF nests bodies inside each other; the chain is the path from the `base` body to the `tip` body.

        Parameters
        ----------
        mjcf_file: str
            The path of the MJCF file
        base: str
            The name of the body where the chain starts. Defaults to the only body under ``worldbody``; when
            there are several, the error lists them.
        tip: str
            The name of the body where the chain ends; the path from base to tip is found automatically.
            Defaults to the only leaf under base; when there are several, the error lists them to choose from.
        tip_offset: numpy.array
            Optional: a translation added at the end of the chain, in the frame of its last joint (the
            end-effector offset)
        joints_mask: list or dict
            One element per joint of the chain (the origin joint included), or a dict mapping joint names or
            indices to ``True`` or a held value, see :class:`Chain`
        name: str
            The name of the Chain
        symbolic: bool
            Deprecated and ignored since IKPy 5.0: the kinematics are always precomputed, without sympy
        active_joints_mask: list
            Deprecated since IKPy 5.1, removed in IKPy 6.0: the former name of `joints_mask`
        active_links_mask: list
            Deprecated since IKPy 5.0, removed in IKPy 6.0: the former name of `joints_mask`

        Returns
        -------
        Chain
            The kinematic chain

        Example
        -------
        >>> from ikpy.chain import Chain
        >>> chain = Chain.from_mjcf_file("ur5e.xml", base="base", tip="wrist_3_link")
        >>> chain.forward_kinematics([0] * len(chain.joints))
        """
        joints_mask = _resolve_joints_mask_argument(joints_mask, active_joints_mask, active_links_mask)
        joints = MJCF.get_mjcf_parameters(mjcf_file, base=base, tip=tip, tip_offset=tip_offset, symbolic=_symbolic_argument(symbolic))
        mjcf_metadata = {
            "base": base,
            "tip": tip,
            "tip_offset": tip_offset,
            "mjcf_file": mjcf_file
        }
        # Add an origin joint at the beginning
        chain = cls([joint_lib.Joint.origin()] + joints, joints_mask=joints_mask, name=name, urdf_metadata=mjcf_metadata)

        # Save some useful metadata
        chain.mjcf_file = mjcf_file
        chain.base = base
        chain.tip = tip

        return chain

    @classmethod
    def from_bvh_file(cls, bvh_file, *, base=None, tip=None, tip_offset=None, joints_mask=None, name="chain", symbolic=_NOT_GIVEN, scale=1.0, active_joints_mask=_NOT_GIVEN, active_links_mask=_NOT_GIVEN):
        """Creates a chain from a BVH (Biovision Hierarchy) motion capture file

        Each channel of a BVH joint becomes a joint of the chain, named ``<joint>_<channel>`` (for example
        ``Hips_Zrotation``), so the chain reproduces exactly the rotation order of the file. The motion of the
        file can be replayed on the chain with :func:`ikpy.bvh.BVH.get_bvh_motion`.

        Parameters
        ----------
        bvh_file: str
            The path of the BVH file
        base: str
            The name of the joint where the chain starts. Defaults to the root of the skeleton.
        tip: str
            The name of the joint where the chain ends; the path from base to tip is found automatically.
            Defaults to the only leaf under base; when there are several, the error lists them to choose from.
        tip_offset: numpy.array
            Optional: the translation of the tip of the chain, in the frame of its last joint. Defaults to the
            ``End Site`` of the last joint when it has one.
        joints_mask: list or dict
            One element per joint of the chain (the origin joint included), or a dict mapping joint names or
            indices to ``True`` or a held value, see :class:`Chain`. Note that the position channels of the root
            (``Hips_Xposition``...) are prismatic joints: you may want to hold them for the inverse kinematics.
        active_joints_mask: list
            Deprecated since IKPy 5.1, removed in IKPy 6.0: the former name of `joints_mask`
        active_links_mask: list
            Deprecated since IKPy 5.0, removed in IKPy 6.0: the former name of `joints_mask`
        name: str
            The name of the Chain
        symbolic: bool
            Deprecated and ignored since IKPy 5.0: the kinematics are always precomputed, without sympy
        scale: float
            A factor applied to all the lengths of the file (offsets, end sites and position channels), to
            convert them to meters: BVH files do not specify their unit, and are often in centimeters or inches.

        Returns
        -------
        Chain
            The kinematic chain

        Example
        -------
        >>> from ikpy.chain import Chain
        >>> from ikpy.bvh import BVH
        >>> chain = Chain.from_bvh_file("walk.bvh", base="Hips", tip="LeftHand", scale=0.01)
        >>> trajectory, frame_time = BVH.get_bvh_motion("walk.bvh", base="Hips", tip="LeftHand", scale=0.01)
        >>> hand_frames = [chain.forward_kinematics(joints) for joints in trajectory]
        """
        joints_mask = _resolve_joints_mask_argument(joints_mask, active_joints_mask, active_links_mask)
        joints = BVH.get_bvh_parameters(bvh_file, base=base, tip=tip, tip_offset=tip_offset, symbolic=_symbolic_argument(symbolic), scale=scale)
        bvh_metadata = {
            "base": base,
            "tip": tip,
            "tip_offset": tip_offset,
            "bvh_file": bvh_file,
            "scale": scale
        }
        chain = cls([joint_lib.Joint.origin()] + joints, joints_mask=joints_mask, name=name, urdf_metadata=bvh_metadata)

        # Save some useful metadata
        chain.bvh_file = bvh_file
        chain.base = base
        chain.tip = tip
        chain.scale = scale

        return chain

    @classmethod
    def concat(cls, chain1, chain2):
        """Concatenate two chains"""
        return cls(joints=chain1.joints + chain2.joints, joints_mask=chain1.joints_mask + chain2.joints_mask)
