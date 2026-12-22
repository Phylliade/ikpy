Migrating to IKPy 5.0
=====================

IKPy 5.0 rebuilds the kinematics on a single link model, precomputed when the chain is built. The forward and
inverse kinematics are faster, exact (the inverse kinematics use the exact Jacobian), no longer need sympy, and
the JAX backend gets its own compiled solver. Most code keeps working as it is; this page lists what changed
and what to do.

What changes in your code
-------------------------

The deprecated chain selection is removed
    ``base_elements``, ``base_element_type`` and ``last_link_vector``, deprecated since IKPy 4.3, are removed
    from ``Chain.from_urdf_file``, ``from_mjcf_file``, ``from_bvh_file`` and from the parsers. Select the chain
    with its two ends, the path between them is found automatically (see :doc:`importing`):

    .. code-block:: python

       # Before
       chain = Chain.from_urdf_file("arm.urdf", base_elements=["base_link", "joint1", ...], last_link_vector=[0, 0, 0.1])
       # Now
       chain = Chain.from_urdf_file("arm.urdf", base="base_link", tip="hand", tip_offset=[0, 0, 0.1])

    The JSON files saved by older versions still load.

MJCF chains: the frames are the frames of the bodies
    MuJoCo rotates a joint around its anchor (its ``pos``). The frame after each joint is now the frame of its
    body, like the ``xpos`` and ``xmat`` of MuJoCo, whatever the anchor; it was the anchor of the joint before.
    The frame of the end effector does not change, but:

    * ``forward_kinematics(..., full_kinematics=True)`` returns other intermediate frames for the joints that
      have an anchor;
    * the fixed ``<body>_frame`` link that ended a chain whose tip body has a joint with an anchor is gone: the
      chain has one link less, so update the ``active_links_mask`` and the joint vectors written for it;
    * ``tip_offset`` is in the frame of the tip body, not of the anchor of its last joint;
    * the links are :class:`~ikpy.link.Joint`, no longer :class:`~ikpy.link.URDFLink`.

The geometry of a link is read-only in place
    The arrays of a link (``origin_translation``, ``origin_rotation``, ``rotation``...) are read-only, because
    its frame is precomputed from them. Assign them instead: ``link.origin_translation = [0, 0, 0.3]`` updates the
    link and the chains using it, ``link.origin_translation[2] = 0.3`` raises an error.

sympy is no longer installed
    The kinematics no longer use sympy, and ``pip install ikpy`` no longer installs it. The ``symbolic`` argument
    of the ``from_*`` constructors and ``use_symbolic_matrix`` of the links are ignored (``symbolic`` warns
    that it is deprecated). The ``symbolic_*`` functions of :mod:`ikpy.utils.geometry` are deprecated, and need
    sympy installed separately.

A warning when the target is not reached
    The inverse kinematics emit an :class:`ikpy.IKConvergenceWarning` when the solution misses the target by
    more than 1e-4 m or 1e-3 rad: the target is out of reach, or the optimizer stopped in a local minimum. The
    result is the same as before. If your targets are out of reach on purpose, raise the tolerances
    (``max_position_error``, ``max_orientation_error``) or silence the warning, see
    :doc:`inverse_kinematics`.

The JAX backend has its own solver
    ``backend="jax"`` now solves the inverse kinematics with a Levenberg-Marquardt solver compiled in JAX,
    several times faster, and supports ``joint_motion_weight``. The solutions are the same to the precision of
    the solver. The former scipy solver stays available with ``solver="scipy"``, and is selected as soon as one
    of its ``scipy_*`` options is given. The inverse kinematics are compiled on their first call, for the
    orientation mode in use, instead of all the modes when the backend is first used.

    The internals of the backend changed: ``extract_chain_parameters`` returns the precomputed
    ``coefficients`` of the links instead of their origins and axes, and the
    ``compute_link_frame_matrix_*`` functions of :mod:`ikpy.utils.jax_geometry` are removed.

Your own link classes
    A subclass of :class:`~ikpy.link.Link` implementing ``get_link_frame_matrix`` still works with the NumPy
    backend. For speed, and for the JAX backend, build a :class:`~ikpy.link.Joint` instead, as
    :class:`~ikpy.link.DHLink` does: see :ref:`ug-links`.

What is new
-----------

* :class:`~ikpy.link.Joint`, the single link model, with an optional ``post_transform`` after the motion of
  the joint and its precomputed ``coefficients``. :class:`~ikpy.link.URDFLink`, :class:`~ikpy.link.DHLink` and
  :class:`~ikpy.link.OriginLink` build it.
* The orientation of a link can be given as a rotation matrix, ``origin_rotation``, and MJCF orientations no
  longer go through roll, pitch, yaw: the orientations near a pitch of 90 degrees are exact.
* The exact Jacobian in the NumPy inverse kinematics.
* The compiled solver of the JAX backend, and the multi-start solved at once.
* :class:`ikpy.IKConvergenceWarning`.
* Faster everywhere. On a Franka Panda (7 joints, full orientation), compared to IKPy 4.8:

  ==================================  =========  =========
  ..                                  IKPy 4.8   IKPy 5.0
  ==================================  =========  =========
  Building the chain                  120 ms     1.3 ms
  Inverse kinematics, NumPy           8.4 ms     4.2 ms
  Inverse kinematics, JAX             7.3 ms     1.6 ms
  Compiling the JAX backend           7.7 s      1.0 s
  Multi-start of 16 points, JAX       212 ms     57 ms
  ==================================  =========  =========
