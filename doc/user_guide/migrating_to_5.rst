Migrating to IKPy 5.0
=====================

IKPy 5.0 rebuilds the kinematics on a single joint model, precomputed when the chain is built. The forward and
inverse kinematics are faster, exact (the inverse kinematics use the exact Jacobian), no longer need sympy, and
the JAX backend gets its own compiled solver. Most code keeps working as it is; this page lists what changed
and what to do. The elements of a chain, formerly links, are now called joints: see
:ref:`ug-renamed-link-joint`, the former names keep working until IKPy 6.0.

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
    * the fixed ``<body>_frame`` joint that ended a chain whose tip body has a joint with an anchor is gone: the
      chain has one joint less, so update the ``active_joints_mask`` and the joint vectors written for it;
    * ``tip_offset`` is in the frame of the tip body, not of the anchor of its last joint;
    * the joints are plain :class:`~ikpy.joint.Joint`, no longer ``URDFLink``.

The geometry of a joint is read-only in place
    The arrays of a joint (``origin_translation``, ``origin_rotation``, ``rotation``...) are read-only, because
    its frame is precomputed from them. Assign them instead: ``joint.origin_translation = [0, 0, 0.3]`` updates
    the joint and the chains using it, ``joint.origin_translation[2] = 0.3`` raises an error.

sympy is no longer installed
    The kinematics no longer use sympy, and ``pip install ikpy`` no longer installs it. The ``symbolic`` argument
    of the ``from_*`` constructors and ``use_symbolic_matrix`` of the joints are ignored (``symbolic`` warns
    that it is deprecated). The ``symbolic_*`` functions of :mod:`ikpy.utils.geometry` are deprecated, and need
    sympy installed separately.

A warning when the target is not reached
    The inverse kinematics emit an :class:`ikpy.IKConvergenceWarning <ikpy.inverse_kinematics.IKConvergenceWarning>` when the solution misses the target by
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
    ``coefficients`` of the joints instead of their origins and axes, and the
    ``compute_link_frame_matrix_*`` functions of :mod:`ikpy.utils.jax_geometry` are removed.

Your own joint classes
    A subclass of :class:`~ikpy.joint.BaseJoint` (formerly ``Link``) implementing
    :meth:`~ikpy.joint.BaseJoint.get_frame_matrix` still works with the NumPy backend; one implementing the
    former ``get_link_frame_matrix`` too, with a deprecation warning. For speed, and for the JAX backend, build a
    :class:`~ikpy.joint.Joint` instead, as :meth:`~ikpy.joint.Joint.from_dh` does: see :ref:`ug-joints`.

.. _ug-renamed-link-joint:

Renamed: link becomes joint
---------------------------

Every element of a chain is now a :class:`~ikpy.joint.Joint`, so IKPy calls them joints, like URDF does, rather
than links. The names that talked about links are renamed:

=====================================================  ================================================
Before                                                 IKPy 5.0
=====================================================  ================================================
module ``ikpy.link``                                   module :mod:`ikpy.joint`
``Link``                                               :class:`~ikpy.joint.BaseJoint`
``Link.get_link_frame_matrix(q)``                      :meth:`BaseJoint.get_frame_matrix(q) <ikpy.joint.BaseJoint.get_frame_matrix>`
``URDFLink(...)``                                      :class:`Joint(...) <ikpy.joint.Joint>`, same arguments
``DHLink(...)``                                        :meth:`Joint.from_dh(...) <ikpy.joint.Joint.from_dh>`, same arguments
``OriginLink()``                                       :meth:`Joint.origin() <ikpy.joint.Joint.origin>`
``Chain(links, active_links_mask=...)``                ``Chain(joints, active_joints_mask=...)``
``chain.links``                                        ``chain.joints``
``chain.active_links_mask``                            ``chain.active_joints_mask``
``chain.links_mask``                                   :attr:`chain.joints_mask <ikpy.chain.Chain.joints_mask>`
``from_urdf_file(..., active_links_mask=...)``         ``from_urdf_file(..., active_joints_mask=...)``, and
                                                       the same for ``from_mjcf_file`` and ``from_bvh_file``
``"active_links_mask"`` in a JSON chain                ``"active_joints_mask"``
=====================================================  ================================================

The links of a URDF file are not renamed: they are the bodies between the joints, and still serve to select a
chain (``base="base_link"``, ``{"name": ..., "type": "link"}``). The origin joint keeps its name, ``Base link``.

The former names still work in IKPy 5.0, and emit a ``DeprecationWarning`` that names the replacement; they
will be removed in IKPy 6.0. Giving both a former name and its replacement, such as ``active_links_mask`` and
``active_joints_mask``, raises a ``TypeError``. The JSON files written before IKPy 5.0, with
``active_links_mask``, keep loading without warning; :meth:`~ikpy.chain.Chain.to_json_file` writes
``active_joints_mask``.

Two differences remain with the former names:

* ``URDFLink``, ``DHLink`` and ``OriginLink`` are no longer classes but functions returning a
  :class:`~ikpy.joint.Joint`: ``isinstance(joint, URDFLink)`` does not work anymore (it raises a ``TypeError``),
  and they cannot be subclassed. Check ``isinstance(joint, Joint)`` instead, and subclass
  :class:`~ikpy.joint.Joint` or :class:`~ikpy.joint.BaseJoint`. A joint built from DH parameters keeps ``d``,
  ``a``, ``alpha``, ``theta`` and ``convention`` as attributes (``convention`` is None for the other joints).
* The repr of a joint starts with ``Joint`` (``DH Joint`` for one built from DH parameters).

``Link`` is :class:`~ikpy.joint.BaseJoint` itself, so the custom subclasses keep working; a subclass that only
implements ``get_link_frame_matrix`` is called through it, with a deprecation warning.

Most of the renaming of your code is done by this command (GNU sed; on macOS, install it and use ``gsed``),
which edits the given files in place:

.. code-block:: bash

   sed -E -i \
     -e 's/\bfrom ikpy import link\b/from ikpy import joint as link/' \
     -e 's/\bfrom ikpy\.link import\b/from ikpy.joint import/' \
     -e 's/\bikpy\.link\b/ikpy.joint/g' \
     -e '/^\s*from ikpy\.joint import/ s/\bLink\b/BaseJoint/g' \
     -e 's/\bLink(\.__init__|\))/BaseJoint\1/g' \
     -e 's/\b(link|joint)\.Link\b/\1.BaseJoint/g' \
     -e 's/\bURDFLink\(/Joint(/g' \
     -e 's/\bDHLink\(/Joint.from_dh(/g' \
     -e 's/\bOriginLink\(\)/Joint.origin()/g' \
     -e 's/\b(URDFLink|DHLink|OriginLink)\b/Joint/g' \
     -e 's/\bget_link_frame_matrix\b/get_frame_matrix/g' \
     -e 's/\bactive_links_mask\b/active_joints_mask/g' \
     -e 's/\blinks_mask\b/joints_mask/g' \
     -e 's/\bChain\(links=/Chain(joints=/g' \
     -e 's/\.links\b/.joints/g' \
     my_script.py

Then review the changes: the command renames every ``.links`` attribute, even of objects that are not a chain,
and leaves duplicates in the imports (``from ikpy.joint import Joint, Joint``), harmless but worth tidying. Run
your code with ``python -W error::DeprecationWarning`` to find the remaining former names, such as a
``links=`` keyword given to something else than ``Chain(``.

What is new
-----------

* :class:`~ikpy.joint.Joint`, the single joint model, with an optional ``post_transform`` after the motion of
  the joint and its precomputed ``coefficients``. :meth:`Joint.from_dh() <ikpy.joint.Joint.from_dh>` and
  :meth:`Joint.origin() <ikpy.joint.Joint.origin>` build it from Denavit-Hartenberg parameters and as the origin
  of a chain.
* The orientation of a joint can be given as a rotation matrix, ``origin_rotation``, and MJCF orientations no
  longer go through roll, pitch, yaw: the orientations near a pitch of 90 degrees are exact.
* The exact Jacobian in the NumPy inverse kinematics.
* The compiled solver of the JAX backend, and the multi-start solved at once.
* :class:`ikpy.IKConvergenceWarning <ikpy.inverse_kinematics.IKConvergenceWarning>`.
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
