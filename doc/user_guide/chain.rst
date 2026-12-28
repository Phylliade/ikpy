Chains and joints
=================

The :class:`~ikpy.chain.Chain` is the main object of IKPy. It provides the forward and inverse kinematics,
as well as helpers to import, save and plot a robot.

Chain structure
---------------

A chain is a list of :mod:`joints <ikpy.joint>`. Each joint has a position and an orientation relative to the
previous one, and most joints are also a motor that moves the joints after it: a revolute joint (one rotation)
or a prismatic joint (one translation). Some joints are fixed: they only carry a transformation.

Consider the 2D robot below (its figures were drawn before IKPy 5.0, when the joints were called links: "Link1"
is Joint 1, and so on):

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/chain.png
   :alt: A chain of four joints

The first joint (the "origin" joint) is the origin of the frame, at position (0, 0, 0). The last joint is the
end effector of the chain: being the last one, it does not move anything, it is only there to have a
position.

A joint vector, as taken by :meth:`~ikpy.chain.Chain.forward_kinematics` and returned by
:meth:`~ikpy.chain.Chain.inverse_kinematics`, always has one value per joint, in the order of
``chain.joints``, the fixed and inactive joints included.

.. note::

   Before IKPy 5.0, the elements of a chain were called links (``URDFLink``, ``chain.links``,
   ``active_links_mask``...). The former names still work, with a deprecation warning, until IKPy 6.0: see
   :ref:`ug-renamed-link-joint`. The links of a URDF file keep their name: they are the bodies between the
   joints, and only serve to select a chain.

.. _ug-joints:

Joints
------

Every element of a chain is a :class:`~ikpy.joint.Joint`: a fixed origin that places the joint relative to the
previous one, the motion of the joint, then an optional fixed transformation after it. Its frame relative to the
previous joint is

.. code-block:: text

   T(origin_translation) R(origin_rotation) J(q) post_transform

where ``J(q)`` depends on ``joint_type``:

* ``"revolute"`` or ``"continuous"``: the rotation by ``q`` around the ``rotation`` axis;
* ``"prismatic"``: the translation by ``q`` along the ``translation`` axis;
* ``"fixed"``: no motion.

The orientation of the origin is given either as roll, pitch, yaw angles, ``origin_orientation`` (the ``rpy`` of
a URDF ``<origin>``), or as a 3x3 rotation matrix, ``origin_rotation``; both attributes are always available and
consistent. ``post_transform`` is the identity unless given. ``bounds`` gives the limits of the joint, as a
``(min, max)`` tuple. A URDF ``mimic`` joint (see :ref:`ug-mimic-joints`) also stores its relation, in
``mimic_joint``, ``mimic_multiplier`` and ``mimic_offset``.

The frame of a joint is precomputed when it is built: for any joint value ``q``, it is
``W[0] + q W[1] + sin(q) W[2] + cos(q) W[3]``, with four constant matrices available as
:attr:`joint.coefficients <ikpy.joint.Joint.coefficients>` (an array of shape (4, 4, 4)): ``coefficients[k]``
multiplies, in that order, 1, q, sin(q) and cos(q). The kinematics then compute the frames of all the joints of a chain at once, as well as their
exact derivatives, used by the inverse kinematics. The arrays of a joint are read-only: change its geometry by
assigning its attributes (``joint.origin_translation = [0, 0, 0.3]``), never in place.

The constructor of :class:`~ikpy.joint.Joint` takes the description of a URDF joint: the URDF, MJCF and BVH
parsers all produce plain joints. Two constructors describe a joint in another way, and build the same object:

* :meth:`Joint.origin() <ikpy.joint.Joint.origin>`: the origin of the chain, a fixed identity transformation.
  Chains imported from a file start with one, named ``Base link``.
* :meth:`Joint.from_dh() <ikpy.joint.Joint.from_dh>`: a revolute joint in the Denavit-Hartenberg
  representation, with the parameters ``d``, ``a``, ``alpha`` and ``theta``, kept as attributes of the joint.
  ``convention="classic"`` (the default) uses the frame ``Rz(theta) Tz(d) Tx(a) Rx(alpha)``, which is the
  origin ``Tz(d) Rz(theta)``, the rotation about z, then the post transform ``Tx(a) Rx(alpha)``;
  ``convention="modified"`` uses Craig's convention, ``Rx(alpha) Tx(a) Rz(theta) Tz(d)``.

For example, a planar arm described with DH parameters:

.. code-block:: python

   from ikpy.chain import Chain
   from ikpy.joint import Joint

   arm = Chain([
       Joint.origin(),
       Joint.from_dh(name="shoulder", a=0.3, bounds=(-3.14, 3.14)),
       Joint.from_dh(name="elbow", a=0.25, bounds=(-3.14, 3.14)),
   ])

If your robot uses another representation, the simplest is to compute its origin and post transform and build
a :class:`~ikpy.joint.Joint`, as :meth:`~ikpy.joint.Joint.from_dh` does. A subclass of
:class:`~ikpy.joint.BaseJoint` that implements :meth:`~ikpy.joint.BaseJoint.get_frame_matrix` (the 4x4 frame of
the joint for a joint value) also works with the NumPy backend, more slowly: the chain then computes its
kinematics joint by joint, and the inverse kinematics estimate the Jacobian by finite differences. The JAX
backend only knows :class:`~ikpy.joint.Joint`.

Creating a chain
----------------

* From a robot description (URDF, MJCF or BVH) or a pre-created JSON chain: see :doc:`importing`. When a
  description of your robot exists or can be written, this is the recommended way.
* Manually: give the list of joints to the constructor, for example for the robot above:

  .. code-block:: python

     chain = Chain([origin_joint, joint1, joint2, end_joint], name="arm")

  See :doc:`getting_started` for a complete example.

Chains are saved with :meth:`~ikpy.chain.Chain.to_json_file` and loaded back with
:meth:`~ikpy.chain.Chain.from_json_file`, and two chains are joined with :meth:`~ikpy.chain.Chain.concat`.

.. _ug-active-joints-mask:

Active and held joints
----------------------

Sometimes you want some joints to appear in your chain, but not to be moved by the inverse kinematics. For
example, the arm chain of a humanoid could begin at the hip and go through the shoulder down to the hand,
while only the arm itself should move: the joints before the shoulder are held.

This is what ``joints_mask`` does. It can be given in two forms:

* as a **dict** mapping joint names (or integer indices) to ``True`` or a held value, overriding only those
  joints on top of the default mask:

  .. code-block:: python

     chain = Chain.from_urdf_file("robot.urdf", base="base", tip="hand", joints_mask={"r_shoulder_x": 0.3})

* as a **list**, with one element per joint:

  * ``True`` for an active joint, moved by the inverse kinematics;
  * a number for a held joint, which stays at that value;
  * ``None`` for a mimic joint (whose value is derived from its master, see :ref:`ug-mimic-joints`).

For the robot above, to move Joint 1 and Joint 2:

.. code-block:: python

   chain = Chain([origin_joint, joint1, joint2, end_joint], joints_mask=[0, True, True, 0])

The origin and the end joint move nothing, so they are held (at 0). To also hold the third joint, Joint 2,
give its value instead of ``True``: with ``joints_mask=[0, True, 0, 0]``, Joint 2 stays at 0 and the
inverse kinematics only move Joint 1:

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/link-mask.png
   :alt: The third joint of the chain is held

The constructor and every importer (``from_urdf_file``, ``from_mjcf_file``, ``from_bvh_file``) take the
``joints_mask`` argument (its former name ``active_joints_mask`` is deprecated since IKPy 5.1;
:attr:`~ikpy.chain.Chain.active_joints_mask` remains the boolean NumPy array of active joints).

Without a mask, every joint is active, except the fixed joints, held at 0, the prismatic joints without a
bound, held at 0 clipped to their bounds (an active prismatic joint must have finite bounds), and the mimic
joints (``None``). An active joint cannot have equal lower and upper bounds: hold it at that value in
``joints_mask`` instead. The mask of a chain is available as :attr:`~ikpy.chain.Chain.joints_mask`, to edit
and give back:

.. code-block:: python

   # A tip with an End Site, so the chain ends with a fixed joint, held by the mask
   chain = Chain.from_bvh_file("capture.bvh", base="Hips", tip="LFingers")
   mask = chain.joints_mask  # the position of the hips is held
   mask[4] = 0               # hold one more joint
   chain = Chain.from_bvh_file("capture.bvh", base="Hips", tip="LFingers", joints_mask=mask)

A configuration given as ``initial_position`` to the inverse kinematics mirrors the mask: a starting value
for each active joint, and for each held joint either ``False`` or the value of the mask:

.. code-block:: python

   chain = Chain.from_urdf_file("robot.urdf", joints_mask=[0, 0.3, True, True, True, 0])
   joints = chain.inverse_kinematics(target_position, initial_position=[False, False, 0.1, 0.5, -0.2, False])

So a previous solution, or any configuration returned by IKPy, can be given back as it is: its held joints
already have the values of the mask. A different number given for a held joint in ``initial_position`` is
replaced by the value of the mask, with a warning.

.. note::

   ``False`` in ``joints_mask`` (an inactive joint reading its value from the starting point) is deprecated
   since IKPy 4.5 and emits a ``FutureWarning``: give the value at which to hold the joint instead, or
   ``None`` for a mimic joint. The last joint is usually the end effector: setting it active emits a warning.

.. _ug-mimic-joints:

Mimic joints
------------

A URDF ``<mimic joint="other" multiplier="m" offset="o"/>`` element makes the value of a joint a function of
another one, ``value = m * value(other) + o``, as on grippers or parallelogram mechanisms. Such a joint is
dependent: it is never moved by the optimizer, and the forward kinematics derives its value from its master,
whatever is given in its slot of the joint vector. The configuration returned by the inverse kinematics
contains the derived value.

.. code-block:: python

   chain = Chain.from_urdf_file("gripper.urdf", base="base", tip="finger_pad")
   chain.mimic_dependencies   # e.g. [(3, 1, -1.0, 0.0)]: joint 3 = -1 * joint 1 + 0

When the master of a mimicking joint is not in the chain (the fingers of a gripper are usually siblings),
the joint is kept inactive with a warning, and takes the value given in the joint vector.
