Chains and links
================

The :class:`~ikpy.chain.Chain` is the main object of IKPy. It provides the forward and inverse kinematics,
as well as helpers to import, save and plot a robot.

Chain structure
---------------

A chain is a list of :mod:`links <ikpy.link>`. Each link has a position and an orientation relative to the
previous one, stored in its transformation matrix, and most links are also a joint (a motor) that moves the
links after it: a revolute joint (one rotation) or a prismatic joint (one translation). Some links are
fixed: they only carry a transformation.

Consider the 2D robot below:

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/chain.png
   :alt: A chain of four links

The first link (the "origin" link) is the origin of the frame, at position (0, 0, 0). The last link is the
end effector of the chain: being the last one, it does not move anything, it is only there to have a
position.

A joint vector, as taken by :meth:`~ikpy.chain.Chain.forward_kinematics` and returned by
:meth:`~ikpy.chain.Chain.inverse_kinematics`, always has one value per link, in the order of
``chain.links``, the fixed and inactive links included.

.. _ug-links:

Links
-----

Every link of a chain is a :class:`~ikpy.link.Joint`: a fixed origin that places the joint relative to the
previous link, the motion of the joint, then an optional fixed transformation after it. Its frame relative to the
previous link is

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
``A + q C + sin(q) B + cos(q) D``, with four constant matrices available as ``joint.coefficients`` (an array of
shape (4, 4, 4)). The kinematics then compute the frames of all the links of a chain at once, as well as their
exact derivatives, used by the inverse kinematics. The arrays of a joint are read-only: change its geometry by
assigning its attributes (``joint.origin_translation = [0, 0, 0.3]``), never in place.

Three subclasses describe a joint in another way, and build the same object:

* :class:`~ikpy.link.URDFLink`: a joint described as in a URDF, the one produced by the URDF and BVH parsers
  (the MJCF parser produces plain :class:`~ikpy.link.Joint` links).
* :class:`~ikpy.link.OriginLink`: the origin of the chain, a fixed identity transformation. Chains imported
  from a file start with one, named ``Base link``.
* :class:`~ikpy.link.DHLink`: a revolute link in the Denavit-Hartenberg representation, with the parameters
  ``d``, ``a``, ``alpha`` and ``theta``. ``convention="classic"`` (the default) uses the frame
  ``Rz(theta) Tz(d) Tx(a) Rx(alpha)``, which is the origin ``Tz(d) Rz(theta)``, the rotation about z, then the
  post transform ``Tx(a) Rx(alpha)``; ``convention="modified"`` uses Craig's convention,
  ``Rx(alpha) Tx(a) Rz(theta) Tz(d)``.

For example, a planar arm described with DH parameters:

.. code-block:: python

   from ikpy.chain import Chain
   from ikpy.link import OriginLink, DHLink

   arm = Chain([
       OriginLink(),
       DHLink(name="shoulder", a=0.3, bounds=(-3.14, 3.14)),
       DHLink(name="elbow", a=0.25, bounds=(-3.14, 3.14)),
   ])

If your robot uses another representation, the simplest is to compute its origin and post transform and build
a :class:`~ikpy.link.Joint`, as :class:`~ikpy.link.DHLink` does. A subclass of :class:`~ikpy.link.Link` that
implements :meth:`~ikpy.link.Link.get_link_frame_matrix` (the 4x4 frame of the link for a joint value) also
works with the NumPy backend, more slowly: the inverse kinematics then estimate the Jacobian by finite
differences. The JAX backend only knows :class:`~ikpy.link.Joint` links.

Creating a chain
----------------

* From a robot description (URDF, MJCF or BVH) or a pre-created JSON chain: see :doc:`importing`. When a
  description of your robot exists or can be written, this is the recommended way.
* Manually: give the list of links to the constructor, for example for the robot above:

  .. code-block:: python

     chain = Chain([origin_link, link1, link2, end_link], name="arm")

  See :doc:`getting_started` for a complete example.

Chains are saved with :meth:`~ikpy.chain.Chain.to_json_file` and loaded back with
:meth:`~ikpy.chain.Chain.from_json_file`, and two chains are joined with :meth:`~ikpy.chain.Chain.concat`.

.. _ug-active-links-mask:

Active and held links
---------------------

Sometimes you want some links to appear in your chain, but not to be moved by the inverse kinematics. For
example, the arm chain of a humanoid could begin at the hip and go through the shoulder down to the hand,
while only the arm itself should move: the links before the shoulder are held.

This is what the ``active_links_mask`` does. It takes one element per link:

* ``True`` for an active link, moved by the inverse kinematics;
* a number for a held link, which stays at that value.

For the robot above, to move Link 1 and Link 2 only:

.. code-block:: python

   chain = Chain([origin_link, link1, link2, end_link], active_links_mask=[0, True, True, 0])

Here, in a chain of 4 links, every link but the third one is active:

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/link-mask.png
   :alt: The third link of the chain is held

The constructor and every importer (``from_urdf_file``, ``from_mjcf_file``, ``from_bvh_file``) take the
``active_links_mask`` argument.

Without a mask, every link is active, except the fixed links, held at 0, and the prismatic links without a
bound, held at 0 clipped to their bounds (an active prismatic link must have finite bounds). The mask of a
chain is available as :attr:`~ikpy.chain.Chain.links_mask`, to edit and give back:

.. code-block:: python

   chain = Chain.from_bvh_file("capture.bvh", base="Hips", tip="LeftHand")
   mask = chain.links_mask  # the position of the hips is held
   mask[4] = 0              # hold one more link
   chain = Chain.from_bvh_file("capture.bvh", base="Hips", tip="LeftHand", active_links_mask=mask)

A configuration given as ``initial_position`` to the inverse kinematics mirrors the mask: a starting value
for each active link, ``False`` for each held link, which takes the value of the mask:

.. code-block:: python

   chain = Chain.from_urdf_file("robot.urdf", active_links_mask=[0, 0.3, True, True, True, 0])
   joints = chain.inverse_kinematics(target_position, initial_position=[False, False, 0.1, 0.5, -0.2, False])

A number given for a held link in ``initial_position`` is replaced by the value of the mask, with a warning.

.. note::

   ``False`` in the ``active_links_mask`` (an inactive link reading its value from the starting point) is
   deprecated since IKPy 4.5 and emits a ``FutureWarning``: give the value at which to hold the link instead.
   The last link is usually the end effector: setting it active emits a warning.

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
   chain.mimic_dependencies   # e.g. [(3, 1, -1.0, 0.0)]: link 3 = -1 * link 1 + 0

When the master of a mimicking joint is not in the chain (the fingers of a gripper are usually siblings),
the joint is kept inactive with a warning, and takes the value given in the joint vector.
