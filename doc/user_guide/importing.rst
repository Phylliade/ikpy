Importing a robot
=================

IKPy builds chains from three robot description formats, URDF, MuJoCo MJCF and BVH, and from its own JSON
files.

.. _ug-selecting-a-chain:

Selecting a chain: base and tip
-------------------------------

A robot description is a tree. A chain is the path from a ``base`` element to a ``tip`` element, and that
path is unique, so the two names are all it takes to select a chain, in every format:

.. code-block:: python

   from ikpy.chain import Chain

   chain = Chain.from_urdf_file("baxter.urdf", base="base", tip="left_gripper", tip_offset=[0, 0, 0.1])
   chain = Chain.from_mjcf_file("ur5e.xml", base="base", tip="wrist_3_link")
   chain = Chain.from_bvh_file("walk.bvh", base="Hips", tip="LeftHand")

* ``base`` defaults to the root of the file, and ``tip`` to the only leaf below ``base``. When the tree
  branches below ``base``, the error lists the leaves to choose from.
* ``tip_offset`` adds a fixed translation at the end of the chain, in the frame of its last joint, as a fixed
  joint named ``last_joint``: typically the tool center point.
* These arguments are keyword-only.

.. note::

   Before IKPy 4.3, chains were selected with ``base_elements`` (an ordered list of the link and joint names
   to follow), ``base_element_type`` and ``last_link_vector``. They were removed in IKPy 5.0: see
   :doc:`migrating_to_5`. The JSON files saved with them still load.

The helpers behind this selection, shared by the three parsers, are in :mod:`ikpy.selection`.

URDF
----

URDF parsing is done by :meth:`Chain.from_urdf_file <ikpy.chain.Chain.from_urdf_file>`:

.. code-block:: python

   chain = Chain.from_urdf_file("poppy_ergo.URDF")

URDF and IKPy conventions
~~~~~~~~~~~~~~~~~~~~~~~~~

A URDF robot is made of links and joints: each joint represents a motor, and connects two links, its parent
link and its child link. The chain of IKPy is made of the URDF *joints*: each one becomes a
:class:`~ikpy.joint.Joint`, while the URDF links only serve to select the chain. (Before IKPy 5.0, the joints of
IKPy were called links, as in the Matlab robotics toolbox.)

Here is a robot arm in the URDF style:

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/urdf-convention.png
   :alt: A robot arm in the URDF convention

In the URDF style, the robot begins and ends with a URDF link, which has no counterpart in the IKPy
representation. That is why IKPy adds a joint at the beginning of the chain (the origin joint,
:meth:`Joint.origin() <ikpy.joint.Joint.origin>`, named ``Base link``),
and, with ``tip_offset``, one at the end:

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/ikpy-convention.png
   :alt: The same arm in the IKPy convention

In a URDF, ``base`` and ``tip`` can name a link or a joint. The chain starts with the joints under a base
link, or with a base joint itself. When a link and a joint share a name, the name means the link;
``{"name": "left_hand", "type": "joint"}`` says otherwise.

Supported elements
~~~~~~~~~~~~~~~~~~

* ``revolute``, ``continuous`` (a revolute joint without limits), ``prismatic`` and ``fixed`` joints.
  ``floating`` and ``planar`` joints are treated as fixed, with a warning, as KDL does.
* Joint limits become the bounds of the joints.
* A joint without ``<axis>`` uses the URDF default axis (1, 0, 0); a non-unit axis is normalized with a
  warning.
* ``mimic`` joints: see :ref:`ug-mimic-joints`.
* xacro files must be expanded first (``xacro robot.urdf.xacro > robot.urdf``).

URDF utils
~~~~~~~~~~

:mod:`ikpy.urdf.utils` contains functions to analyze a URDF file. A URDF being a tree,
:func:`~ikpy.urdf.utils.get_urdf_tree` parses it and returns that tree, and can render it as a graph
(this needs ``graphviz``, installed by the ``plot`` extra):

.. code-block:: python

   from ikpy.urdf import utils

   dot, urdf_tree = utils.get_urdf_tree("baxter.urdf", root_element="base", out_image_path="baxter")

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/baxter_tree.png
   :alt: The tree of the Baxter URDF

It is a convenient way to find the names to give as ``base`` and ``tip``.

MuJoCo (MJCF)
-------------

:meth:`Chain.from_mjcf_file <ikpy.chain.Chain.from_mjcf_file>` reads MuJoCo XML models. ``base`` and ``tip``
name bodies:

.. code-block:: python

   chain = Chain.from_mjcf_file("ur5e.xml", base="base", tip="wrist_3_link")

The parser supports the MuJoCo compiler settings and default classes (including ``childclass``
inheritance). :func:`ikpy.mjcf.MJCF.get_body_names` and :func:`ikpy.mjcf.MJCF.get_joint_names` list the
elements of a model.

* ``hinge`` and ``slide`` joints become revolute and prismatic joints, rotating around their anchor
  (``pos``) like in MuJoCo. The frame after each joint is the frame of its body, like the ``xpos`` and
  ``xmat`` of MuJoCo, whatever the anchor.
* A ``ball`` joint becomes three revolute joints, ``<joint>_x``, ``<joint>_y`` and ``<joint>_z``, rotating
  around the axes of the joint frame in that order, each bounded by the joint's ``range``.
  :func:`ikpy.mjcf.utils.ball_joint_angles_to_quat` and :func:`ikpy.mjcf.utils.quat_to_ball_joint_angles`
  convert their angles to and from the ``(w, x, y, z)`` quaternion of the joint in MuJoCo's ``qpos``:

  .. code-block:: python

     from ikpy.mjcf import utils as mjcf_utils

     angles = chain.inverse_kinematics(target_position)
     i = [joint.name for joint in chain.joints].index("shoulder_x")
     quat = mjcf_utils.ball_joint_angles_to_quat(angles[i:i + 3])

* ``free`` joints are treated as fixed.

BVH motion capture
------------------

:meth:`Chain.from_bvh_file <ikpy.chain.Chain.from_bvh_file>` builds a chain from any path of the skeleton of
a BVH (Biovision Hierarchy) file, and :func:`ikpy.bvh.BVH.get_bvh_motion` returns the motion of the file,
one joint vector per frame, to replay on it:

.. code-block:: python

   from ikpy.chain import Chain
   from ikpy.bvh import BVH

   chain = Chain.from_bvh_file("walk.bvh", base="Hips", tip="LeftHand", scale=0.01)

   trajectory, frame_time = BVH.get_bvh_motion("walk.bvh", base="Hips", tip="LeftHand", scale=0.01)
   hand_frames = [chain.forward_kinematics(joints) for joints in trajectory]

Each channel of a BVH joint becomes one joint of the chain (``Hips_Zrotation``, ``Hips_Xrotation``...), so
the chain follows the exact rotation order of the file, and the zero joint vector is the rest pose of the
skeleton. BVH files have no unit: ``scale`` converts them to meters. :func:`ikpy.bvh.BVH.get_joint_names` lists
the joints of a file. The position channels (such as the position of the hips) are prismatic joints without
bounds, held at 0 by default (see :ref:`ug-active-joints-mask`).

.. _ug-precreated-chains:

Pre-created chains
------------------

:meth:`Chain.from_json_file <ikpy.chain.Chain.from_json_file>` loads a chain saved with
:meth:`~ikpy.chain.Chain.to_json_file`. The ``resources`` directory of the repository contains chains for
several robots (Baxter, Pepper, Poppy...), instead of creating them by hand:

.. code-block:: python

   baxter_left_arm_chain = Chain.from_json_file("resources/baxter/baxter_left_arm.json")
   baxter_right_arm_chain = Chain.from_json_file("resources/baxter/baxter_right_arm.json")
   baxter_pedestal_chain = Chain.from_json_file("resources/baxter/baxter_pedestal.json")
   baxter_head_chain = Chain.from_json_file("resources/baxter/baxter_head.json")

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/precreated_robot.png
   :alt: The chains of Baxter

A JSON chain lives next to its URDF file: it stores the name of that file, the selection (``base``, ``tip``,
``tip_offset``) and the ``joints_mask`` (named ``active_joints_mask`` in IKPy 5.0 and ``active_links_mask``
before IKPy 5.0, both of which still load; without it, the default mask applies). ``to_json_file`` writes it in the directory of the URDF, named
after the chain. The ``generate_chains.py`` scripts of the ``resources`` directory show how the bundled
chains were created. See the
`Baxter <https://github.com/Phylliade/ikpy/blob/master/tutorials/Precreated%20chain%20-%20Baxter.ipynb>`_
and `Pepper <https://github.com/Phylliade/ikpy/blob/master/tutorials/Precreated%20chain%20-%20Pepper.ipynb>`_
notebooks.

IKPy was also integrated in `pypot <https://github.com/poppy-project/pypot>`_, the library of the Poppy
robots, whose creatures expose their kinematic chains as IKPy chains (for example ``l_arm_chain`` and
``r_arm_chain`` on the Poppy Torso).
