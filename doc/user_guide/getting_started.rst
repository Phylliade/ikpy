Getting started
===============

This page introduces the basic concepts of IKPy. A live version is available in the
`Quickstart notebook <https://github.com/Phylliade/ikpy/blob/master/tutorials/Quickstart.ipynb>`_.

Installation
------------

.. code-block:: bash

   pip install ikpy            # NumPy and SciPy only
   pip install 'ikpy[plot]'    # adds matplotlib (plotting) and graphviz (URDF trees)
   pip install 'ikpy[jax]'     # adds the optional JAX backend

The Chain object
----------------

The :class:`~ikpy.chain.Chain` is the main object you will work with: a list of joints you can move,
inspect and plot. There are several ways to create one:

* from a robot description: a URDF, MuJoCo (MJCF) or BVH file;
* from a pre-created JSON chain;
* manually, from a list of joints.

From a robot description
~~~~~~~~~~~~~~~~~~~~~~~~

If your robot has a URDF file, it will work:

.. code-block:: python

   from ikpy.chain import Chain

   my_chain = Chain.from_urdf_file("poppy_ergo.URDF")

A robot description is a tree. When it branches (a humanoid, a robot with two arms...), give the ``base``
and the ``tip`` of the chain you want; the path between them is found automatically:

.. code-block:: python

   left_arm = Chain.from_urdf_file("baxter.urdf", base="base", tip="left_gripper")

MuJoCo and motion capture files are read the same way, with :meth:`~ikpy.chain.Chain.from_mjcf_file` and
:meth:`~ikpy.chain.Chain.from_bvh_file`. See :doc:`importing` for all the options.

From a pre-created JSON chain
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``resources`` directory of the repository contains ready-made chains, for example the left arm of
Baxter:

.. code-block:: python

   baxter_left_arm_chain = Chain.from_json_file("resources/baxter/baxter_left_arm.json")

See :ref:`ug-precreated-chains`.

Manually
~~~~~~~~

If your robot has no description file (yet), create the joints yourself, with lengths in meters. The last joint
is the end effector: a fixed joint, placed at the tip of the hand, that only carries a position:

.. code-block:: python

   from ikpy.chain import Chain
   from ikpy.joint import Joint

   left_arm_chain = Chain(name="left_arm", joints=[
       Joint.origin(),
       Joint(
           name="shoulder",
           origin_translation=[-0.10, 0, 0.05],
           origin_orientation=[0, 1.57, 0],
           rotation=[0, 1, 0],
       ),
       Joint(
           name="elbow",
           origin_translation=[0.25, 0, 0],
           origin_orientation=[0, 0, 0],
           rotation=[0, 1, 0],
       ),
       Joint(
           name="wrist",
           origin_translation=[0.22, 0, 0],
           origin_orientation=[0, 0, 0],
           rotation=[0, 1, 0],
       ),
       Joint(
           name="hand",
           origin_translation=[0.08, 0, 0],
           joint_type="fixed",
       ),
   ])

See :doc:`chain` for the other ways to describe a joint.

Forward kinematics: where is my chain?
--------------------------------------

Call :meth:`~ikpy.chain.Chain.forward_kinematics` with the position of each joint, one value per joint
of the chain (inactive joints included):

.. code-block:: python

   frame = left_arm_chain.forward_kinematics([0] * len(left_arm_chain.joints))

This returns the 4x4 transformation matrix of the tip of the chain, in homogeneous coordinates:

* ``frame[:3, :3]`` is the orientation of the end effector;
* ``frame[:3, 3]`` is its position.

Pass ``full_kinematics=True`` to get the frame of every joint instead.

Inverse kinematics: move my chain to a target
---------------------------------------------

:meth:`~ikpy.chain.Chain.inverse_kinematics` returns the joint positions that bring the tip of the chain to
a target:

.. code-block:: python

   joints = baxter_left_arm_chain.inverse_kinematics([0.1, 0.5, -0.1])

The result has one value per joint, the inactive ones included, so it can be given back to
``forward_kinematics`` or ``plot``. Targets can also include an orientation, and a frame returned by
``forward_kinematics`` can be given directly to :meth:`~ikpy.chain.Chain.inverse_kinematics_frame`. See
:doc:`inverse_kinematics` and :doc:`orientation`.

Plotting your chain
-------------------

With matplotlib installed, :meth:`~ikpy.chain.Chain.plot` displays a chain in a given configuration, here
the one returned by the inverse kinematics:

.. code-block:: python

   import matplotlib.pyplot as plt
   from ikpy.utils import plot as plot_utils

   fig, ax = plot_utils.init_3d_figure()
   baxter_left_arm_chain.plot(joints, ax, target=[0.1, 0.5, -0.1])
   plt.show()

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/plotting.png
   :alt: A chain plotted with matplotlib

See :doc:`plotting` to display several chains on the same figure.
