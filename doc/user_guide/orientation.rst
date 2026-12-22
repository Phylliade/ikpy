Orientation
===========

In 3D, an orientation is not a single vector, but a full frame. IKPy gives two options to target an
orientation:

* on a single axis;
* on the full frame.

Consider a robot hand with a pointing finger:

* targeting a single axis means that the finger must point in a given direction, whatever the orientation of
  the palm;
* targeting the full frame means that the finger must point in a given direction, and the palm must have a
  given orientation too.

A live version of these examples is available in the
`Orientation notebook <https://github.com/Phylliade/ikpy/blob/master/tutorials/Orientation.ipynb>`_.

Orientation on a single axis
----------------------------

Give:

* ``target_orientation``: a target unit vector, in the absolute frame;
* ``orientation_mode``: the axis of the tip of the chain that must match this vector, ``"X"``, ``"Y"`` or
  ``"Z"``.

Here, the X axis of Baxter's left arm (relative to its last joint) must match the absolute Z axis:

.. code-block:: python

   joints = baxter_left_arm_chain.inverse_kinematics(
       target_position=[0.1, 0.5, -0.1],
       target_orientation=[0, 0, 1],
       orientation_mode="X",
   )

The X axis of the arm (in green) is aligned with the Z axis of the absolute frame (in orange):

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/orientation_one_axis.png
   :alt: Orientation on a single axis

Orientation on the full frame
-----------------------------

Give a 3x3 orientation matrix (an orthogonal matrix, whose columns are the axes of the target frame, in the
absolute frame) and ``orientation_mode="all"``:

.. code-block:: python

   import numpy as np

   joints = baxter_left_arm_chain.inverse_kinematics(
       target_position=[0.1, 0.2, 0.8],
       target_orientation=np.eye(3),
       orientation_mode="all",
   )

The axes of the arm frame are all aligned with the absolute axes (the figure shows another position of the
arm):

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/orientation_full_frame.png
   :alt: Orientation on the full frame

Orientation only
----------------

Without ``target_position``, only the orientation is targeted:

.. code-block:: python

   joints = chain.inverse_kinematics(target_orientation=[0, 0, 1], orientation_mode="Z")

Orientation and position
------------------------

IKPy handles both orientation and position at the same time. In some difficult cases, reaching a target
position and orientation at once may be hard, or even impossible. Here, from the default starting point, the
optimizer stops in a local minimum, away from the target, with an
:class:`ikpy.IKConvergenceWarning <ikpy.inverse_kinematics.IKConvergenceWarning>`:

.. code-block:: python

   import numpy as np

   target_position = [0.3, 0.3, 0.5]
   target_orientation = np.eye(3)

   joints = baxter_left_arm_chain.inverse_kinematics(target_position, target_orientation, orientation_mode="all")

A solution is then to split the problem in two steps:

1. reach the target position;
2. from this configuration, reach the target position and orientation.

.. code-block:: python

   position_only = baxter_left_arm_chain.inverse_kinematics(target_position)
   # The first solution is given back as it is, as the starting point of the second step
   joints = baxter_left_arm_chain.inverse_kinematics(target_position, target_orientation, orientation_mode="all",
                                                     initial_position=position_only)

Several starting points often help too (see :doc:`inverse_kinematics`), and reach this target as well:

.. code-block:: python

   joints = baxter_left_arm_chain.inverse_kinematics(target_position, target_orientation, orientation_mode="all",
                                                     initial_position=20)

Orientation conversions
-----------------------

IKPy works with rotation matrices. To exchange orientations with ROS, Unity or Blender,
:mod:`ikpy.utils.geometry` converts the rotation part of a frame to and from quaternions, roll-pitch-yaw
angles and arbitrary Euler sequences:

.. code-block:: python

   from ikpy.utils import geometry

   frame = chain.forward_kinematics(joints)
   quaternion = geometry.rotation_matrix_to_quaternion(frame)                     # (x, y, z, w), as in ROS and Unity
   quaternion = geometry.rotation_matrix_to_quaternion(frame, scalar_first=True)  # (w, x, y, z), as in Blender
   roll, pitch, yaw = geometry.rotation_matrix_to_rpy(frame)                      # URDF convention
   angles = geometry.rotation_matrix_to_euler(frame, "ZYX", degrees=True)

   # And back, as an orientation target for the inverse kinematics
   target_orientation = geometry.quaternion_to_rotation_matrix(quaternion, scalar_first=True)
   joints = chain.inverse_kinematics(target_position, target_orientation, orientation_mode="all")

:func:`~ikpy.utils.geometry.euler_to_rotation_matrix` converts Euler angles back, and
:func:`~ikpy.utils.geometry.to_transformation_matrix` builds a 4x4 frame from a position and a rotation
matrix, to give to :meth:`~ikpy.chain.Chain.inverse_kinematics_frame`.
