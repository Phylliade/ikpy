Plotting
========

Plotting needs matplotlib, installed by the ``plot`` extra (``pip install 'ikpy[plot]'``).

The plotting goes through the :meth:`~ikpy.chain.Chain.plot` method of a chain, which takes a joint vector
and a matplotlib 3D axes object. With ``ax=None``, it creates a new figure, and ``show=True`` displays it:

.. code-block:: python

   chain.plot(joints, None, show=True)

Creating an axes object
-----------------------

:func:`ikpy.utils.plot.init_3d_figure` creates a figure with a 3D axes object, and draws the axes of the
absolute frame:

.. code-block:: python

   import matplotlib.pyplot as plt
   from ikpy.utils import plot as plot_utils

   fig, ax = plot_utils.init_3d_figure()
   chain.plot(joints, ax)
   plt.show()

Plotting several chains on the same figure
------------------------------------------

Say you have two chains, ``left_arm`` and ``right_arm``, each one an arm of a humanoid, and you want to
display them on the same figure: pass the same axes object to their ``plot`` methods.

.. code-block:: python

   fig, ax = plot_utils.init_3d_figure()
   left_arm.plot(left_joints, ax)
   right_arm.plot(right_joints, ax)
   plt.show()

.. image:: https://raw.githubusercontent.com/Phylliade/ikpy/master/tutorials/assets/precreated_robot.png
   :alt: Several chains of Baxter on the same figure

Plotting a target
-----------------

For the inverse kinematics, it is useful to display the target along with the chain: pass a 3D vector to
the ``target`` parameter.

.. code-block:: python

   target = [0.1, 0.5, -0.1]
   fig, ax = plot_utils.init_3d_figure()
   chain.plot(chain.inverse_kinematics(target), ax, target=target)
   plt.show()

:mod:`ikpy.utils.plot` also provides :func:`~ikpy.utils.plot.plot_frame`, to draw the axes of a 4x4 frame
(for example an orientation target), and :func:`~ikpy.utils.plot.plot_target_trajectory`, to draw a sequence
of targets.
