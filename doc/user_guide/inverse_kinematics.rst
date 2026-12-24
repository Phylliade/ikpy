Inverse kinematics
==================

The inverse kinematics is the main feature of IKPy: finding the joint positions that bring the tip of a
chain to a target.

The IK API
----------

The inverse kinematics is provided by:

* :meth:`Chain.inverse_kinematics <ikpy.chain.Chain.inverse_kinematics>`, which takes the target as a
  position and an optional orientation;
* :meth:`Chain.inverse_kinematics_frame <ikpy.chain.Chain.inverse_kinematics_frame>`, which takes a full
  4x4 target frame in homogeneous coordinates (position and orientation), such as the one returned by
  :meth:`~ikpy.chain.Chain.forward_kinematics`;
* :meth:`~ikpy.chain.Chain.inverse_kinematics_trajectory` and
  :meth:`~ikpy.chain.Chain.inverse_kinematics_trajectory_frame`, for a sequence of targets (see
  :ref:`ug-trajectories`).

The first one builds a frame and calls the second one; both share the same options. To reach a target
position:

.. code-block:: python

   joints = baxter_left_arm_chain.inverse_kinematics(target_position=[0.1, 0.5, -0.1])

The result has one value per joint, the inactive ones included. To reach a frame:

.. code-block:: python

   frame = chain.forward_kinematics(some_joints)
   joints = chain.inverse_kinematics_frame(frame, orientation_mode="all")

For targets with an orientation, see :doc:`orientation`.

How it works
------------

IKPy solves the inverse kinematics as an optimization problem: it minimizes the distance between the frame
of the tip and the target, within the bounds of the active joints, with SciPy. The default optimizer is
`scipy.optimize.least_squares <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html>`__; ``optimizer="scalar"`` uses `scipy.optimize.minimize <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>`__ instead
(the default before IKPy 3.3). The least squares optimizer gets the exact Jacobian of the residual,
computed from the precomputed transformations of the joints (see :ref:`ug-joints`), rather than an estimate by
finite differences.

The residual minimized by the solver is available as :func:`ikpy.inverse_kinematics.target_error`, to check
a solution:

.. code-block:: python

   import numpy as np
   from ikpy.inverse_kinematics import target_error

   error = np.linalg.norm(target_error(chain, joints, frame, orientation_mode="all"))

A target out of reach gets the closest configuration the optimizer finds, without an error, but with a
warning: see below.

When the target is not reached
------------------------------

When the solution misses the target by more than ``max_position_error`` (1e-4 m by default) or
``max_orientation_error`` (1e-3 rad, the angle between the targeted and the reached orientation), the inverse
kinematics emit an :class:`ikpy.IKConvergenceWarning <ikpy.inverse_kinematics.IKConvergenceWarning>`. Either the target is out of reach, or the optimizer
stopped in a local minimum: the warning gives the errors and what to do, typically trying several starting
points (see :ref:`ug-multi-start`). A multi-start warns once, on its best solution, and a trajectory once for
all its steps.

The returned configuration is still the closest one found. Change the tolerances, or give ``None`` to not check
one of them, or use the standard warning filters:

.. code-block:: python

   import warnings
   import ikpy

   chain.inverse_kinematics(target, max_position_error=1e-3)
   warnings.simplefilter("error", ikpy.IKConvergenceWarning)   # an error rather than a warning
   warnings.simplefilter("ignore", ikpy.IKConvergenceWarning)  # silence it

Optimizer options
-----------------

Two arguments bound the work of the optimizer, and they mean the same thing whichever optimizer and backend
you use:

.. code-block:: python

   chain.inverse_kinematics(
       target_position=target,
       optimizer_budget=10,  # approximate number of evaluations allowed
       tol=1e-4,             # convergence tolerance
   )

``optimizer_budget`` is a budget rather than a hard cap: an optimizer finishing a gradient estimation can
overshoot it slightly. Use it to trade accuracy for speed in real-time loops.

Everything else goes through ``optimizer_kwargs``, forwarded as-is to the SciPy optimizer in use:

.. code-block:: python

   chain.inverse_kinematics(target_position=target, optimizer_kwargs={"loss": "soft_l1"})

The bounds are derived from the limits of the joints, so they cannot be set there, and neither can an option
that ``optimizer_budget`` or ``tol`` already sets. On the JAX backend, giving ``optimizer_kwargs`` selects its
scipy solver (see :ref:`ug-jax-backend`), to which they are forwarded.

``joint_motion_weight`` makes moving the joints away from the starting point cost, against the error on the
target: the optimizer minimizes ``||error||^2 + joint_motion_weight^2 * ||x - x0||^2``. Among the
configurations that reach the target, it prefers the one closest to the starting point; when the target is out
of reach or near a singularity, it trades a little accuracy for a smaller motion. With a weight ``w``, moving
the joints by 1 rad costs as much as missing the target by ``w`` meters. It needs a single starting point, so
it is refused with the multi-start below.

.. note::

   ``max_iter`` was ignored for several versions and is deprecated since IKPy 4.1: use
   ``optimizer_budget``. On the JAX backend, ``scipy_max_nfev`` is deprecated in the same way.
   ``regularization_parameter`` is the deprecated name of ``joint_motion_weight`` since IKPy 4.8. From IKPy
   3.3 to 4.7, it biased the solution instead of pulling it towards the starting point.

.. _ug-multi-start:

Starting points and multi-start
-------------------------------

The optimizer is local: it converges to the solution closest to its starting point, ``initial_position``
(by default 0 for every active joint, the value of the mask for every held joint). In the usual case, give the
current configuration of the robot:

.. code-block:: python

   joints = chain.inverse_kinematics(target_position, initial_position=current_joints)

A configuration given as ``initial_position`` mirrors the ``active_joints_mask``: a number for each active
joint, and for each held joint either ``False`` or the value of the mask (see :ref:`ug-active-joints-mask`).
So the previous solution can be given back as it is, which is the usual warm start:

.. code-block:: python

   joints = chain.inverse_kinematics(target_position)
   # A nearby target, starting from the previous solution
   joints = chain.inverse_kinematics(next_target_position, initial_position=joints)

When a single start lands in a poor local minimum, give several starting points: the best solution is
returned.

.. code-block:: python

   # 20 starting points drawn in the joint limits
   chain.inverse_kinematics(target, initial_position=20)

   # The given points, plus 9 drawn ones
   chain.inverse_kinematics(target, initial_position={"points": [current_joints], "n": 9, "seed": 0})

   # 10 drawn points, reproducible
   chain.inverse_kinematics(target, initial_position={"n": 10, "seed": 0})

   # The starting points themselves, a list of configurations of shape (n_starts, n_joints)
   chain.inverse_kinematics(target, initial_position=[home_joints, current_joints])

Starting points are drawn uniformly within the bounds of the active joints, and within a full turn for a
revolute joint without bounds.

To get every distinct solution of a target rather than the best one (elbow up and elbow down, wrist
flipped...), ``chain._inverse_kinematics_solutions_frame(frame, initial_position=20, max_error=1e-3)``
returns them sorted by error. It is kept out of the main API, but documented for that use.

.. _ug-trajectories:

Trajectories
------------

A single IK call jumps to the solution closest to its starting point, which can be far from where the robot
is. To move from one pose to another, interpolate the frames and solve them in sequence: each step starts
from the previous solution, so the joint motion stays continuous:

.. code-block:: python

   from ikpy.utils import geometry

   start = chain.forward_kinematics(current_joints)
   end = geometry.to_transformation_matrix(target_position, target_orientation)
   frames = geometry.interpolate_frames(start, end, n_steps=50)   # straight line, constant-speed rotation

   trajectory = chain.inverse_kinematics_trajectory_frame(frames, initial_position=current_joints, orientation_mode="all")
   for joints in trajectory:   # one row per frame
       robot.move_to(joints)

:meth:`~ikpy.chain.Chain.inverse_kinematics_trajectory` takes arrays of positions and orientations instead of
frames. Any list of frames works, such as the waypoints of a path planner. An int or a dict as
``initial_position`` runs the multi-start on the first step, which picks the branch of solutions the
trajectory then follows, and ``joint_motion_weight`` pulls every step towards the previous one, which keeps the
motion on one branch of solutions where the starting point alone does not. The first step is pulled towards
``initial_position``, unless it runs the multi-start.

.. _ug-jax-backend:

The JAX backend
---------------

Kinematics can also run on `JAX <https://jax.readthedocs.io>`_, compiled just in time. It is optional:

.. code-block:: bash

   pip install 'ikpy[jax]'

Select it with ``backend="jax"``, on ``forward_kinematics`` and on every inverse kinematics method:

.. code-block:: python

   joints = chain.inverse_kinematics(target_position=[0.5, 0.2, 0.3], backend="jax")

Since IKPy 5.0, the JAX backend solves the inverse kinematics with a Levenberg-Marquardt solver written in
JAX: the whole solve is compiled in one piece, without going back to Python at each iteration, which makes it
several times faster than the NumPy backend. ``optimizer_budget``, ``tol`` and ``joint_motion_weight`` work as
on the NumPy backend. A multi-start (see :ref:`ug-multi-start`) solves all its starting points at once, which
makes many starting points affordable:

.. code-block:: python

   joints = chain.inverse_kinematics_frame(frame, initial_position={"points": [current], "n": 15, "seed": 0},
                                           orientation_mode="all", backend="jax")

JAX computes in float32 unless its float64 mode is enabled, which the precision of the solution follows
(about 1e-7 m in float32): enable it with ``jax.config.update("jax_enable_x64", True)`` before using JAX.

The former solver, `scipy.optimize.least_squares <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html>`__
driven with the Jacobian computed by JAX, stays available with ``solver="scipy"``, and is selected as soon as
``optimizer_kwargs`` or one of its ``scipy_*`` options is given:

.. code-block:: python

   chain.inverse_kinematics(
       target_position=target,
       backend="jax",
       solver="scipy",
       scipy_method="trf",            # "trf", "dogbox" or "lm"
       scipy_x_scale="jac",           # auto-scaling (default)
       use_analytical_jacobian=True,  # False for finite differences
   )

Options meant for the NumPy optimizer only (such as ``optimizer="scalar"``) are ignored by the JAX backend,
with a warning.

The forward kinematics of a chain are compiled when the JAX backend is first used (well under a second), and
the inverse kinematics on their first call, separately for each mode: the orientation mode, with or without
``joint_motion_weight``, a single start or a multi-start, and the scipy solver. Each new mode thus compiles
again on its first use (about a second), then runs compiled. ``jax_precompile=False``, on
the constructor or ``from_urdf_file``, defers the compilation of the forward kinematics to their first call
too. Editing the geometry, the bounds or the active mask of a chain after its first use compiles it again on the
next call with the JAX backend, as the NumPy backend follows the edit. See :mod:`ikpy.jax_backend`.
