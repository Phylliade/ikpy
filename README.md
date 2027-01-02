# IKPy

[![PyPI](https://img.shields.io/pypi/v/ikpy.svg)](https://pypi.python.org/pypi/ikpy/)

[![DOI](https://zenodo.org/badge/42932894.svg)](https://zenodo.org/doi/10.5281/zenodo.6551105)


![demo](two_arms.png)

![IKPy on the baxter robot](baxter.png)

## Demo

Live demos of what IKPy can do \(click on the image below to see the video\):


[![](http://img.youtube.com/vi/H0ysr5qSbis/0.jpg)](https://www.youtube.com/watch?v=H0ysr5qSbis)
[![](http://img.youtube.com/vi/Jq0-DkEwwj4/0.jpg)](https://www.youtube.com/watch?v=Jq0-DkEwwj4)

Also, a presentation of IKPy: [Presentation](https://github.com/Phylliade/ikpy/blob/master/tutorials/IKPy%20speech.pdf).

## Features

With IKPy, you can:

* Compute the **Inverse Kinematics** of every existing robot.
* Compute the Inverse Kinematics in **position, [orientation](./tutorials/Orientation.ipynb)**, or both
* Define your kinematic chain using **arbitrary representations**: DH (Denavit–Hartenberg), URDF, custom...
* Automatically import a kinematic chain from a **URDF file**, a **MuJoCo MJCF file** or a **BVH motion capture file**.
* Support for the URDF joint types `revolute`, `continuous`, `prismatic` and `fixed`, the MJCF `hinge`, `slide` and `ball` joints, and the rotation and position channels of BVH files
* Use pre-configured robots, such as [**baxter**](./tutorials/Precreated%20chain%20-%20Baxter.ipynb) or the **poppy-torso**
* IKPy is **precise** (up to 7 digits): the only limitation being your underlying model's precision, and **fast**: on a Franka Panda (7 joints), an inverse kinematics with position and full orientation takes about 4 ms with NumPy, 1.6 ms with the JAX backend.
* **Plot** your kinematic chain: no need to use a real robot (or a simulator) to test your algorithms!
* Define your own Inverse Kinematics methods.
* Utils to parse and analyze URDF files:

![](./tutorials/assets/baxter_tree.png)

Moreover, IKPy is a **pure-Python library**: the install is a matter of seconds, and no compiling is required.

## Installation

You have two options:

1. From PyPI \(recommended\) - simply run:

   ```bash
   pip install ikpy
   ```

   If you intend to plot your robot, you can install the plotting dependencies \(mainly `matplotlib`\):

   ```bash
   pip install 'ikpy[plot]'
   ```

   If you want to use the JAX backend, install the JAX dependencies:

   ```bash
   pip install 'ikpy[jax]'
   ```

2. From source - first download and extract the archive (or clone the repository), then run, from its directory:

   ```bash
   pip install .
   ```

## Quickstart

Follow this IPython [notebook](https://github.com/Phylliade/ikpy/blob/master/tutorials/Quickstart.ipynb).

## Selecting a chain

A robot description is a tree. A chain is the path from a `base` element to a `tip` element, and that path is unique, so the two names are all it takes, in every format:

```python
chain = Chain.from_urdf_file("baxter.urdf", base="base", tip="left_gripper", tip_offset=[0, 0, 0.1])
chain = Chain.from_mjcf_file("ur5e.xml", base="base", tip="wrist_3_link")
chain = Chain.from_bvh_file("walk.bvh", base="Hips", tip="LeftHand")
```

`base` defaults to the root of the file and `tip` to the only leaf below `base`; when the tree branches, the error lists the leaves to choose from. In a URDF, `base` and `tip` can name a link or a joint; when a link and a joint share a name, the name means the link, and `{"name": "left_hand", "type": "joint"}` says otherwise. `tip_offset` adds a fixed translation at the end of the chain, in the frame of its last joint, typically the tool center point.

The former `base_elements`, `base_element_type` and `last_link_vector` arguments were removed in IKPy 5.0: see [Migrating to IKPy 5.0](./doc/user_guide/migrating_to_5.rst), in the user guide.

Since IKPy 5.0, the elements of a chain are called joints rather than links: `ikpy.joint.Joint` (formerly `URDFLink`), `Joint.from_dh` (`DHLink`), `Joint.origin()` (`OriginLink`), `chain.joints` and `active_joints_mask` (`chain.links` and `active_links_mask`). The former names still work, with a deprecation warning, until IKPy 6.0: see "Renamed: link becomes joint" in [Migrating to IKPy 5.0](./doc/user_guide/migrating_to_5.rst).

## Active and held joints

The `active_joints_mask` of a chain tells, for each joint, whether the inverse kinematics moves it (`True`) or holds it at a value (a number). A configuration given as `initial_position` mirrors it: a starting value for each active joint, and for each held joint either `False` or the value of the mask:

```python
chain = Chain.from_urdf_file("robot.urdf", active_joints_mask=[0, 0.3, True, True, True, 0])
joints = chain.inverse_kinematics(target_position, initial_position=[False, False, 0.1, 0.5, -0.2, False])
```

So a previous solution, or any configuration returned by IKPy, can be given back as it is: its held joints already have the values of the mask (a warm start, e.g. `initial_position=previous_joints`). A different number for a held joint is replaced by the value of the mask, with a warning. `False` in the `active_joints_mask`, an inactive joint reading its value from the starting point, is deprecated.

Without an `active_joints_mask`, every joint is active except the fixed ones, held at 0. An active prismatic joint must have bounds: one without, such as the position channels of a BVH skeleton, is held at 0 by default, and is an error if set to `True`. `chain.joints_mask` gives the mask of a chain, to edit and give back:

```python
# A tip with an End Site, so the chain ends with a fixed joint, held by the mask
chain = Chain.from_bvh_file("capture.bvh", base="Hips", tip="LFingers")
mask = chain.joints_mask  # the position of the hips is held
mask[4] = 0               # hold one more joint
chain = Chain.from_bvh_file("capture.bvh", base="Hips", tip="LFingers", active_joints_mask=mask)
```

To get every distinct solution of a target rather than the best one (elbow up and elbow down, wrist flipped...), `chain._inverse_kinematics_solutions_frame(frame, initial_position=20, max_error=1e-3)` returns them sorted by error; it is kept out of the main API but documented for that use.

## Several starting points (multi-start)

The optimizer is local: it converges to the solution closest to its starting point, `initial_position`. When that lands in a poor local minimum, give several starting points instead of one, and the best solution is returned:

```python
joints = chain.inverse_kinematics(target_position, target_orientation, orientation_mode="all", initial_position=20)
```

`initial_position` stays a single configuration in the usual case. An int draws that many starting points anywhere in the joint limits. A dict combines given points and drawn ones: `{"points": [current_joints, home_joints], "n": 8, "seed": 0}` starts from the two given configurations and 8 drawn points (`n` defaults to 0, so a dict with only `points` uses just those). A list of configurations, of shape `(n_starts, n_joints)`, gives the starting points themselves.

## Moving along a trajectory

A single IK call jumps to the solution closest to its starting point, which can be far from where the robot is. To move from one pose to another, interpolate the frames and solve them in sequence: each step starts from the previous solution, so the joint motion stays continuous:

```python
import numpy as np
from ikpy.utils import geometry

start = chain.forward_kinematics(current_joints)
end = geometry.to_transformation_matrix(target_position, target_orientation)
frames = geometry.interpolate_frames(start, end, n_steps=50)   # straight line, constant-speed rotation

trajectory = chain.inverse_kinematics_trajectory_frame(frames, initial_position=current_joints, orientation_mode="all")
for joints in trajectory:   # one row per frame
    robot.move_to(joints)
```

`inverse_kinematics_trajectory` takes arrays of positions and orientations instead of frames. Any list of frames works, so waypoints computed by a path planner (to go around an obstacle, for example) are solved the same way. `joint_motion_weight` pulls each step towards the previous one, which keeps the motion on the same branch of solutions where the starting point alone does not, at the price of some accuracy. An int or a dict as `initial_position` runs the multi-start on the first step, which picks the branch of solutions the trajectory then follows. A frame out of reach gets the closest configuration; check each step with the residual the solver minimizes:

```python
from ikpy.inverse_kinematics import target_error
errors = [np.linalg.norm(target_error(chain, joints, frame, "all")) for joints, frame in zip(trajectory, frames)]
```

## Optimizer configuration

Two arguments bound the work of the optimizer, and they mean the same thing whichever backend and
whichever optimizer you use:

```python
chain.inverse_kinematics(
    target_position=target,
    optimizer_budget=10,  # Approximate number of evaluations allowed
    tol=1e-4,             # Convergence tolerance
)
```

`optimizer_budget` is a budget rather than a hard cap: an optimizer finishing a gradient estimation
can overshoot it slightly. Use it to trade accuracy for speed in real-time loops.

Everything else goes through `optimizer_kwargs`, forwarded as-is to the SciPy optimizer in use
(`scipy.optimize.least_squares` by default, `scipy.optimize.minimize` for `optimizer="scalar"`; on the JAX
backend, giving `optimizer_kwargs` selects its scipy solver, see below):

```python
chain.inverse_kinematics(target_position=target, optimizer_kwargs={"loss": "soft_l1"})
```

The bounds are derived from the limits of the joints, so they cannot be set there, and neither can an
option that `optimizer_budget` or `tol` is already setting.

When the target is not reached (out of reach, or a local minimum), the inverse kinematics emit an
`ikpy.IKConvergenceWarning`, which explains what to do.

## JAX backend

IKPy includes an optional **JAX backend** (`pip install 'ikpy[jax]'`), selected with `backend="jax"` on `forward_kinematics` and on every inverse kinematics method:

```python
import numpy as np
from ikpy.chain import Chain

# Load your robot
chain = Chain.from_urdf_file("my_robot.urdf")

# Use the JAX backend for the IK
joints = chain.inverse_kinematics(target_position=[0.5, 0.2, 0.3], backend="jax")

# Follow a sequence of targets, each one starting from the previous solution (warm start)
targets = np.linspace([0.5, 0.2, 0.3], [0.5, -0.2, 0.3], 20)
for target in targets:
    joints = chain.inverse_kinematics(target_position=target, initial_position=joints, backend="jax")
```

Since IKPy 5.0:

* the JAX backend solves the inverse kinematics with a Levenberg-Marquardt solver written in JAX and compiled in one piece, by default. On a Franka Panda (7 joints, full orientation), an inverse kinematics takes about 1.6 ms, against 4.2 ms with NumPy;
* a multi-start (see above) solves all its starting points at once, in a batch, which makes many starting points affordable;
* the forward kinematics are compiled when the backend is first used, and the inverse kinematics on their first call, separately for each mode (orientation mode, `joint_motion_weight`, single start or multi-start, scipy solver): the first call of each new mode takes about a second, the following ones are fast;
* JAX computes in float32 unless its float64 mode is enabled, which the precision of the solution follows (about 1e-7 m in float32): enable it with `jax.config.update("jax_enable_x64", True)` before using JAX.

`optimizer_budget`, `tol` and `joint_motion_weight` work as on the NumPy backend. The former solver, `scipy.optimize.least_squares` driven with the JAX Jacobian, stays available with `solver="scipy"`; giving `optimizer_kwargs` or one of its `scipy_*` options selects it too:

```python
chain.inverse_kinematics(
    target_position=target,
    backend="jax",
    solver="scipy",
    optimizer_budget=10,           # Same argument as above
    scipy_method='trf',            # 'trf', 'dogbox', or 'lm'
    scipy_x_scale='jac',           # Auto-scaling (default, recommended)
)
```

NumPy has no compilation overhead, so it suits one-off computations and short scripts; JAX pays off when the same chain is solved many times, such as in trajectories, control loops and multi-starts.

## Motion capture (BVH) Support

IKPy also reads **BVH** (Biovision Hierarchy) motion capture files: any path of the skeleton becomes a chain, and the motion of the file can be replayed on it, frame by frame:

```python
from ikpy.chain import Chain
from ikpy.bvh import BVH

# From the hips to the left hand; the path in between is found automatically
chain = Chain.from_bvh_file("walk.bvh", base="Hips", tip="LeftHand", scale=0.01)

trajectory, frame_time = BVH.get_bvh_motion("walk.bvh", base="Hips", tip="LeftHand", scale=0.01)
hand_frames = [chain.forward_kinematics(joints) for joints in trajectory]
```

Each channel of a BVH joint becomes one joint of the chain (`Hips_Zrotation`, `Hips_Xrotation`...), so the chain follows the exact rotation order of the file. BVH files do not specify their unit: use `scale` to convert them to meters. `ikpy.bvh.BVH.get_joint_names` lists the joints of a file.

## MuJoCo (MJCF) Support

In addition to URDF, IKPy can import kinematic chains directly from **MuJoCo MJCF** XML files:

```python
from ikpy.chain import Chain

chain = Chain.from_mjcf_file("ur5e.xml", base="base", tip="wrist_3_link")
```

The parser supports MuJoCo compiler settings, default classes (including `childclass` inheritance) and `<frame>` elements, and provides helpers to inspect models (`ikpy.mjcf.MJCF.get_body_names`, `ikpy.mjcf.MJCF.get_joint_names`).

Hinge and slide joints become revolute and prismatic joints. A `ball` joint becomes three revolute joints, `<joint>_x`, `<joint>_y` and `<joint>_z`, which rotate around the axes of the joint frame in that order, each bounded by the joint's `range`. `ikpy.mjcf.utils.ball_joint_angles_to_quat` and `ikpy.mjcf.utils.quat_to_ball_joint_angles` convert their angles to and from the quaternion of the joint in MuJoCo's `qpos`:

```python
from ikpy.mjcf import utils as mjcf_utils

angles = chain.inverse_kinematics(target_position)
i = [joint.name for joint in chain.joints].index("shoulder_x")
quat = mjcf_utils.ball_joint_angles_to_quat(angles[i:i + 3])  # (w, x, y, z), as in MuJoCo's qpos
```

`free` joints are not supported and are treated as fixed.

## Orientation conversions

IKPy works with homogeneous matrices. To exchange orientations with ROS, Unity or Blender, `ikpy.utils.geometry` converts the rotation part of a frame to and from quaternions, roll-pitch-yaw and arbitrary Euler sequences:

```python
from ikpy.utils import geometry

frame = chain.forward_kinematics(joints)
quaternion = geometry.rotation_matrix_to_quaternion(frame)            # (x, y, z, w), as in ROS and Unity
quaternion = geometry.rotation_matrix_to_quaternion(frame, scalar_first=True)  # (w, x, y, z), as in Blender
roll, pitch, yaw = geometry.rotation_matrix_to_rpy(frame)             # URDF convention

# And back, as an orientation target for the IK
target_orientation = geometry.quaternion_to_rotation_matrix(quaternion)
joints = chain.inverse_kinematics(target_position, target_orientation, orientation_mode="all")
```

## Guides and Tutorials

The user guide is in the [`doc/user_guide/`](./doc/user_guide/) directory of the repository. It introduces the basic concepts of IKPy, starting with [Getting started](./doc/user_guide/getting_started.rst). The notebooks of the [`tutorials/`](./tutorials.md) directory show IKPy at work on several robots.

The API is documented in the docstrings of the code; the documentation, user guide included, can be built with Sphinx from the `doc/` directory.

## Dependencies and compatibility

Starting with IKPy v4, Python 3.10 or above is required.
Starting with IKPy v3.1, only Python 3 is supported. 
For versions before v3.1, the library can work with both versions of Python \(2.7 and 3.x\).

In terms of dependencies, it requires `numpy` and `scipy`. Since IKPy 5.0, it no longer needs `sympy`: the
kinematics of the joints are precomputed with numpy.

`matplotlib` is optional: it is used to plot your models \(in 3D\).

## Contributing

IKPy is designed to be easily customisable: you can describe your robot with your own joint representations \(such as DH-Parameters\), see [Chains and joints](./doc/user_guide/chain.rst), and tune the optimizer, see [Inverse kinematics](./doc/user_guide/inverse_kinematics.rst).

Contributions are welcome: if you have an awesome patented \(but also open-source!\) IK method, don't hesitate to propose adding it to the library!

## Links

* If performance is your main concern, `aversive++` has an inverse kinematics [module](https://github.com/AversivePlusPlus/ik) written in C++, which works the same way IKPy does.

## Citation

If you use IKPy as part of a publication, please use the Bibtex below as a citation:

```bibtex
@software{Manceron_IKPy,
author = {Manceron, Pierre},
doi = {10.5281/zenodo.6551105},
license = {Apache-2.0},
title = {{IKPy}},
url = {https://github.com/Phylliade/ikpy}
}
```
