# Tutorials

To learn IKPy, start with the user guide, in the [`doc/user_guide/`](./doc/user_guide/) directory of the repository: it introduces the concepts of IKPy, starting with [Getting started](./doc/user_guide/getting_started.rst), and follows the current API. (The GitHub wiki of the project teaches the API of former versions.)

## Notebooks

The notebooks of the [`tutorials/`](./tutorials/) directory show IKPy at work:

* [Quickstart](./tutorials/Quickstart.ipynb) : Load a robot, compute its forward and inverse kinematics, and plot it
* [Create a chain from scratch](./tutorials/Create%20a%20chain%20from%20scratch.ipynb) : Build a chain by hand with `ikpy.joint`, choose its active joints, and run the forward and inverse kinematics
* [Orientation](./tutorials/Orientation.ipynb) : Target an orientation, one axis or the whole frame, in addition to a position
* [Precreated chain - Baxter](./tutorials/Precreated%20chain%20-%20Baxter.ipynb) : The arms and the head of the Baxter robot, from its pre-created chains
* [Precreated chain - Pepper](./tutorials/Precreated%20chain%20-%20Pepper.ipynb) : The arms of the Pepper robot
* [Precreated chain - Robotis OP3](./tutorials/Precreated%20chain%20-%20Robotis%20OP3.ipynb) : The arms and legs of the Robotis OP3 humanoid
* [Hand follow](./tutorials/Hand%20follow.ipynb) : One arm of Baxter following the other one
* [Inverse Kinematics with the Ergo Jr](./tutorials/Inverse%20Kinematics%20with%20ErgoJr.ipynb) : A demo of IKPy using the ErgoJr
* [Moving the Poppy Torso using Inverse Kinematics](./tutorials/Moving%20the%20Poppy%20Torso%20using%20Inverse%20Kinematics.ipynb)

The two Poppy notebooks (Ergo Jr and Torso) drive a simulated robot through [pypot](https://github.com/poppy-project/pypot) and its `poppy.creatures` packages, which wrap IKPy chains and talk to the V-REP/CoppeliaSim simulator. They need those packages and a running simulator; IKPy itself only provides the kinematics (the Poppy URDF files live in `resources/` and are exercised by `tests/test_poppy_robots.py`).
