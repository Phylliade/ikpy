"""Matplotlib helpers to plot and animate chains"""
import matplotlib.animation
import matplotlib.pyplot as plt
import numpy as np

from ikpy.utils import geometry

# Colors of the X, Y and Z axes
directions_colors = ["green", "cyan", "orange"]

# Group id of the lines of the world basis drawn by `plot_basis`, so that `fit_axes` can resize them
_BASIS_GID = "ikpy_basis"


def plot_basis(ax, arm_length=1):
    """Plot the world frame, with axes of length `1.5 * arm_length`

    The axes are resized to the plotted chains by `fit_axes`, which `plot_chain` calls.
    """
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    length = arm_length * 1.5
    for index, label in enumerate(["X", "Y", "Z"]):
        end = np.zeros(3)
        end[index] = length
        ax.plot([0, end[0]], [0, end[1]], [0, end[2]], c=directions_colors[index], label=label, gid=_BASIS_GID)


def _plotted_points(ax):
    """The points of everything plotted on `ax`, except the world basis"""
    points = []
    for line in ax.lines:
        if line.get_gid() == _BASIS_GID:
            continue
        x, y, z = line.get_data_3d()
        points.append(np.column_stack([x, y, z]))
    for collection in ax.collections:
        offsets = getattr(collection, "_offsets3d", None)
        if offsets is not None:
            points.append(np.column_stack([np.ravel(coordinate) for coordinate in offsets]))
    points = [p.astype(float) for p in points if len(p)]
    if not points:
        return np.zeros((0, 3))
    return np.concatenate(points)


def fit_axes(ax, margin=0.1):
    """Fit the limits of `ax` to what is plotted, with the same scale on the three axes

    The world basis drawn by `plot_basis` is resized to a quarter of the size of the plot, so that it
    stays readable whatever the size of the robot.
    """
    _fit_to_points(ax, _plotted_points(ax), margin=margin)


def _fit_to_points(ax, points, margin=0.1):
    """Set cubic limits around `points` and the origin, and resize the world basis to them"""
    points = np.vstack([np.reshape(points, (-1, 3)), np.zeros(3)])
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    half_size = max((high - low).max() / 2, 1e-3) * (1 + margin)

    for index, line in enumerate(line for line in ax.lines if line.get_gid() == _BASIS_GID):
        end = np.zeros(3)
        end[index % 3] = half_size / 2
        line.set_data_3d([0, end[0]], [0, end[1]], [0, end[2]])

    ax.set_xlim3d(center[0] - half_size, center[0] + half_size)
    ax.set_ylim3d(center[1] - half_size, center[1] + half_size)
    ax.set_zlim3d(center[2] - half_size, center[2] + half_size)
    ax.set_box_aspect((1, 1, 1))


def plot_chain(chain, joints, ax, name="chain", fit=True):
    """Plot the chain in the configuration `joints`

    Parameters
    ----------
    chain: ikpy.chain.Chain
    joints: list
        One value per joint, as returned by the inverse kinematics
    ax: matplotlib 3D axes
    name: str
        Label of the chain in the legend
    fit: bool
        Fit the limits of the axes to the plot (see `fit_axes`)

    Returns
    -------
    list
        The matplotlib artists drawn
    """
    artists = []
    transformation_matrixes = chain.forward_kinematics(joints, full_kinematics=True)
    nodes = np.array([geometry.from_transformation_matrix(frame)[0] for frame in transformation_matrixes])

    # The axes of the joints are drawn from their node, with a length relative to the size of the chain
    chain_length = np.linalg.norm(np.diff(nodes, axis=0), axis=1).sum()
    axis_length = 0.15 * chain_length if chain_length > 0 else 0.1
    rotation_axes = []
    translation_axes = []
    for index, joint in enumerate(chain.joints):
        # The axis of a joint is fixed in the frame before its motion, which the motion of the joint leaves unchanged
        rotation = transformation_matrixes[index][:3, :3]
        if joint.has_rotation:
            rotation_axes.append((nodes[index], nodes[index] + axis_length * _unit(rotation @ joint.rotation)))
        if joint.has_translation:
            translation_axes.append((nodes[index], nodes[index] + axis_length * _unit(rotation @ joint.translation)))

    nodes = np.array(nodes)
    lines = ax.plot(nodes[:, 0], nodes[:, 1], nodes[:, 2], linewidth=5, label=name)
    artists += lines
    # The nodes, the rotation and translation axes have the color of the chain
    color = lines[0].get_color()
    artists.append(ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], s=55, color=color))

    for node, axis in rotation_axes:
        artists += ax.plot([node[0], axis[0]], [node[1], axis[1]], [node[2], axis[2]], color=color)

    for node, axis in translation_axes:
        artists += ax.plot([node[0], axis[0]], [node[1], axis[1]], [node[2], axis[2]], color=color, linestyle='dotted', linewidth=2.5)

    # The frame of the end of the chain
    artists += plot_frame(transformation_matrixes[-1], ax, length=axis_length)

    if fit:
        fit_axes(ax)
    return artists


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def plot_frame(frame_matrix, ax, length=1):
    """Plot the axes of a frame, as dashed lines of length `length`"""
    node, _ = geometry.from_transformation_matrix(frame_matrix)
    artists = []
    for index in range(3):
        end = np.zeros(4)
        end[index] = length
        end[3] = 1
        axis = geometry.homogeneous_to_cartesian_vectors(np.dot(frame_matrix, end))
        artists += ax.plot([node[0], axis[0]], [node[1], axis[1]], [node[2], axis[2]], linestyle='dashed', color=directions_colors[index])
    return artists


def plot_target(target, ax):
    """Add the target to the plot"""
    return ax.scatter(target[0], target[1], target[2], color="red", s=80)


def plot_target_trajectory(targets_x, targets_y, targets_z, ax):
    """Add the trajectory (list of targets) to the plot"""
    return ax.scatter(targets_x, targets_y, targets_z)


def animate_trajectory(chain, trajectory, ax=None, targets=None, interval=50, repeat=True, name=None):
    """Animate the chain along a trajectory

    Parameters
    ----------
    chain: ikpy.chain.Chain
    trajectory: array_like
        The configurations, of shape (n_steps, n_joints), such as the output of
        `chain.inverse_kinematics_trajectory_frame`
    ax: matplotlib 3D axes
        Created if not given
    targets: array_like
        Optional target positions, of shape (n_steps, 3), shown as a path with the current target in red
    interval: int
        Delay between two frames, in milliseconds
    repeat: bool
        Loop the animation
    name: str
        Label of the chain in the legend. Defaults to the name of the chain

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Keep a reference to it while it is displayed. Save it with `animation.save("arm.gif")`,
        or display it in a notebook with `IPython.display.HTML(animation.to_jshtml())`.
    """
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2:
        raise ValueError(f"trajectory must have the shape (n_steps, n_joints), got {trajectory.shape}")
    if ax is None:
        fig, ax = init_3d_figure()
    else:
        fig = ax.figure
    name = chain.name if name is None else name

    if targets is not None:
        targets = np.asarray(targets, dtype=float)
        plot_target_trajectory(targets[:, 0], targets[:, 1], targets[:, 2], ax)

    # Fit the axes to the whole motion once, so that they do not move during the animation
    points = [geometry.from_transformation_matrix(frame)[0]
              for configuration in trajectory
              for frame in chain.forward_kinematics(configuration, full_kinematics=True)]
    if targets is not None:
        points += list(targets)
    _fit_to_points(ax, np.array(points))
    limits = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()

    drawn = []

    def update(step):
        while drawn:
            drawn.pop().remove()
        drawn.extend(plot_chain(chain, trajectory[step], ax, name=name, fit=False))
        if targets is not None:
            drawn.append(plot_target(targets[step], ax))
        ax.set_xlim3d(*limits[0])
        ax.set_ylim3d(*limits[1])
        ax.set_zlim3d(*limits[2])
        return drawn

    return matplotlib.animation.FuncAnimation(fig, update, frames=len(trajectory), interval=interval, repeat=repeat)


def init_3d_figure():
    """Create a figure with 3D axes and the world frame"""
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    plot_basis(ax)
    return fig, ax


def show_figure():
    plt.show()
