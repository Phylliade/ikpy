import matplotlib.pyplot as plt
import numpy as np
import pytest

from ikpy.chain import Chain
from ikpy.link import OriginLink, URDFLink
from ikpy.utils import geometry, plot


def _arm(scale):
    """A planar 2R arm of reach 2 * scale, ending on a fixed tip"""
    return Chain([
        OriginLink(),
        URDFLink(name="shoulder", origin_translation=[0, 0, 0], origin_orientation=[0, 0, 0], rotation=[0, 0, 1]),
        URDFLink(name="elbow", origin_translation=[scale, 0, 0], origin_orientation=[0, 0, 0], rotation=[0, 0, 1]),
        URDFLink(name="tip", origin_translation=[scale, 0, 0], origin_orientation=[0, 0, 0], joint_type="fixed"),
    ], active_links_mask=[0, True, True, 0])


@pytest.mark.parametrize("scale", [0.01, 1, 50])
def test_axes_fit_the_chain(scale):
    # The axes used to be fixed to [-1, 1], whatever the size of the robot
    chain = _arm(scale)
    fig, ax = plot.init_3d_figure()
    chain.plot([0, 0, 0, 0], ax)

    x_low, x_high = ax.get_xlim3d()
    assert x_low <= 0 and x_high >= 2 * scale
    # The same scale on the three axes, so that the robot is not distorted
    sizes = [np.ptp(limits) for limits in (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())]
    np.testing.assert_allclose(sizes, sizes[0])
    assert sizes[0] < 4 * scale

    # The world basis is resized with the chain
    basis = [line for line in ax.lines if line.get_gid() == "ikpy_basis"]
    assert len(basis) == 3
    x, _, _ = basis[0].get_data_3d()
    assert 0 < x[1] <= sizes[0]
    plt.close(fig)


def test_animate_trajectory(tmp_path):
    chain = _arm(1)
    targets = geometry.interpolate_frames(
        geometry.to_transformation_matrix([1.5, 0.5, 0]),
        geometry.to_transformation_matrix([0.5, 1.5, 0]),
        5,
    )
    trajectory = chain.inverse_kinematics_trajectory_frame(targets)
    positions = [frame[:3, 3] for frame in targets]

    animation = plot.animate_trajectory(chain, trajectory, targets=positions, interval=10)
    ax = animation._fig.axes[0]
    limits = ax.get_xlim3d()

    path = tmp_path / "arm.gif"
    animation.save(path, writer="pillow")
    assert path.stat().st_size > 0
    # The limits do not move during the animation
    assert ax.get_xlim3d() == limits
    plt.close(animation._fig)


def test_animate_trajectory_rejects_a_single_configuration():
    with pytest.raises(ValueError, match="n_steps, n_links"):
        plot.animate_trajectory(_arm(1), [0, 0, 0, 0])
