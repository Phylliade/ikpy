import numpy as np
import pytest

from ikpy.chain import Chain
from ikpy.link import OriginLink, URDFLink


@pytest.fixture
def arm():
    """One revolute joint around z, with a 1 m link: the tip reaches the unit circle"""
    links = [
        OriginLink(),
        URDFLink("joint", [0, 0, 0], [0, 0, 0], rotation=[0, 0, 1]),
        URDFLink("tip", [1, 0, 0], [0, 0, 0], joint_type="fixed"),
    ]
    return Chain(links, active_links_mask=[0, True, 0])


@pytest.mark.parametrize("optimizer", ["least_squares", "scalar"])
@pytest.mark.parametrize("angle", [1.0, 2.0, -1.0])
def test_regularization_pulls_towards_the_initial_position(arm, optimizer, angle):
    """The regularization trades accuracy for staying close to the initial position: the solution lies between
    the initial position and the exact one, and gets closer to the initial position as the coefficient grows"""
    target = [np.cos(angle), np.sin(angle), 0]
    solutions = [arm.inverse_kinematics(target, initial_position=[False, 0, False], optimizer=optimizer, regularization_parameter=coefficient)[1]
                 for coefficient in [None, 0.1, 0.3, 1.0]]
    np.testing.assert_allclose(solutions[0], angle, atol=1e-4)
    # Distance from the initial position along the direction of the exact solution
    progress = np.sign(angle) * np.array(solutions)
    assert np.all(progress >= -1e-6)
    assert np.all(np.diff(progress) < 0)
