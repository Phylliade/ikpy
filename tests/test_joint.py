"""The general link model: a Joint is an origin, the motion of the joint, then an optional post transform,
precomputed as M(q) = W[0] + q W[1] + sin(q) W[2] + cos(q) W[3]"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ikpy.chain import Chain
from ikpy.link import DHLink, Joint, OriginLink, URDFLink
from ikpy.utils import geometry


def _homogeneous(translation=(0, 0, 0), rotation=None):
    return geometry.to_transformation_matrix(np.array(translation, dtype=float), np.eye(3) if rotation is None else rotation)


def _axis_rotation(axis, q):
    return _homogeneous(rotation=Rotation.from_rotvec(np.array(axis) / np.linalg.norm(axis) * q).as_matrix())


ORIGIN_T = [0.1, -0.2, 0.3]
ORIGIN_R = Rotation.from_euler("xyz", [0.3, -1.1, 0.7]).as_matrix()
POST = _homogeneous([0.05, 0.4, -0.1], Rotation.from_euler("xyz", [-0.4, 0.2, 1.3]).as_matrix())


@pytest.mark.parametrize("q", [-2.5, 0.0, 0.4, np.pi])
@pytest.mark.parametrize("post", [None, POST])
def test_revolute_frame(q, post):
    joint = Joint("j", ORIGIN_T, origin_rotation=ORIGIN_R, rotation=[1, 2, -0.5], post_transform=post)
    expected = _homogeneous(ORIGIN_T, ORIGIN_R) @ _axis_rotation([1, 2, -0.5], q) @ (np.eye(4) if post is None else post)
    np.testing.assert_allclose(joint.get_link_frame_matrix(q), expected, atol=1e-14)


@pytest.mark.parametrize("q", [-0.3, 0.0, 1.7])
@pytest.mark.parametrize("post", [None, POST])
def test_prismatic_frame(q, post):
    joint = Joint("j", ORIGIN_T, origin_rotation=ORIGIN_R, translation=[0, 0.6, 0.8], joint_type="prismatic", post_transform=post)
    expected = _homogeneous(ORIGIN_T, ORIGIN_R) @ _homogeneous([0, 0.6 * q, 0.8 * q]) @ (np.eye(4) if post is None else post)
    np.testing.assert_allclose(joint.get_link_frame_matrix(q), expected, atol=1e-14)


def test_fixed_frame_ignores_the_value():
    joint = Joint("j", ORIGIN_T, origin_rotation=ORIGIN_R, joint_type="fixed", post_transform=POST)
    expected = _homogeneous(ORIGIN_T, ORIGIN_R) @ POST
    for q in (None, 0, 3.0):
        np.testing.assert_allclose(joint.get_link_frame_matrix(q), expected, atol=1e-14)


def test_coefficients_shape_and_terms():
    revolute = Joint("r", ORIGIN_T, rotation=[0, 0, 1])
    prismatic = Joint("p", ORIGIN_T, translation=[0, 0, 1], joint_type="prismatic")
    fixed = Joint("f", ORIGIN_T, joint_type="fixed")
    assert revolute.coefficients.shape == (4, 4, 4)
    assert not revolute.coefficients[1].any()
    assert not prismatic.coefficients[2].any() and not prismatic.coefficients[3].any()
    assert not fixed.coefficients[1:].any()


def test_subclasses_are_joints():
    for link in (URDFLink("u", [0, 0, 1], rotation=[0, 0, 1]), DHLink("d", a=0.3), OriginLink()):
        assert isinstance(link, Joint)
    np.testing.assert_allclose(OriginLink().get_link_frame_matrix(1.2), np.eye(4))


@pytest.mark.parametrize("convention", ["classic", "modified"])
def test_dh_chain_matches_explicit_products(convention):
    """Every frame of a DH chain, not only the end effector, is the one of the DH convention"""
    rng = np.random.default_rng(0)
    params = rng.normal(size=(4, 4))
    links = [OriginLink()] + [DHLink(f"j{i}", d=d, a=a, alpha=alpha, theta=theta, convention=convention) for i, (d, a, alpha, theta) in enumerate(params)]
    chain = Chain(links)
    q = rng.normal(size=len(links))
    frames = chain.forward_kinematics(q, full_kinematics=True)
    expected = np.eye(4)
    for i, (d, a, alpha, theta) in enumerate(params):
        Rz = _homogeneous(rotation=geometry.rz_matrix(q[i + 1] + theta))
        Rx = _homogeneous(rotation=geometry.rx_matrix(alpha))
        if convention == "classic":
            expected = expected @ Rz @ _homogeneous([0, 0, d]) @ _homogeneous([a, 0, 0]) @ Rx
        else:
            expected = expected @ Rx @ _homogeneous([a, 0, 0]) @ Rz @ _homogeneous([0, 0, d])
        np.testing.assert_allclose(frames[i + 1], expected, atol=1e-12)


def test_chain_follows_changes_of_a_joint():
    joint = URDFLink("j", [0, 0, 1], rotation=[0, 0, 1])
    chain = Chain([OriginLink(), joint, URDFLink("tip", [1, 0, 0], joint_type="fixed")])
    before = chain.forward_kinematics([0, 0.5, 0])
    joint.origin_translation = [0, 0, 2]
    after = chain.forward_kinematics([0, 0.5, 0])
    np.testing.assert_allclose(after[:3, 3] - before[:3, 3], [0, 0, 1], atol=1e-14)
    joint.origin_orientation = [0, 0, np.pi / 2]
    np.testing.assert_allclose(chain.forward_kinematics([0, 0, 0])[:3, 3], [0, 1, 2], atol=1e-14)


def test_geometry_is_not_changed_in_place():
    """The arrays of a joint are read-only: changing them in place would not update the precomputed transformation"""
    joint = URDFLink("j", [0, 0, 1], rotation=[0, 0, 1])
    with pytest.raises(ValueError):
        joint.origin_translation[0] = 3
    with pytest.raises(ValueError):
        joint.rotation[2] = -1


def test_none_joint_values_count_as_zero():
    chain = Chain([OriginLink(), URDFLink("j", [0, 0, 1], rotation=[0, 0, 1]), URDFLink("tip", [1, 0, 0], joint_type="fixed")])
    np.testing.assert_allclose(chain.forward_kinematics([None, 0, None]), chain.forward_kinematics([0, 0, 0]))


def test_post_transform_must_be_4x4():
    with pytest.raises(ValueError):
        Joint("j", [0, 0, 0], rotation=[0, 0, 1], post_transform=np.eye(3))
