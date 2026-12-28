"""The general link model: a Joint is an origin, the motion of the joint, then an optional post transform,
precomputed as M(q) = W[0] + q W[1] + sin(q) W[2] + cos(q) W[3]"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ikpy.chain import Chain
from ikpy.joint import BaseJoint, Joint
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
    np.testing.assert_allclose(joint.get_frame_matrix(q), expected, atol=1e-14)


@pytest.mark.parametrize("q", [-0.3, 0.0, 1.7])
@pytest.mark.parametrize("post", [None, POST])
def test_prismatic_frame(q, post):
    joint = Joint("j", ORIGIN_T, origin_rotation=ORIGIN_R, translation=[0, 0.6, 0.8], joint_type="prismatic", post_transform=post)
    expected = _homogeneous(ORIGIN_T, ORIGIN_R) @ _homogeneous([0, 0.6 * q, 0.8 * q]) @ (np.eye(4) if post is None else post)
    np.testing.assert_allclose(joint.get_frame_matrix(q), expected, atol=1e-14)


def test_fixed_frame_ignores_the_value():
    joint = Joint("j", ORIGIN_T, origin_rotation=ORIGIN_R, joint_type="fixed", post_transform=POST)
    expected = _homogeneous(ORIGIN_T, ORIGIN_R) @ POST
    for q in (None, 0, 3.0):
        np.testing.assert_allclose(joint.get_frame_matrix(q), expected, atol=1e-14)


def test_coefficients_shape_and_terms():
    revolute = Joint("r", ORIGIN_T, rotation=[0, 0, 1])
    prismatic = Joint("p", ORIGIN_T, translation=[0, 0, 1], joint_type="prismatic")
    fixed = Joint("f", ORIGIN_T, joint_type="fixed")
    assert revolute.coefficients.shape == (4, 4, 4)
    assert not revolute.coefficients[1].any()
    assert not prismatic.coefficients[2].any() and not prismatic.coefficients[3].any()
    assert not fixed.coefficients[1:].any()


def test_subclasses_are_joints():
    for link in (Joint("u", [0, 0, 1], rotation=[0, 0, 1]), Joint.from_dh("d", a=0.3), Joint.origin()):
        assert isinstance(link, Joint)
    np.testing.assert_allclose(Joint.origin().get_frame_matrix(1.2), np.eye(4))


@pytest.mark.parametrize("convention", ["classic", "modified"])
def test_dh_chain_matches_explicit_products(convention):
    """Every frame of a DH chain, not only the end effector, is the one of the DH convention"""
    rng = np.random.default_rng(0)
    params = rng.normal(size=(4, 4))
    links = [Joint.origin()] + [Joint.from_dh(f"j{i}", d=d, a=a, alpha=alpha, theta=theta, convention=convention) for i, (d, a, alpha, theta) in enumerate(params)]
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
    joint = Joint("j", [0, 0, 1], rotation=[0, 0, 1])
    chain = Chain([Joint.origin(), joint, Joint("tip", [1, 0, 0], joint_type="fixed")])
    before = chain.forward_kinematics([0, 0.5, 0])
    joint.origin_translation = [0, 0, 2]
    after = chain.forward_kinematics([0, 0.5, 0])
    np.testing.assert_allclose(after[:3, 3] - before[:3, 3], [0, 0, 1], atol=1e-14)
    joint.origin_orientation = [0, 0, np.pi / 2]
    np.testing.assert_allclose(chain.forward_kinematics([0, 0, 0])[:3, 3], [0, 1, 2], atol=1e-14)


def test_geometry_is_not_changed_in_place():
    """The arrays of a joint are read-only: changing them in place would not update the precomputed transformation"""
    joint = Joint("j", [0, 0, 1], rotation=[0, 0, 1])
    with pytest.raises(ValueError):
        joint.origin_translation[0] = 3
    with pytest.raises(ValueError):
        joint.rotation[2] = -1


def test_none_joint_values_count_as_zero():
    chain = Chain([Joint.origin(), Joint("j", [0, 0, 1], rotation=[0, 0, 1]), Joint("tip", [1, 0, 0], joint_type="fixed")])
    np.testing.assert_allclose(chain.forward_kinematics([None, 0, None]), chain.forward_kinematics([0, 0, 0]))


def test_post_transform_must_be_4x4():
    with pytest.raises(ValueError):
        Joint("j", [0, 0, 0], rotation=[0, 0, 1], post_transform=np.eye(3))


def _mixed_chain():
    """Revolute, prismatic, classic DH, a post transform and a mimic joint"""
    return Chain([
        Joint.origin(),
        Joint("r1", [0, 0, 0.3], [0.2, -0.4, 0.1], rotation=[0, 1, 1], bounds=(-3, 3)),
        Joint("p", [0.1, 0, 0.2], [0, 0.3, 0], translation=[1, 0, 0], joint_type="prismatic", bounds=(-1, 1)),
        Joint.from_dh("dh", d=0.1, a=0.25, alpha=0.7, theta=0.2, bounds=(-3, 3)),
        Joint("post", [0, 0.1, 0.1], rotation=[1, 0, 0], post_transform=POST, bounds=(-3, 3)),
        Joint("mimic", [0.05, 0, 0.1], rotation=[0, 0, 1], mimic_joint="r1", mimic_multiplier=-0.5, mimic_offset=0.2),
        Joint("tip", [0.1, 0, 0], joint_type="fixed"),
    ])


def test_jacobian_matches_finite_differences():
    chain = _mixed_chain()
    rng = np.random.default_rng(3)
    active = np.flatnonzero(chain.active_joints_mask)
    for _ in range(5):
        q = rng.uniform(-1, 1, size=len(chain.joints))
        frame, derivatives = chain._forward_kinematics_and_jacobian(q)
        np.testing.assert_allclose(frame, chain.forward_kinematics(q), atol=1e-14)
        assert derivatives.shape == (len(active), 4, 4)
        for k, i in enumerate(active):
            dq = np.zeros_like(q)
            dq[i] = 1e-6
            numerical = (chain.forward_kinematics(q + dq) - chain.forward_kinematics(q - dq)) / 2e-6
            np.testing.assert_allclose(derivatives[k], numerical, atol=1e-8)


@pytest.mark.parametrize("orientation_mode", [None, "X", "all"])
def test_ik_with_exact_jacobian_reaches_the_target(orientation_mode):
    chain = _mixed_chain()
    goal = chain.forward_kinematics([0, 0.7, 0.3, -0.4, 0.9, 0, 0])
    solution = chain.inverse_kinematics_frame(goal, initial_position=[0, 0.5, 0.1, -0.2, 0.6, 0, 0], orientation_mode=orientation_mode)
    reached = chain.forward_kinematics(solution)
    np.testing.assert_allclose(reached[:3, 3], goal[:3, 3], atol=1e-8)
    if orientation_mode == "all":
        np.testing.assert_allclose(reached[:3, :3], goal[:3, :3], atol=1e-8)


class _CustomJoint(BaseJoint):
    """A link of its own representation: a rotation about z then a translation along x"""

    def __init__(self, name, length):
        BaseJoint.__init__(self, name=name, length=length, bounds=(-3, 3))
        self.joint_type = "revolute"

    def get_frame_matrix(self, theta):
        frame = _homogeneous(rotation=geometry.rz_matrix(theta))
        return frame @ _homogeneous([self.length, 0, 0])


def test_custom_links_still_work_with_numpy():
    chain = Chain([Joint.origin(), _CustomJoint("a", 1.0), _CustomJoint("b", 0.8), Joint("tip", [0, 0, 0], joint_type="fixed")],
                  joints_mask=[0, True, True, 0])
    q = [0, 0.4, -0.7, 0]
    expected = _homogeneous(rotation=geometry.rz_matrix(0.4)) @ _homogeneous([1, 0, 0]) @ _homogeneous(rotation=geometry.rz_matrix(-0.7)) @ _homogeneous([0.8, 0, 0])
    np.testing.assert_allclose(chain.forward_kinematics(q), expected, atol=1e-14)
    solution = chain.inverse_kinematics([1.2, 0.6, 0], initial_position=[0, 0.3, 0.5, 0])
    np.testing.assert_allclose(chain.forward_kinematics(solution)[:3, 3], [1.2, 0.6, 0], atol=1e-6)


def test_bounds_setter_normalizes_and_bumps_joint_generation():
    from ikpy import joint as joint_lib

    j = Joint("j", [0, 0, 0.1], rotation=[0, 0, 1], bounds=[-1, 2])
    assert j.bounds == (-1, 2) and isinstance(j.bounds, tuple)
    geom_before, joint_before = joint_lib.geometry_generation, joint_lib.joint_generation
    j.bounds = np.array([-0.5, 0.5])
    assert j.bounds == (-0.5, 0.5) and isinstance(j.bounds, tuple)
    assert joint_lib.geometry_generation == geom_before
    assert joint_lib.joint_generation > joint_before
    j.bounds = None
    assert j.bounds == (-np.inf, np.inf)


def test_jax_cache_fast_path_and_invalidation(monkeypatch):
    """Exercise Chain.jax_cache invalidation without requiring JAX to be installed"""
    from ikpy import chain as chain_mod

    builds = []

    class _FakeCache:
        def __init__(self, ch, precompile=True):
            builds.append(ch)

    monkeypatch.setattr(chain_mod, "JAX_AVAILABLE", True)
    monkeypatch.setattr(chain_mod, "jax_backend", type("_FakeBackend", (), {"JaxKinematicsCache": _FakeCache}), raising=False)

    ch = Chain([Joint.origin(), Joint("j1", [0, 0, 0.2], rotation=[0, 0, 1], bounds=(-1, 1)),
                Joint("tip", [0.2, 0, 0], joint_type="fixed")])
    c1 = ch.jax_cache
    assert ch.jax_cache is c1 and len(builds) == 1

    # Editing another chain bumps joint_generation but must not rebuild ch's cache
    other = Chain([Joint.origin(), Joint("j1", [0, 0, 0.2], rotation=[0, 0, 1], bounds=(-1, 1))])
    other.joints[1].bounds = (-0.5, 0.5)
    assert ch.jax_cache is c1 and len(builds) == 1

    # Editing bounds, geometry, or active_joints_mask (even in place) rebuilds the cache
    ch.joints[1].bounds = (-0.2, 0.2)
    c2 = ch.jax_cache
    assert c2 is not c1 and len(builds) == 2

    ch.joints[1].origin_translation = [0.1, 0, 0.2]
    c3 = ch.jax_cache
    assert c3 is not c2 and len(builds) == 3

    ch.active_joints_mask[1] = False
    c4 = ch.jax_cache
    assert c4 is not c3 and len(builds) == 4

    # NaN bounds keep the cache
    ch.joints[1].bounds = np.array([np.nan, np.nan])
    c5 = ch.jax_cache
    assert ch.jax_cache is c5 and len(builds) == 5
