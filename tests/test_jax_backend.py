"""Tests for the JAX backend"""

import os

import numpy as np
import pytest

# Enable JAX float64 mode for better precision
os.environ['JAX_ENABLE_X64'] = 'True'

from ikpy import JAX_AVAILABLE, chain

# Skip all tests in this module if JAX is not available
pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is not installed")


@pytest.fixture
def simple_chain():
    """Create a simple chain for testing"""
    return chain.Chain.from_urdf_file(
        "../resources/poppy_torso/poppy_torso.URDF",
        base="base",
        tip="r_elbow_y",
        tip_offset=[0, 0.18, 0],
        active_joints_mask=[
            False, False, False, False, True, True, True, True, False
        ]
    )


class TestForwardKinematics:
    """Tests for forward kinematics with JAX backend"""

    def test_fk_matches_numpy(self, simple_chain):
        """Test that JAX FK results match NumPy results"""
        joints = [0.0] * len(simple_chain.joints)

        fk_numpy = simple_chain.forward_kinematics(joints, backend="numpy")
        fk_jax = simple_chain.forward_kinematics(joints, backend="jax")

        np.testing.assert_allclose(fk_numpy, fk_jax, rtol=1e-5, atol=1e-5)

    def test_fk_with_nonzero_joints(self, simple_chain):
        """Test FK with non-zero joint values"""
        joints = [0.0] * len(simple_chain.joints)
        joints[4] = 0.5
        joints[5] = -0.3
        joints[6] = 0.8

        fk_numpy = simple_chain.forward_kinematics(joints, backend="numpy")
        fk_jax = simple_chain.forward_kinematics(joints, backend="jax")

        np.testing.assert_allclose(fk_numpy, fk_jax, rtol=1e-5, atol=1e-5)

    def test_fk_full_kinematics(self, simple_chain):
        """Test full kinematics mode"""
        joints = [0.0] * len(simple_chain.joints)

        fk_full_numpy = simple_chain.forward_kinematics(joints, full_kinematics=True, backend="numpy")
        fk_full_jax = simple_chain.forward_kinematics(joints, full_kinematics=True, backend="jax")

        assert len(fk_full_numpy) == len(fk_full_jax)

        for i, (fn, fj) in enumerate(zip(fk_full_numpy, fk_full_jax)):
            np.testing.assert_allclose(fn, fj, rtol=1e-5, atol=1e-5,
                                      err_msg=f"Mismatch at link {i}")


class TestInverseKinematics:
    """Tests for inverse kinematics with JAX backend"""

    def test_ik_default(self, simple_chain):
        """Test IK with default settings (scipy + x_scale='jac')"""
        target = [-0.25, -0.05, 0.25]  # Target in workspace

        ik_result = simple_chain.inverse_kinematics(
            target_position=target,
            backend="jax"
        )

        # Verify the result reaches the target
        fk_result = simple_chain.forward_kinematics(ik_result, backend="jax")[:3, 3]
        error = np.linalg.norm(fk_result - target)

        assert error < 0.01, f"IK error too high: {error}"

    def test_ik_without_analytical_jacobian(self, simple_chain):
        """Test IK with finite differences jacobian"""
        target = [-0.25, -0.05, 0.25]

        ik_result = simple_chain.inverse_kinematics(
            target_position=target,
            backend="jax",
            use_analytical_jacobian=False
        )

        fk_result = simple_chain.forward_kinematics(ik_result, backend="jax")[:3, 3]
        error = np.linalg.norm(fk_result - target)

        assert error < 0.01, f"IK error too high: {error}"

    def test_ik_dogbox_method(self, simple_chain):
        """Test IK with dogbox method"""
        target = [-0.25, -0.05, 0.25]

        ik_result = simple_chain.inverse_kinematics(
            target_position=target,
            backend="jax",
            scipy_method="dogbox"
        )

        fk_result = simple_chain.forward_kinematics(ik_result, backend="jax")[:3, 3]
        error = np.linalg.norm(fk_result - target)

        assert error < 0.01, f"IK error too high: {error}"


class TestJaxCache:
    """Tests for the JAX kinematics cache"""

    def test_cache_creation(self, simple_chain):
        """Test that the cache is created correctly"""
        cache = simple_chain.jax_cache

        assert cache is not None
        assert cache.chain is simple_chain

    def test_cache_reuse(self, simple_chain):
        """Test that the cache is reused on subsequent calls"""
        cache1 = simple_chain.jax_cache
        cache2 = simple_chain.jax_cache

        assert cache1 is cache2


def _poppy_configuration():
    """A configuration of the poppy torso with its four active joints away from zero"""
    return np.array([0.0, 0.0, 0.0, 0.0, 0.3, -0.2, 0.5, 0.1, 0.0])


class TestJaxCacheFollowsEdits:
    """The JAX cache copies the geometry, the bounds and the active mask of a chain. After an edit made after its
    first use, it must be rebuilt, as the NumPy backend, which reads them on every call, already follows the edit"""

    def test_fk_follows_a_geometry_edit_after_first_use(self, simple_chain):
        q = _poppy_configuration()
        simple_chain.forward_kinematics(q, backend="jax")
        stale = simple_chain.jax_cache

        simple_chain.joints[5].origin_translation = [0.05, -0.02, 0.11]

        fk_numpy = simple_chain.forward_kinematics(q, backend="numpy")
        fk_jax = simple_chain.forward_kinematics(q, backend="jax")
        np.testing.assert_allclose(fk_numpy, fk_jax, rtol=1e-5, atol=1e-5)
        assert simple_chain.jax_cache is not stale

    def test_ik_respects_a_bounds_edit_after_first_use(self, simple_chain):
        """The target comes from a configuration outside the new bounds. A cache that kept the old bounds would return
        that configuration, while the NumPy inverse kinematics stays within the new ones"""
        q = _poppy_configuration()
        simple_chain.forward_kinematics(q, backend="jax")
        stale = simple_chain.jax_cache
        idx = 5
        simple_chain.joints[idx].bounds = (-0.1, 0.1)
        q_true = q.copy()
        q_true[idx] = 0.8  # outside the new bounds
        target = simple_chain.forward_kinematics(q_true)[:3, 3]

        joints_numpy = simple_chain.inverse_kinematics(target, initial_position=q)
        joints_jax = simple_chain.inverse_kinematics(target, initial_position=q, backend="jax")

        assert -0.1 - 1e-6 <= joints_numpy[idx] <= 0.1 + 1e-6
        assert -0.1 - 1e-6 <= joints_jax[idx] <= 0.1 + 1e-6
        np.testing.assert_allclose(joints_jax, joints_numpy, atol=1e-4)
        assert simple_chain.jax_cache is not stale

        # The JAX result is the one a fresh chain, given the same edit, gives
        fresh = _poppy_chain()
        fresh.joints[idx].bounds = (-0.1, 0.1)
        fresh_jax = fresh.inverse_kinematics(target, initial_position=q, backend="jax")
        np.testing.assert_allclose(fresh_jax, joints_jax, atol=1e-6)

    def test_cache_follows_an_active_mask_edit_after_first_use(self, simple_chain):
        simple_chain.forward_kinematics(_poppy_configuration(), backend="jax")
        stale = simple_chain.jax_cache

        mask = simple_chain.active_joints_mask.copy()
        mask[5] = False
        simple_chain.active_joints_mask = mask

        np.testing.assert_array_equal(np.asarray(simple_chain.jax_cache.active_indices), np.flatnonzero(mask))
        assert simple_chain.jax_cache is not stale

    def test_unchanged_chain_keeps_its_cache(self, simple_chain):
        q = _poppy_configuration()
        simple_chain.forward_kinematics(q, backend="jax")
        cache = simple_chain.jax_cache

        simple_chain.forward_kinematics(q, backend="jax")
        simple_chain.inverse_kinematics(simple_chain.forward_kinematics(q)[:3, 3], initial_position=q, backend="jax")

        assert simple_chain.jax_cache is cache

    def test_nan_bounds_keep_the_cache(self, simple_chain):
        """NaN differs from itself, which must not count as an edit"""
        simple_chain.joints[5].bounds = np.array([np.nan, np.nan])
        cache = simple_chain.jax_cache

        assert simple_chain.jax_cache is cache

    def test_edit_of_another_chain_keeps_the_cache(self, simple_chain):
        q = _poppy_configuration()
        simple_chain.forward_kinematics(q, backend="jax")
        cache = simple_chain.jax_cache

        other = _poppy_chain()
        other.joints[5].origin_translation = [0.05, -0.02, 0.11]

        assert simple_chain.jax_cache is cache


def _poppy_chain():
    return chain.Chain.from_urdf_file(
        "../resources/poppy_torso/poppy_torso.URDF",
        base="base",
        tip="r_elbow_y",
        tip_offset=[0, 0.18, 0],
        active_joints_mask=[0, 0, 0, 0, True, True, True, True, 0],
    )


class TestAOTCompilation:
    """Tests for AOT (Ahead-of-Time) compilation using lower/compile"""

    def test_fk_aot_compiled(self, simple_chain):
        """Test that FK functions are AOT compiled"""
        cache = simple_chain.jax_cache

        # Check that compiled functions exist (not None)
        assert cache._fk_compiled is not None
        assert cache._fk_full_compiled is not None

        # Check they are not JIT functions (they should be CompiledFunction)
        # CompiledFunction doesn't have the 'lower' method that jit functions have
        assert not hasattr(cache._fk_compiled, 'lower')
        assert not hasattr(cache._fk_full_compiled, 'lower')

    def test_ik_compiled_on_first_use_only(self, simple_chain):
        """The IK solver of a mode is compiled on its first use, only for that mode, then kept"""
        cache = simple_chain.jax_cache
        assert cache._lm_solvers == {}
        target = np.eye(4)
        target[:3, 3] = [-0.25, -0.05, 0.25]
        cache.inverse_kinematics(target)
        assert list(cache._lm_solvers) == [(None, False, False, False)]
        solver = cache._lm_solvers[(None, False, False, False)]
        for _ in range(5):
            cache.inverse_kinematics(target)
        assert cache._lm_solvers[(None, False, False, False)] is solver

    def test_lazy_compilation_fallback(self):
        """Test that lazy compilation works when precompile=False"""
        from ikpy import chain as chain_module

        # Create chain with precompile=False
        lazy_chain = chain_module.Chain.from_urdf_file(
            "../resources/poppy_torso/poppy_torso.URDF",
            base="base",
            tip="r_elbow_y",
            tip_offset=[0, 0.18, 0],
            active_joints_mask=[
                False, False, False, False, True, True, True, True, False
            ],
            jax_precompile=False
        )

        cache = lazy_chain.jax_cache

        # With lazy compilation, _fk_compiled should be None
        assert cache._fk_compiled is None
        assert cache._fk_full_compiled is None

        # But _fk_jit should exist for lazy compilation
        assert cache._fk_jit is not None
        assert cache._fk_full_jit is not None

        # FK should still work (using JIT fallback)
        joints = [0.0] * len(lazy_chain.joints)
        fk_result = lazy_chain.forward_kinematics(joints, backend="jax")
        assert fk_result.shape == (4, 4)

    def test_ik_orientation_modes_all_work(self, simple_chain):
        """Test that IK works for all pre-compiled orientation modes"""
        target = np.eye(4)
        target[:3, 3] = [-0.25, -0.05, 0.25]
        target[:3, 0] = [1, 0, 0]  # X axis
        target[:3, 1] = [0, 1, 0]  # Y axis
        target[:3, 2] = [0, 0, 1]  # Z axis

        # Test each orientation mode
        for orient_mode in [None, "X", "Y", "Z", "all"]:
            result = simple_chain.inverse_kinematics(
                target_position=[-0.25, -0.05, 0.25],
                target_orientation=target[:3, 0] if orient_mode == "X" else
                                   target[:3, 1] if orient_mode == "Y" else
                                   target[:3, 2] if orient_mode == "Z" else
                                   target[:3, :3] if orient_mode == "all" else None,
                orientation_mode=orient_mode,
                backend="jax"
            )
            assert result.shape == (len(simple_chain.joints),), f"Failed for orientation_mode={orient_mode}"


class TestPerformance:
    """Performance comparison tests between NumPy and JAX backends"""

    def test_forward_kinematics_speed(self, simple_chain):
        """Compare FK speed between NumPy and JAX"""
        import time

        joints = [0.0] * len(simple_chain.joints)
        joints[4] = 0.5
        joints[5] = -0.3

        n_iterations = 1000

        # Warm-up JAX (compilation)
        _ = simple_chain.forward_kinematics(joints, backend="jax")

        # Benchmark NumPy
        start = time.perf_counter()
        for _ in range(n_iterations):
            _ = simple_chain.forward_kinematics(joints, backend="numpy")
        numpy_time = time.perf_counter() - start

        # Benchmark JAX
        start = time.perf_counter()
        for _ in range(n_iterations):
            _ = simple_chain.forward_kinematics(joints, backend="jax")
        jax_time = time.perf_counter() - start

        print(f"\n{'='*60}")
        print(f"Forward Kinematics Benchmark ({n_iterations} iterations)")
        print(f"{'='*60}")
        print(f"NumPy: {numpy_time*1000:.2f} ms total, {numpy_time/n_iterations*1000:.4f} ms/call")
        print(f"JAX:   {jax_time*1000:.2f} ms total, {jax_time/n_iterations*1000:.4f} ms/call")
        print(f"Speedup: {numpy_time/jax_time:.2f}x")
        print(f"{'='*60}")

        # Verify both produce same results
        fk_numpy = simple_chain.forward_kinematics(joints, backend="numpy")
        fk_jax = simple_chain.forward_kinematics(joints, backend="jax")
        np.testing.assert_allclose(fk_numpy, fk_jax, rtol=1e-5, atol=1e-5)


class TestTrajectoryTracking:
    """Test trajectory tracking performance: NumPy+SciPy vs JAX+SciPy"""

    @pytest.fixture
    def baxter_chain(self):
        """Load Baxter left arm chain"""
        import json

        json_path = os.path.join(os.path.dirname(__file__), "../resources/baxter/baxter_left_arm.json")
        urdf_path = os.path.join(os.path.dirname(__file__), "../resources/baxter/baxter.urdf")

        with open(json_path) as f:
            config = json.load(f)

        return chain.Chain.from_urdf_file(
            urdf_path,
            base="base",
            tip="left_gripper",
            tip_offset=config["last_link_vector"],
            active_joints_mask=config["active_links_mask"],
            name=config["name"]
        )

    def generate_circular_trajectory(self, center, radius, n_points):
        """Generate a circular trajectory in 3D space"""
        trajectory = []
        for i in range(n_points):
            angle = 2 * np.pi * i / n_points
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            z = center[2]
            trajectory.append([x, y, z])
        return trajectory

    def generate_figure8_trajectory(self, center, radius, n_points):
        """Generate a figure-8 (lemniscate) trajectory"""
        trajectory = []
        for i in range(n_points):
            t = 2 * np.pi * i / n_points
            # Lemniscate of Bernoulli
            scale = 1 / (1 + np.sin(t)**2)
            x = center[0] + radius * np.cos(t) * scale
            y = center[1] + radius * np.sin(t) * np.cos(t) * scale
            z = center[2] + 0.05 * np.sin(2*t)  # Small Z variation
            trajectory.append([x, y, z])
        return trajectory

    def test_trajectory_numpy_vs_jax_scipy(self, baxter_chain):
        """
        Compare trajectory tracking performance between:
        - NumPy backend with SciPy least_squares (finite differences Jacobian)
        - JAX backend with SciPy least_squares (analytical Jacobian via JAX)
        """
        import time

        # Generate a challenging figure-8 trajectory
        # Baxter's workspace is roughly centered around x=0.5-0.8, y=0.2-0.5
        center = [0.6, 0.3, 0.2]
        radius = 0.15
        n_points = 50

        trajectory = self.generate_figure8_trajectory(center, radius, n_points)

        print(f"\n{'='*70}")
        print(f"Trajectory Tracking Benchmark: Baxter ({len(baxter_chain.joints)} links, 7 active joints)")
        print(f"Trajectory: Figure-8 with {n_points} waypoints")
        print(f"{'='*70}")

        # Warm-up JAX (ensure AOT compilation is done)
        baxter_chain.inverse_kinematics(
            target_position=trajectory[0],
            backend="jax"
        )

        # ========== NumPy + SciPy (finite differences) ==========
        numpy_results = []
        numpy_errors = []
        current_joints = None

        start = time.perf_counter()
        for target in trajectory:
            result = baxter_chain.inverse_kinematics(
                target_position=target,
                initial_position=current_joints,
                backend="numpy"  # Uses scipy least_squares with finite diff Jacobian
            )
            numpy_results.append(result)
            current_joints = result

            # Compute error
            fk = baxter_chain.forward_kinematics(result)
            error = np.linalg.norm(fk[:3, 3] - target)
            numpy_errors.append(error)
        numpy_time = time.perf_counter() - start

        # ========== JAX + SciPy (analytical Jacobian) ==========
        jax_results = []
        jax_errors = []
        current_joints = None

        start = time.perf_counter()
        for target in trajectory:
            result = baxter_chain.inverse_kinematics(
                target_position=target,
                initial_position=current_joints,
                backend="jax"  # Uses scipy least_squares with JAX Jacobian
            )
            jax_results.append(result)
            current_joints = result

            # Compute error
            fk = baxter_chain.forward_kinematics(result)
            error = np.linalg.norm(fk[:3, 3] - target)
            jax_errors.append(error)
        jax_time = time.perf_counter() - start

        # ========== Results ==========
        print("\n--- NumPy + SciPy (finite differences Jacobian) ---")
        print(f"Total time: {numpy_time*1000:.2f} ms")
        print(f"Time per waypoint: {numpy_time/n_points*1000:.2f} ms")
        print(f"Mean position error: {np.mean(numpy_errors)*1000:.4f} mm")
        print(f"Max position error: {np.max(numpy_errors)*1000:.4f} mm")

        print("\n--- JAX + SciPy (analytical Jacobian) ---")
        print(f"Total time: {jax_time*1000:.2f} ms")
        print(f"Time per waypoint: {jax_time/n_points*1000:.2f} ms")
        print(f"Mean position error: {np.mean(jax_errors)*1000:.4f} mm")
        print(f"Max position error: {np.max(jax_errors)*1000:.4f} mm")

        speedup = numpy_time / jax_time
        print(f"\n{'='*70}")
        print(f"SPEEDUP: JAX+SciPy is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} than NumPy+SciPy")
        print(f"{'='*70}")

        # Verify both methods achieve good precision
        assert np.mean(numpy_errors) < 0.01, f"NumPy mean error too high: {np.mean(numpy_errors)}"
        assert np.mean(jax_errors) < 0.01, f"JAX mean error too high: {np.mean(jax_errors)}"

    def test_trajectory_with_warm_start(self, baxter_chain):
        """
        Test trajectory tracking with warm start optimization.
        Shows the benefit of using previous solution as initial guess.
        """
        import time

        center = [0.6, 0.3, 0.2]
        radius = 0.1
        n_points = 30

        trajectory = self.generate_circular_trajectory(center, radius, n_points)

        print(f"\n{'='*70}")
        print(f"Warm Start Comparison on Baxter (circular trajectory, {n_points} points)")
        print(f"{'='*70}")

        # ========== Without warm start (JAX) ==========
        jax_cold_results = []
        start = time.perf_counter()
        for target in trajectory:
            result = baxter_chain.inverse_kinematics(
                target_position=target,
                initial_position=None,  # No warm start
                backend="jax"
            )
            jax_cold_results.append(result)
        cold_time = time.perf_counter() - start

        # ========== With warm start (JAX) ==========
        jax_warm_results = []
        current_joints = None
        start = time.perf_counter()
        for target in trajectory:
            result = baxter_chain.inverse_kinematics(
                target_position=target,
                initial_position=current_joints,  # Warm start
                backend="jax"
            )
            jax_warm_results.append(result)
            current_joints = result
        warm_time = time.perf_counter() - start

        print("\n--- JAX+SciPy without warm start ---")
        print(f"Total time: {cold_time*1000:.2f} ms ({cold_time/n_points*1000:.2f} ms/point)")

        print("\n--- JAX+SciPy with warm start ---")
        print(f"Total time: {warm_time*1000:.2f} ms ({warm_time/n_points*1000:.2f} ms/point)")

        print(f"\nWarm start speedup: {cold_time/warm_time:.2f}x")


def _jax_target_error(chain_, ik, target):
    """How far the pose reached by the IK ended up from the target"""
    return np.linalg.norm(chain_.forward_kinematics(ik)[:3, 3] - target)


class TestPortableOptimizerArguments:
    """optimizer_budget and tol have to mean the same thing here as on the numpy backend"""

    target = [0.1, -0.2, 0.1]

    def _solve(self, simple_chain, **kwargs):
        return simple_chain.inverse_kinematics(
            target_position=self.target, backend="jax", **kwargs)

    def test_optimizer_budget_reaches_the_solver(self, simple_chain):
        converged = self._solve(simple_chain)
        starved = self._solve(simple_chain, optimizer_budget=1)

        assert (_jax_target_error(simple_chain, starved, self.target)
                > _jax_target_error(simple_chain, converged, self.target))

    def test_optimizer_kwargs_reach_the_solver(self, simple_chain):
        converged = self._solve(simple_chain)
        starved = self._solve(simple_chain, optimizer_kwargs={"max_nfev": 1})

        assert (_jax_target_error(simple_chain, starved, self.target)
                > _jax_target_error(simple_chain, converged, self.target))

    def test_optimizer_kwargs_refuse_to_override_the_bounds(self, simple_chain):
        with pytest.raises(ValueError):
            self._solve(simple_chain, optimizer_kwargs={"bounds": (-1, 1)})

    def test_optimizer_budget_refuses_to_be_set_twice(self, simple_chain):
        with pytest.raises(ValueError, match="optimizer_budget"):
            self._solve(simple_chain, optimizer_budget=5, optimizer_kwargs={"max_nfev": 5})

    def test_scipy_max_nfev_is_deprecated(self, simple_chain):
        with pytest.warns(DeprecationWarning, match="optimizer_budget"):
            self._solve(simple_chain, scipy_max_nfev=1)

    def test_numpy_only_arguments_no_longer_pass_unnoticed(self, simple_chain):
        """They used to be dropped in silence, which is how max_iter went unnoticed for years"""
        with pytest.warns(UserWarning, match="optimizer"):
            self._solve(simple_chain, optimizer="scalar")


class TestDHJoints:
    """DH links used to be dispatched to a joint type without a branch, and were evaluated as fixed links (#183)"""

    @pytest.fixture(params=["classic", "modified"])
    def dh_chain(self, request):
        from math import pi

        from ikpy.joint import Joint
        convention = request.param
        # UR10 table (d, a, alpha, theta); the same numbers describe another valid arm in the modified convention
        table = [
            (0.1273, 0.0, pi / 2, 0.0),
            (0.0, -0.612, 0.0, 0.0),
            (0.0, -0.5723, 0.0, 0.0),
            (0.163941, 0.0, pi / 2, 0.0),
            (0.1147, 0.0, -pi / 2, 0.0),
            (0.0922, 0.0, 0.0, 0.0),
        ]
        links = [Joint.from_dh(name=f"joint_{i}", d=d, a=a, alpha=alpha, theta=theta, bounds=(-2 * pi, 2 * pi), convention=convention, length=abs(a))
                 for i, (d, a, alpha, theta) in enumerate(table)]
        return chain.Chain([Joint.origin()] + links, active_joints_mask=[False] + [True] * 5 + [False], name="ur10_" + convention)

    def test_fk_matches_numpy(self, dh_chain):
        rng = np.random.default_rng(42)
        for _ in range(5):
            joints = rng.uniform(-np.pi, np.pi, len(dh_chain.joints))
            fk_numpy = dh_chain.forward_kinematics(joints, backend="numpy")
            fk_jax = dh_chain.forward_kinematics(joints, backend="jax")
            np.testing.assert_allclose(fk_jax, fk_numpy, rtol=1e-6, atol=1e-6)
            # A DH link is not a fixed link: the frame depends on the joint values
            assert not np.allclose(fk_numpy[:3, 3], dh_chain.forward_kinematics([0] * len(dh_chain.joints))[:3, 3], atol=1e-3)

    def test_full_kinematics_matches_numpy(self, dh_chain):
        joints = [0, 0.3, -1.2, 0.7, 0.4, -0.5, 0]
        frames_numpy = dh_chain.forward_kinematics(joints, full_kinematics=True, backend="numpy")
        frames_jax = dh_chain.forward_kinematics(joints, full_kinematics=True, backend="jax")
        assert len(frames_jax) == len(frames_numpy)
        for frame_jax, frame_numpy in zip(frames_jax, frames_numpy):
            np.testing.assert_allclose(frame_jax, frame_numpy, rtol=1e-6, atol=1e-6)

    def test_ik_reaches_a_reachable_frame(self, dh_chain):
        joints = [0, 0.3, -1.2, 0.7, 0.4, -0.5, 0]
        target = dh_chain.forward_kinematics(joints)
        initial = [0, 0.2, -1.0, 0.5, 0.3, -0.4, 0]
        ik = dh_chain.inverse_kinematics_frame(target, initial_position=initial, orientation_mode="all", backend="jax")
        np.testing.assert_allclose(dh_chain.forward_kinematics(ik), target, atol=1e-4)


MIMIC_URDF = """<?xml version="1.0" ?>
<robot name="mimic_robot">
  <link name="base_link"/>
  <link name="link1"/>
  <link name="link2"/>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0.5 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <mimic joint="joint1" multiplier="2" offset="0.1"/>
  </joint>
</robot>
"""


class TestMimicJoints:
    """The JAX backend derives mimicking joints from their master, like the NumPy one"""

    @pytest.fixture
    def mimic_chain(self, tmp_path):
        path = tmp_path / "mimic.urdf"
        path.write_text(MIMIC_URDF)
        return chain.Chain.from_urdf_file(str(path))

    def test_jax_fk_derives_the_mimic_joint(self, mimic_chain):
        # The value stored for the mimicking joint (here: 99) is ignored by both backends:
        # it is derived as 2 * 0.3 + 0.1 = 0.7
        fk_numpy = mimic_chain.forward_kinematics([0, 0.3, 99.0], backend="numpy")
        fk_jax = mimic_chain.forward_kinematics([0, 0.3, 99.0], backend="jax")
        np.testing.assert_allclose(fk_jax, fk_numpy, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(fk_jax, mimic_chain.forward_kinematics([0, 0.3, 0.7], backend="numpy"), rtol=1e-5, atol=1e-5)
        frames_jax = mimic_chain.forward_kinematics([0, 0.3, 99.0], full_kinematics=True, backend="jax")
        frames_numpy = mimic_chain.forward_kinematics([0, 0.3, 99.0], full_kinematics=True, backend="numpy")
        for frame_jax, frame_numpy in zip(frames_jax, frames_numpy):
            np.testing.assert_allclose(frame_jax, frame_numpy, rtol=1e-5, atol=1e-5)

    def test_jax_cache_active_to_full_derives_the_mimic_joint(self, mimic_chain):
        cache = mimic_chain.jax_cache
        full = np.asarray(cache.active_to_full([0.3], [0, 0, 0]))
        np.testing.assert_allclose(full, [0, 0.3, 0.7], atol=1e-6)

    def test_jax_ik_satisfies_the_mimic_relation(self, mimic_chain):
        target = mimic_chain.forward_kinematics(mimic_chain.active_to_full([0.3], [0, 0, 0]))
        solution = mimic_chain.inverse_kinematics(target_position=target[:3, 3], initial_position=[0, 0, 0], backend="jax")
        np.testing.assert_allclose(mimic_chain.forward_kinematics(solution)[:3, 3], target[:3, 3], atol=1e-4)
        np.testing.assert_allclose(solution[2], 2 * solution[1] + 0.1, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestLMSolver:
    """The Levenberg-Marquardt solver of the JAX backend"""

    @pytest.fixture
    def panda(self):
        return chain.Chain.from_urdf_file("../resources/franka_panda/panda.urdf", base="panda_link0", tip="panda_hand")

    def _targets(self, panda, n, seed=0):
        rng = np.random.default_rng(seed)
        active = np.flatnonzero(panda.active_joints_mask)
        lower = np.array([panda.joints[i].bounds[0] for i in active])
        upper = np.array([panda.joints[i].bounds[1] for i in active])
        solutions = rng.uniform(lower, upper, size=(n, len(active)))
        starts = np.clip(solutions + rng.normal(scale=0.3, size=solutions.shape), lower + 1e-3, upper - 1e-3)

        def as_full(x):
            q = np.zeros(len(panda.joints))
            q[active] = x
            return q
        return [panda.forward_kinematics(as_full(x)) for x in solutions], [as_full(x) for x in starts]

    @pytest.mark.parametrize("orientation_mode", [None, "Z", "all"])
    def test_reaches_the_target_precisely(self, panda, orientation_mode):
        targets, starts = self._targets(panda, 10)
        for target, start in zip(targets, starts):
            solution = panda.inverse_kinematics_frame(target, initial_position=start, orientation_mode=orientation_mode, backend="jax")
            reached = panda.forward_kinematics(solution)
            np.testing.assert_allclose(reached[:3, 3], target[:3, 3], atol=1e-9)
            if orientation_mode == "all":
                np.testing.assert_allclose(reached[:3, :3], target[:3, :3], atol=1e-9)

    def test_stays_within_bounds(self, panda):
        target = np.eye(4)
        target[:3, 3] = [2.0, 0, 0.5]  # out of reach: the solver pushes the joints against their limits
        solution = panda.inverse_kinematics_frame(target, backend="jax")
        for value, link in zip(solution, panda.joints):
            assert link.bounds[0] - 1e-12 <= value <= link.bounds[1] + 1e-12

    def test_matches_numpy_solution(self, panda):
        targets, starts = self._targets(panda, 5, seed=1)
        for target, start in zip(targets, starts):
            jax_solution = panda.inverse_kinematics_frame(target, initial_position=start, orientation_mode="all", backend="jax")
            numpy_solution = panda.inverse_kinematics_frame(target, initial_position=start, orientation_mode="all")
            np.testing.assert_allclose(panda.forward_kinematics(jax_solution), panda.forward_kinematics(numpy_solution), atol=1e-8)

    def test_scipy_solver_is_still_available(self, panda):
        targets, starts = self._targets(panda, 2, seed=2)
        for options in ({"solver": "scipy"}, {"scipy_method": "trf"}):
            solution = panda.inverse_kinematics_frame(targets[0], initial_position=starts[0], backend="jax", **options)
            np.testing.assert_allclose(panda.forward_kinematics(solution)[:3, 3], targets[0][:3, 3], atol=1e-5)
        assert panda.jax_cache._ik_residuals

    def test_joint_motion_weight(self, panda):
        """With a weight, among the configurations reaching a position the solver keeps one close to the start"""
        targets, starts = self._targets(panda, 1, seed=3)
        free = panda.inverse_kinematics_frame(targets[0], initial_position=starts[0], backend="jax")
        weighted = panda.inverse_kinematics_frame(targets[0], initial_position=starts[0], backend="jax", joint_motion_weight=1e-3)
        np.testing.assert_allclose(panda.forward_kinematics(weighted)[:3, 3], targets[0][:3, 3], atol=1e-5)
        active = panda.active_joints_mask
        assert np.linalg.norm((weighted - starts[0])[active]) <= np.linalg.norm((free - starts[0])[active]) + 1e-9

    def test_multi_start_is_solved_at_once(self, panda):
        targets, _ = self._targets(panda, 1, seed=4)
        solutions = panda._inverse_kinematics_solutions_frame(targets[0], initial_position=8, orientation_mode="all", backend="jax", max_error=1e-6)
        assert len(solutions) >= 1
        np.testing.assert_allclose(panda.forward_kinematics(solutions[0]), targets[0], atol=1e-8)
        assert (("all", False, False, True)) in panda.jax_cache._lm_solvers
        best = panda.inverse_kinematics_frame(targets[0], initial_position={"n": 8, "seed": 0}, orientation_mode="all", backend="jax")
        np.testing.assert_allclose(panda.forward_kinematics(best), targets[0], atol=1e-8)
