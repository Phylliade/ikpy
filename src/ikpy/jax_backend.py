"""
This module implements JAX-based forward and inverse kinematics, used by the chains with ``backend="jax"``.
JAX enables automatic differentiation and JIT compilation for faster computation. The inverse kinematics are solved
by a Levenberg-Marquardt written in JAX (:func:`lm_solve`), compiled in one piece and batched over the starting
points of a multi-start; scipy's least_squares with the JAX jacobian remains available (``solver="scipy"``, selected
too by ``optimizer_kwargs`` or a ``scipy_*`` option). See :class:`JaxKinematicsCache`.
"""
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ikpy.inverse_kinematics import resolve_optimizer_options, strictly_inside_bounds
from ikpy.joint import Joint

# Check if JAX is available
JAX_AVAILABLE = True


def extract_chain_parameters(chain):
    """
    Extract chain parameters into JAX-compatible arrays.

    Parameters
    ----------
    chain: ikpy.chain.Chain
        The kinematic chain

    Returns
    -------
    dict
        Dictionary containing all joint parameters as JAX arrays: ``coefficients``, the precomputed
        transformations of the joints (n_joints, 4, 4, 4), see :attr:`ikpy.joint.Joint.coefficients`, and
        the mimic relations
    """
    # Mimic relations, in dependency order (a master always comes before
    # the joints mimicking it): the joint at dep_indices[i] takes the value
    # dep_multipliers[i] * joints[dep_masters[i]] + dep_offsets[i]
    mimic_dependencies = chain.mimic_dependencies

    others = [joint.name for joint in chain.joints if not isinstance(joint, Joint)]
    if others:
        raise ValueError(f"The JAX backend only knows the joints of the class ikpy.joint.Joint (built from a URDF, Joint.from_dh, Joint.origin...): "
                         f"{others} are not. Build them as a Joint, or use the numpy backend")

    return {
        'coefficients': jnp.array(chain._coefficients()),
        'n_joints': len(chain.joints),
        'dep_indices': jnp.array([dep[0] for dep in mimic_dependencies], dtype=jnp.int32),
        'dep_masters': jnp.array([dep[1] for dep in mimic_dependencies], dtype=jnp.int32),
        'dep_multipliers': jnp.array([dep[2] for dep in mimic_dependencies]),
        'dep_offsets': jnp.array([dep[3] for dep in mimic_dependencies])
    }


def apply_mimic_relations(joints, chain_params):
    """
    Derive the values of the dependent (mimic) joints from their masters.

    Parameters
    ----------
    joints: jnp.ndarray
        Joint parameters (n_joints,)
    chain_params: dict
        Chain parameters extracted by extract_chain_parameters

    Returns
    -------
    jnp.ndarray
        The joint parameters, with every mimicking joint set to
        multiplier * joints[master] + offset
    """
    if chain_params['dep_indices'].shape[0] == 0:
        # No mimicking joint: indexing the empty relation arrays would
        # fail while tracing, so skip the derivation entirely
        return joints

    def body_fn(i, joints):
        index = chain_params['dep_indices'][i]
        master = chain_params['dep_masters'][i]
        return joints.at[index].set(chain_params['dep_multipliers'][i] * joints[master] + chain_params['dep_offsets'][i])

    return jax.lax.fori_loop(0, chain_params['dep_indices'].shape[0], body_fn, joints)


def joint_frames_jax(joints, chain_params):
    """The frame of each joint relative to the previous one: (n_joints, 4, 4)

    Every joint is ``W[0] + q W[1] + sin(q) W[2] + cos(q) W[3]``, computed for all the joints at once."""
    basis = jnp.stack([jnp.ones_like(joints), joints, jnp.sin(joints), jnp.cos(joints)], axis=1)
    return jnp.einsum("nk,nkij->nij", basis, chain_params['coefficients'].astype(joints.dtype))


# Above this number of joints, the product of the frames is a loop rather than unrolled at compilation
_UNROLL_MAX_JOINTS = 64


def forward_kinematics_jax(joints, chain_params):
    """
    Compute forward kinematics using JAX.

    Parameters
    ----------
    joints: jnp.ndarray
        Joint parameters (n_joints,)
    chain_params: dict
        Chain parameters extracted by extract_chain_parameters

    Returns
    -------
    jnp.ndarray (4, 4)
        The end-effector transformation matrix
    """
    joints = apply_mimic_relations(joints, chain_params)
    frames = joint_frames_jax(joints, chain_params)
    n_joints = chain_params['n_joints']
    if n_joints <= _UNROLL_MAX_JOINTS:
        frame_matrix = frames[0]
        for i in range(1, n_joints):
            frame_matrix = frame_matrix @ frames[i]
        return frame_matrix
    return jax.lax.fori_loop(1, n_joints, lambda i, frame: frame @ frames[i], frames[0])


def forward_kinematics_full_jax(joints, chain_params):
    """
    Compute forward kinematics for all joints using JAX.

    Parameters
    ----------
    joints: jnp.ndarray
        Joint parameters (n_joints,)
    chain_params: dict
        Chain parameters extracted by extract_chain_parameters

    Returns
    -------
    jnp.ndarray (n_joints, 4, 4)
        Transformation matrices for all joints
    """
    joints = apply_mimic_relations(joints, chain_params)
    frames = joint_frames_jax(joints, chain_params)
    # The frame of joint i is frames[0] @ ... @ frames[i]: a prefix product, in about log2(n_joints) steps
    return jax.lax.associative_scan(jnp.matmul, frames)


def _lm_step(x, lam, cost, residuals, jacobian, cost_fn, lower, upper, ftol, xtol):
    """One iteration of Levenberg-Marquardt with bounds

    The joints at a bound that the gradient pushes beyond it are taken out of the system (active set), and the
    step is projected on the bounds. Returns (x, lam, cost, done)."""
    eps = jnp.finfo(x.dtype).eps
    g = jacobian.T @ residuals
    H = jacobian.T @ jacobian
    blocked = ((x <= lower) & (g > 0)) | ((x >= upper) & (g < 0))
    free = ~blocked
    both_free = free[:, None] & free[None, :]
    H_free = jnp.where(both_free, H, 0.0)
    g_free = jnp.where(free, g, 0.0)
    # Marquardt damping, scaled by the diagonal; the blocked joints get a unit diagonal and no gradient
    A = H_free + jnp.diag(lam * (jnp.diag(H_free) + eps) + jnp.where(free, 0.0, 1.0))
    dx = -jnp.linalg.solve(A, g_free)
    x_new = jnp.clip(x + dx, lower, upper)
    cost_new = cost_fn(x_new)
    better = cost_new < cost
    step = jnp.linalg.norm(x_new - x)
    done = (
        (cost < eps ** 2)
        | (jnp.max(jnp.abs(g_free)) < eps)
        | (better & (step < xtol * (xtol + jnp.linalg.norm(x))))
        | (better & (cost - cost_new < ftol * cost))
        # The damping keeps growing when no step decreases the cost anymore
        | (lam >= 1e12)
    )
    x = jnp.where(better, x_new, x)
    cost = jnp.where(better, cost_new, cost)
    lam = jnp.where(better, jnp.maximum(lam / 3, 1e-12), jnp.minimum(lam * 4, 1e12))
    return x, lam, cost, done


def lm_solve(residual_fn, x0, lower, upper, max_iter=200, ftol=1e-12, xtol=1e-12):
    """Levenberg-Marquardt with bounds, entirely in JAX: compiled in one piece, and vectorizable with vmap

    Parameters
    ----------
    residual_fn: callable
        x -> residuals, the vector whose squared norm is minimized
    x0: jnp.ndarray
        The starting point
    lower, upper: jnp.ndarray
        The bounds of x
    max_iter: int
        The maximum number of iterations
    ftol, xtol: float
        Stop when an iteration decreases the cost by less than ``ftol * cost``, or moves x by less than
        ``xtol * (xtol + |x|)``. Both are floored at the precision of the dtype

    Returns
    -------
    (x, cost, iterations)
    """
    eps = jnp.finfo(x0.dtype).eps
    ftol = jnp.maximum(ftol, 10 * eps)
    xtol = jnp.maximum(xtol, 10 * eps)

    def cost_fn(x):
        r = residual_fn(x)
        return r @ r

    def cond(state):
        return (state[3] < max_iter) & ~state[4]

    def body(state):
        x, lam, cost, iteration, _ = state
        residuals = residual_fn(x)
        jacobian = jax.jacfwd(residual_fn)(x)
        x, lam, cost, done = _lm_step(x, lam, cost, residuals, jacobian, cost_fn, lower, upper, ftol, xtol)
        return x, lam, cost, iteration + 1, done

    x0 = jnp.clip(x0, lower, upper)
    state = (x0, jnp.asarray(1e-3, x0.dtype), cost_fn(x0), 0, jnp.asarray(False))
    x, _, cost, iterations, _ = jax.lax.while_loop(cond, body, state)
    return x, cost, iterations


class JaxKinematicsCache:
    """
    Cache for JAX kinematics computations.
    Stores the compiled functions of a specific chain configuration, compiled once and then reused.

    The forward kinematics are compiled ahead of time (JAX's lower/compile API) when the cache is created, i.e.
    when the JAX backend of a chain is first used, or on their first call with ``precompile=False``. The inverse
    kinematics are compiled on their first call, separately for each mode: the orientation mode (and
    ``no_position``), whether `joint_motion_weight` is given, a single start or a batched multi-start, and the
    scipy solver. Each new mode thus takes a compilation on its first use, then runs compiled.
    """

    def __init__(self, chain, precompile=True):
        """
        Initialize the cache for a chain.

        Parameters
        ----------
        chain: ikpy.chain.Chain
            The kinematic chain
        precompile: bool
            If True, compile the forward kinematics immediately using AOT compilation (slower init, faster first
            call). If False, compile them lazily on first call. The inverse kinematics are always compiled on first
            use, for the mode in use only.
        """
        self.chain = chain
        self.chain_params = extract_chain_parameters(chain)
        self.active_joints_mask = jnp.array(chain.active_joints_mask)
        self.active_indices = jnp.where(self.active_joints_mask)[0]
        self.n_active = int(jnp.sum(self.active_joints_mask))
        self._precompile = precompile

        # Determine dtype based on JAX configuration
        try:
            from jax import config
            self._use_float64 = config.jax_enable_x64
        except (ImportError, AttributeError):
            self._use_float64 = False
        self._dtype = jnp.float64 if self._use_float64 else jnp.float32

        # Store bounds
        bounds_list = [joint.bounds for joint in chain.joints]
        lower_bounds = []
        upper_bounds = []
        for mask, bounds in zip(chain.active_joints_mask, bounds_list):
            if mask:
                lower_bounds.append(bounds[0] if np.isfinite(bounds[0]) else -np.pi * 2)
                upper_bounds.append(bounds[1] if np.isfinite(bounds[1]) else np.pi * 2)
        self.lower_bounds = jnp.array(lower_bounds, dtype=self._dtype)
        self.upper_bounds = jnp.array(upper_bounds, dtype=self._dtype)

        # Create FK functions with partial application
        self._fk_fn = partial(forward_kinematics_jax, chain_params=self.chain_params)
        self._fk_full_fn = partial(forward_kinematics_full_jax, chain_params=self.chain_params)

        # Dummy inputs for AOT compilation
        self._dummy_joints = jnp.zeros(self.chain_params['n_joints'], dtype=self._dtype)

        if precompile:
            # AOT compilation using lower/compile
            self._fk_compiled = jax.jit(self._fk_fn).lower(self._dummy_joints).compile()
            self._fk_full_compiled = jax.jit(self._fk_full_fn).lower(self._dummy_joints).compile()

        else:
            # Lazy JIT compilation (fallback)
            self._fk_compiled = None
            self._fk_full_compiled = None
            self._fk_jit = jax.jit(self._fk_fn)
            self._fk_full_jit = jax.jit(self._fk_full_fn)

        # The inverse kinematics are compiled on first use, for the mode in use only: (orientation_mode,
        # no_position, weighted, batched) -> compiled LM solver. The scipy solver has its own functions
        self._lm_solvers = {}
        self._ik_residuals = {}
        self._ik_jacobian = {}

    def _create_residual_function(self, orientation_mode, no_position):
        """
        Create a residual function for scipy least_squares.

        Parameters
        ----------
        orientation_mode: str or None
            One of None, "X", "Y", "Z", "all"
        no_position: bool
            If True, don't optimize position

        Returns
        -------
        callable
            Residual function that takes (active_joints, target_frame, initial_position)
            and returns a vector of residuals
        """
        chain_params = self.chain_params
        active_indices = self.active_indices

        def compute_residuals(active_joints, target_frame, initial_position):
            # Convert to full joints
            full_joints = initial_position.at[active_indices].set(active_joints)

            # Compute FK
            fk = forward_kinematics_jax(full_joints, chain_params)

            residuals = []

            # Position error
            if not no_position:
                position_error = fk[:3, 3] - target_frame[:3, 3]
                residuals.append(position_error)

            # Orientation error based on mode
            if orientation_mode == "X":
                orientation_error = fk[:3, 0] - target_frame[:3, 0]
                residuals.append(orientation_error)
            elif orientation_mode == "Y":
                orientation_error = fk[:3, 1] - target_frame[:3, 1]
                residuals.append(orientation_error)
            elif orientation_mode == "Z":
                orientation_error = fk[:3, 2] - target_frame[:3, 2]
                residuals.append(orientation_error)
            elif orientation_mode == "all":
                orientation_error = (fk[:3, :3] - target_frame[:3, :3]).ravel()
                residuals.append(orientation_error)

            return jnp.concatenate(residuals) if len(residuals) > 1 else residuals[0]

        return compute_residuals

    def forward_kinematics(self, joints, full_kinematics=False):
        """
        Compute forward kinematics using pre-compiled functions.

        Parameters
        ----------
        joints: array-like
            Joint parameters
        full_kinematics: bool
            If True, return all intermediate frames

        Returns
        -------
        np.ndarray
            Transformation matrix or list of matrices
        """
        joints = jnp.array(joints, dtype=self._dtype)

        if full_kinematics:
            if self._fk_full_compiled is not None:
                result = self._fk_full_compiled(joints)
            else:
                result = self._fk_full_jit(joints)
            return [np.array(result[i]) for i in range(self.chain_params['n_joints'])]
        else:
            if self._fk_compiled is not None:
                return np.array(self._fk_compiled(joints))
            else:
                return np.array(self._fk_jit(joints))

    def active_to_full(self, active_joints, initial_position):
        """Convert active joints to full joint array"""
        initial_position = jnp.array(initial_position, dtype=self._dtype)
        full_joints = initial_position.at[self.active_indices].set(active_joints)
        return apply_mimic_relations(full_joints, self.chain_params)

    def active_from_full(self, joints):
        """Extract active joints from full joint array"""
        return jnp.array(joints, dtype=self._dtype)[self.active_joints_mask]

    # The defaults of the scipy solver, used when an argument is not given
    _SCIPY_DEFAULTS = {"use_analytical_jacobian": True, "scipy_method": "trf", "scipy_x_scale": "jac",
                       "scipy_loss": "linear", "scipy_gtol": None, "scipy_max_nfev": None,
                       "scipy_tr_solver": None, "scipy_tr_options": None, "scipy_verbose": 0}

    def _lm_solver(self, orientation_mode, no_position, weighted, batched):
        """The compiled LM solver of a mode: (x0, target_frame, initial_position, weight, max_iter, ftol, xtol)
        -> (x, cost, iterations), vectorized over x0 and initial_position when batched"""
        key = (orientation_mode, no_position, weighted, batched)
        if key not in self._lm_solvers:
            residual_fn = self._create_residual_function(orientation_mode, no_position)
            lower, upper = self.lower_bounds, self.upper_bounds
            active_indices = self.active_indices

            def solve(x0, target_frame, initial_position, weight, max_iter, ftol, xtol):
                start = initial_position[active_indices]

                def residuals(x):
                    r = residual_fn(x, target_frame, initial_position)
                    if weighted:
                        # Separate residuals: adding the penalty to each component of the error would bias the solution
                        r = jnp.concatenate([r, weight * (x - start)])
                    return r

                return lm_solve(residuals, x0, lower, upper, max_iter, ftol, xtol)

            if batched:
                solve = jax.vmap(solve, in_axes=(0, None, 0, None, None, None, None))
            self._lm_solvers[key] = jax.jit(solve, static_argnums=(4,))
        return self._lm_solvers[key]

    def _lm_options(self, tol, optimizer_budget):
        # About two evaluations per iteration: the residuals at the trial point and the jacobian
        max_iter = 200 if optimizer_budget is None else max(1, int(optimizer_budget) // 2)
        tol = 1e-12 if tol is None else float(tol)
        return max_iter, tol, tol

    def inverse_kinematics_starts(self, target_frame, starts, orientation_mode=None, no_position=False,
                                  tol=None, optimizer_budget=None):
        """Solve the inverse kinematics from several starting points at once, with the compiled LM solver

        Parameters
        ----------
        target_frame: np.ndarray (4, 4)
        starts: np.ndarray (n_starts, n_joints)
            The starting points, held joints included
        orientation_mode, no_position, tol, optimizer_budget: see :meth:`inverse_kinematics`

        Returns
        -------
        np.ndarray (n_starts, n_joints)
            The solution reached from each starting point
        """
        starts = jnp.array(starts, dtype=self._dtype)
        x0 = jnp.stack([strictly_inside_bounds(np.array(self.active_from_full(start)), np.stack([self.lower_bounds, self.upper_bounds], axis=1)) for start in starts]).astype(self._dtype)
        solver = self._lm_solver(orientation_mode, no_position, False, True)
        max_iter, ftol, xtol = self._lm_options(tol, optimizer_budget)
        x, _, _ = solver(x0, jnp.array(target_frame, dtype=self._dtype), starts, 0.0, max_iter, ftol, xtol)
        full = starts.at[:, self.active_indices].set(x)
        return np.array(jax.vmap(lambda joints: apply_mimic_relations(joints, self.chain_params))(full))

    def inverse_kinematics(self, target_frame, initial_position=None,
                           orientation_mode=None, no_position=False,
                           tol=None, optimizer_budget=None, optimizer_kwargs=None,
                           solver=None, joint_motion_weight=None, **scipy_options):
        """
        Compute inverse kinematics with JAX.

        By default, with a Levenberg-Marquardt solver written in JAX and compiled in one piece, on first use for
        the mode in use. The former solver, scipy's least_squares driven with the JAX jacobian, is used with
        ``solver="scipy"``, or as soon as one of its options is given.

        Parameters
        ----------
        target_frame: np.ndarray (4, 4)
            Target pose
        initial_position: np.ndarray
            Initial joint positions
        orientation_mode: str
            Orientation constraint mode: None, "X", "Y", "Z", or "all"
        no_position: bool
            Disable position optimization
        tol: float
            Convergence tolerance. Means the same thing on every backend. Defaults to 1e-12 for the LM solver,
            1e-6 for the scipy solver
        optimizer_budget: int
            Approximate number of evaluations the optimizer is allowed, to trade accuracy for
            speed. Means the same thing on every backend. Replaces scipy_max_nfev.
        optimizer_kwargs: dict
            Escape hatch for the scipy solver: forwarded as-is to :func:`scipy.optimize.least_squares`.
            Takes precedence over the scipy_* arguments.
        solver: str
            "lm" (the default) or "scipy"
        joint_motion_weight: float
            See :func:`ikpy.inverse_kinematics.inverse_kinematic_optimization`
        scipy_options:
            The options of the scipy solver: use_analytical_jacobian (True), scipy_method ('trf'),
            scipy_x_scale ('jac'), scipy_loss ('linear'), scipy_gtol, scipy_max_nfev (deprecated, use
            optimizer_budget), scipy_tr_solver, scipy_tr_options, scipy_verbose (0)

        Returns
        -------
        np.ndarray
            Optimal joint positions
        """
        unknown = set(scipy_options) - set(self._SCIPY_DEFAULTS)
        if unknown:
            raise TypeError(f"Unknown arguments for the JAX inverse kinematics: {sorted(unknown)}")
        if solver is None:
            solver = "scipy" if (scipy_options or optimizer_kwargs) else "lm"
        if solver not in ("lm", "scipy"):
            raise ValueError(f"Unknown solver: {solver}. Expected 'lm' or 'scipy'")
        if orientation_mode not in (None, "X", "Y", "Z", "all"):
            raise ValueError(f"Unknown orientation mode: {orientation_mode}")
        if orientation_mode is None and no_position:
            raise ValueError("Unable to optimize against neither position or orientation")
        if initial_position is None:
            initial_position = np.zeros(len(self.chain.joints))

        if solver == "scipy":
            if joint_motion_weight is not None:
                raise ValueError("joint_motion_weight is only supported by the 'lm' solver of the JAX backend")
            options = dict(self._SCIPY_DEFAULTS, **scipy_options)
            return self._inverse_kinematics_scipy(target_frame, initial_position, orientation_mode, no_position,
                                                  1e-6 if tol is None else tol, optimizer_budget, optimizer_kwargs, **options)

        initial_position_jax = jnp.array(initial_position, dtype=self._dtype)
        bounds = np.stack([self.lower_bounds, self.upper_bounds], axis=1)
        x0 = jnp.array(strictly_inside_bounds(np.array(self.active_from_full(initial_position_jax)), bounds), dtype=self._dtype)
        weighted = joint_motion_weight is not None
        solve = self._lm_solver(orientation_mode, no_position, weighted, False)
        max_iter, ftol, xtol = self._lm_options(tol, optimizer_budget)
        x, _, _ = solve(x0, jnp.array(target_frame, dtype=self._dtype), initial_position_jax,
                        float(joint_motion_weight) if weighted else 0.0, max_iter, ftol, xtol)
        return np.array(self.active_to_full(x, initial_position_jax))

    def _inverse_kinematics_scipy(self, target_frame, initial_position, orientation_mode, no_position, tol,
                                  optimizer_budget, optimizer_kwargs, use_analytical_jacobian, scipy_method,
                                  scipy_x_scale, scipy_loss, scipy_gtol, scipy_max_nfev, scipy_tr_solver,
                                  scipy_tr_options, scipy_verbose):
        """scipy's least_squares, with the jacobian computed by JAX: see :meth:`inverse_kinematics`"""
        import scipy.optimize

        # Convert inputs to JAX arrays
        target_frame_jax = jnp.array(target_frame, dtype=self._dtype)
        initial_position_jax = jnp.array(initial_position, dtype=self._dtype)

        # Get the pre-compiled functions for this configuration
        key = (orientation_mode, no_position)

        # Initial active joints
        x0 = self.active_from_full(initial_position_jax)

        # Use scipy least_squares with JAX-computed jacobian
        residual_fn = self._ik_residuals.get(key)
        jacobian_fn = self._ik_jacobian.get(key)

        if residual_fn is None or jacobian_fn is None:
            # Compiled ahead of time on first use, then kept: a compiled function is called with less overhead
            # than a jitted one, which counts for scipy, calling them from Python at every iteration
            res_fn = self._create_residual_function(orientation_mode, no_position)
            dummy = (jnp.zeros(self.n_active, dtype=self._dtype), jnp.eye(4, dtype=self._dtype),
                     jnp.zeros(self.chain_params['n_joints'], dtype=self._dtype))
            residual_fn = self._ik_residuals[key] = jax.jit(res_fn).lower(*dummy).compile()
            jacobian_fn = self._ik_jacobian[key] = jax.jit(jax.jacfwd(res_fn)).lower(*dummy).compile()

        # Wrapper functions for scipy (convert JAX arrays to numpy)
        def residuals_np(x):
            return np.array(residual_fn(
                jnp.array(x, dtype=self._dtype),
                target_frame_jax,
                initial_position_jax
            ))

        def jacobian_np(x):
            return np.array(jacobian_fn(
                jnp.array(x, dtype=self._dtype),
                target_frame_jax,
                initial_position_jax
            ))

        # Bounds for scipy (not used with 'lm' method)
        bounds = (np.array(self.lower_bounds), np.array(self.upper_bounds))

        # Build kwargs for scipy.optimize.least_squares. The portable arguments are translated by
        # the same helper as the numpy backend, so optimizer_budget and tol mean the same thing here
        scipy_kwargs = resolve_optimizer_options("least_squares", optimizer_budget, tol, optimizer_kwargs)

        if scipy_max_nfev is not None:
            warnings.warn(
                "scipy_max_nfev is deprecated, use optimizer_budget instead: it bounds the work of the "
                "optimizer the same way for every optimizer and every backend.",
                DeprecationWarning,
                stacklevel=2)
            scipy_kwargs.setdefault('max_nfev', scipy_max_nfev)

        # The remaining scipy_* arguments have no portable equivalent, so they only fill in what
        # optimizer_kwargs has not already set
        scipy_kwargs.setdefault('method', scipy_method)
        scipy_kwargs.setdefault('loss', scipy_loss)
        scipy_kwargs.setdefault('verbose', scipy_verbose)

        # Add gtol if specified
        if scipy_gtol is not None:
            scipy_kwargs.setdefault('gtol', scipy_gtol)

        method = scipy_kwargs['method']

        # Add bounds only for methods that support them
        if method != 'lm':
            scipy_kwargs['bounds'] = bounds

        # Add x_scale if specified
        if scipy_x_scale is not None:
            scipy_kwargs.setdefault('x_scale', scipy_x_scale)

        # Add trust-region solver options (only for 'trf' and 'dogbox')
        if method in ('trf', 'dogbox'):
            if scipy_tr_solver is not None:
                scipy_kwargs.setdefault('tr_solver', scipy_tr_solver)
            if scipy_tr_options is not None:
                scipy_kwargs.setdefault('tr_options', scipy_tr_options)

        # Add Jacobian if requested
        if use_analytical_jacobian:
            scipy_kwargs['jac'] = jacobian_np

        # The starting point must be strictly inside the bounds, see strictly_inside_bounds
        x0 = strictly_inside_bounds(np.array(x0), np.stack(bounds, axis=1))

        # Run scipy least_squares
        result = scipy.optimize.least_squares(
            residuals_np,
            x0,
            **scipy_kwargs
        )
        optimal_active = jnp.array(result.x, dtype=self._dtype)

        # Convert back to full joints
        result = self.active_to_full(optimal_active, initial_position_jax)

        # Convert to numpy for compatibility
        return np.array(result)
