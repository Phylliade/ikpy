import warnings

import numpy as np
import scipy.optimize

from . import logs

# Check for JAX availability
try:
    import jax  # noqa: F401
    import jax.numpy as jnp  # noqa: F401
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


ORIENTATION_COEFF = 1.


def _refuse_duplicate(options, keys, argument):
    """Refuse to let a portable argument and its raw SciPy equivalent both set the same knob"""
    clash = [key for key in keys if key in options]
    if clash:
        raise ValueError(
            f"{argument} and optimizer_kwargs={({key: options[key] for key in clash})} both set the same option. Pass only one of them.")


def resolve_optimizer_options(optimizer, optimizer_budget=None, tol=None, optimizer_kwargs=None):
    """
    Translate the portable optimizer arguments into the keys of the optimizer in use.

    `optimizer_budget` and `tol` mean the same thing whatever the optimizer or the backend, and
    this is where that promise is kept. Everything else travels through `optimizer_kwargs`, which
    is passed to SciPy untouched.

    Parameters
    ----------
    optimizer: str
        The optimizer the options are destined for: "least_squares" or "scalar".
    optimizer_budget: int
        Approximate number of evaluations the optimizer is allowed.
    tol: float
        Convergence tolerance.
    optimizer_kwargs: dict
        Raw keyword arguments for the SciPy optimizer.

    Returns
    -------
    dict
        The keyword arguments to give to the SciPy optimizer.
    """
    options = dict(optimizer_kwargs) if optimizer_kwargs is not None else {}

    if "bounds" in options:
        # The bounds come from the limits of the links, so letting them through would silently
        # detach the solution from the chain it is supposed to describe
        raise ValueError("The bounds are derived from the chain and cannot be overridden in optimizer_kwargs")

    if optimizer == "scalar":
        if optimizer_budget is not None:
            nested = dict(options.get("options") or {})
            _refuse_duplicate(nested, ["maxfun", "maxiter"], "optimizer_budget")
            nested["maxfun"] = optimizer_budget
            options["options"] = nested
        if tol is not None:
            _refuse_duplicate(options, ["tol"], "tol")
            options["tol"] = tol
    else:
        if optimizer_budget is not None:
            _refuse_duplicate(options, ["max_nfev"], "optimizer_budget")
            options["max_nfev"] = optimizer_budget
        if tol is not None:
            _refuse_duplicate(options, ["ftol", "xtol"], "tol")
            options["ftol"] = tol
            options["xtol"] = tol

    return options


def target_error(chain, joints, target_frame, orientation_mode=None, no_position=False):
    """Return the residual vector of a configuration against a target, as the optimizer sees it

    Parameters
    ----------
    chain: ikpy.chain.Chain
        The chain
    joints: numpy.array
        A configuration of the chain, one value per link
    target_frame: numpy.array
        The 4x4 target frame
    orientation_mode: str
        See :func:`inverse_kinematic_optimization`
    no_position: bool
        Do not account for the position

    Returns
    -------
    numpy.array
        The concatenation of the position error (3,) and the orientation error (3,) or (9,), those present
    """
    fk = chain.forward_kinematics(joints)
    errors = []
    if not no_position:
        errors.append(fk[:3, 3] - target_frame[:3, 3])
    if orientation_mode in ("X", "Y", "Z"):
        column = "XYZ".index(orientation_mode)
        errors.append(ORIENTATION_COEFF * (fk[:3, column] - target_frame[:3, column]))
    elif orientation_mode == "all":
        errors.append(ORIENTATION_COEFF * (fk[:3, :3] - target_frame[:3, :3]).ravel())
    elif orientation_mode is not None:
        raise ValueError(f"Unknown orientation mode: {orientation_mode}")
    if len(errors) == 0:
        raise ValueError("Unable to compute an error against neither position or orientation")
    return np.concatenate(errors)


def sample_initial_positions(chain, n_samples, seed=None, around=None, radius=None, spread=None):
    """Draw starting points for the inverse kinematics, inside the joint limits

    Each active link is drawn uniformly within its bounds. A revolute link without a bound on one side or both
    is drawn within a full turn, which covers every orientation: ``[-pi, pi]``, or from its finite bound. An
    active prismatic link always has finite bounds, see :class:`ikpy.chain.Chain`. The held links take the value
    given in the active_links_mask, the other inactive links 0.

    Parameters
    ----------
    chain: ikpy.chain.Chain
        The chain
    n_samples: int
        The number of starting points
    seed: int or numpy.random.Generator
        Optional : the seed of the random draws, for reproducibility
    around: numpy.array
        Deprecated : a configuration whose values the inactive links take. Give the value of the held links in
        the active_links_mask instead. With `radius`, the active links are drawn within
        ``[around - radius, around + radius]``, clipped to their bounds
    radius: float
        Deprecated : see `around`
    spread: float
        Deprecated : with `around` or `radius`, the half-width of the range of a link without a bound, ``pi`` by
        default

    Returns
    -------
    numpy.array
        The starting points, of shape (n_samples, n_links), each one inside the bounds of the links
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    if radius is not None and around is None:
        raise ValueError("radius needs a configuration to draw around")
    legacy = around is not None or radius is not None or spread is not None
    if legacy:
        warnings.warn("around, radius and spread are deprecated: give the values of the held links in the active_links_mask, and the starting points to keep in initial_position", FutureWarning, stacklevel=3)
        if spread is None:
            spread = np.pi
    rng = np.random.default_rng(seed)
    center = np.zeros(len(chain.links)) if around is None else np.array(around, dtype=float)
    held = ~np.isnan(chain.fixed_values)
    center[held] = chain.fixed_values[held]
    samples = np.tile(center, (n_samples, 1))
    unbounded_prismatic = []
    for index, (active, link) in enumerate(zip(chain.active_links_mask, chain.links)):
        if not active:
            continue
        lower, upper = link.bounds
        if legacy:
            sampling_center = np.clip(center[index], lower, upper)
            if radius is not None:
                lower = max(lower, sampling_center - radius)
                upper = min(upper, sampling_center + radius)
            if not np.isfinite(lower):
                lower = sampling_center - spread
            if not np.isfinite(upper):
                upper = sampling_center + spread
        elif np.isfinite(lower) and np.isfinite(upper):
            pass
        else:
            if link.joint_type == "prismatic":
                unbounded_prismatic.append(link.name)
            if np.isfinite(lower):
                upper = lower + 2 * np.pi
            elif np.isfinite(upper):
                lower = upper - 2 * np.pi
            else:
                lower, upper = -np.pi, np.pi
        samples[:, index] = rng.uniform(lower, upper, n_samples)
    if unbounded_prismatic:
        raise ValueError(f"The active prismatic links {unbounded_prismatic} have no bound on one side or both, so no range to draw starting points from: give them bounds, hold them in the active_links_mask, or give the starting points")
    return samples


def strictly_inside_bounds(x0, bounds, margin=1e-3):
    """Return a starting point strictly inside the bounds, for the trust-region optimizers of SciPy

    Parameters
    ----------
    x0: numpy.array
        The starting point, one value per active link
    bounds: numpy.array
        The bounds of the active links, of shape (n_links, 2)
    margin: float
        The distance kept from each finite bound, shrunk when the range of a link is narrower

    Returns
    -------
    numpy.array
        The starting point, moved inside the bounds where needed

    Notes
    -----
    `scipy.optimize.least_squares` only nudges a starting point lying on a bound by about 1e-10, and sets its
    initial trust radius to the norm of the (scaled) starting point. A chain starting with every joint at zero,
    one of them on a bound such as a prismatic joint with `lower="0"`, therefore gets a trust radius of 1e-10:
    the first step is negligible, the relative decrease of the cost falls under `ftol`, and the optimizer stops
    on its starting point. Keeping a real margin from the bounds avoids that. A starting point outside the
    bounds is clipped instead of being refused by SciPy.
    """
    x0 = np.array(x0, dtype=float)
    lower, upper = np.asarray(bounds, dtype=float).T
    finite_range = np.where(np.isfinite(lower) & np.isfinite(upper), upper - lower, np.inf)
    margins = np.minimum(margin, finite_range / 4)
    low = np.where(np.isfinite(lower), lower + margins, -np.inf)
    high = np.where(np.isfinite(upper), upper - margins, np.inf)
    outside = (x0 < lower) | (x0 > upper)
    if np.any(outside):
        warnings.warn(f"The initial position is outside the bounds of the links {np.flatnonzero(outside).tolist()}: it is clipped to the bounds")
    return np.clip(x0, low, high)


def take_joint_motion_weight(kwargs, stacklevel=3):
    """Replace the deprecated `regularization_parameter` of the keyword arguments by `joint_motion_weight`, in place

    Called by every entry point of the inverse kinematics, so the deprecation warning points at the caller and is
    raised once per call, not once per step of a trajectory or per starting point.
    """
    if "regularization_parameter" not in kwargs:
        return kwargs
    regularization_parameter = kwargs.pop("regularization_parameter")
    if regularization_parameter is None:
        return kwargs
    if kwargs.get("joint_motion_weight") is not None:
        raise ValueError("Give joint_motion_weight only: regularization_parameter is its deprecated name")
    warnings.warn(
        "regularization_parameter is deprecated and will be removed in a future version: use joint_motion_weight, "
        "which is the same coefficient. Since IKPy 4.8 it enters the cost squared (||error||^2 + "
        "joint_motion_weight^2 * ||x - x0||^2), so a value tuned for an earlier version may need to be retuned.",
        DeprecationWarning,
        stacklevel=stacklevel)
    kwargs["joint_motion_weight"] = regularization_parameter
    return kwargs


def inverse_kinematic_optimization(chain, target_frame, starting_nodes_angles, regularization_parameter=None, max_iter=None, orientation_mode=None, no_position=False, optimizer="least_squares", optimizer_budget=None, tol=None, optimizer_kwargs=None, joint_motion_weight=None):
    """
    Computes the inverse kinematic on the specified target

    Parameters
    ----------
    chain: ikpy.chain.Chain
        The chain used for the Inverse kinematics.
    target_frame: numpy.array
        The desired target.
    starting_nodes_angles: numpy.array
        The initial pose of your chain.
    regularization_parameter: float
        Deprecated name of `joint_motion_weight`.
    max_iter: int
        Deprecated and ignored: it never named a real stopping criterion. Use `optimizer_budget`.
    orientation_mode: str
        Orientation to target. Choices:
        * None: No orientation
        * "X": Target the X axis
        * "Y": Target the Y axis
        * "Z": Target the Z axis
        * "all": Target the three axes
    no_position: bool
        Do not optimize against position
    optimizer: str
        The optimizer to use. Choices:
        * "least_squares": Use scipy.optimize.least_squares (the default)
        * "scalar": Use scipy.optimize.minimize (the default prior to IKPy 3.3)
    optimizer_budget: int
        Approximate number of evaluations the optimizer is allowed, to trade accuracy for speed.
        It means the same thing for every optimizer and every backend. It is a budget rather than
        a hard cap: an optimizer finishing a gradient estimation can overshoot it slightly.
    tol: float
        Convergence tolerance. Like `optimizer_budget`, it means the same thing everywhere.
    optimizer_kwargs: dict
        Escape hatch for the options that have no portable equivalent, forwarded as-is to the
        SciPy optimizer in use: :func:`scipy.optimize.least_squares` for "least_squares",
        :func:`scipy.optimize.minimize` for "scalar". Prefer `optimizer_budget` and `tol` when
        they cover your need. The bounds are derived from the chain, so they cannot be set here,
        and neither can an option a portable argument is already setting.
    joint_motion_weight: float
        Optional : how much moving the active joints away from the starting pose costs, against the error on the
        target. The optimizer then minimizes ||error||^2 + joint_motion_weight^2 * ||x - x0||^2, with x0 the
        active joints of `starting_nodes_angles`: among the configurations that reach the target (a redundant
        chain has many), it prefers the one closest to the starting pose, and when the target is out of reach or
        near a singularity, it trades a little accuracy for a smaller motion. The position error is in meters,
        so with a weight w, moving the joints by 1 rad costs as much as missing the target by w meters.
    """
    if optimizer not in ["least_squares", "scalar"]:
        raise ValueError(f"Unknown solver: {optimizer}")

    # Begin with the position
    target = target_frame[:3, -1]

    # Initial function call when optimizing
    def optimize_basis(x):
        # y = np.append(starting_nodes_angles[:chain.first_active_joint], x)
        y = chain.active_to_full(x, starting_nodes_angles)
        fk = chain.forward_kinematics(y)

        return fk

    # Compute error to target
    def optimize_target_function(fk):
        target_error = (fk[:3, -1] - target)

        # We need to return the fk, it will be used in a later function
        # This way, we don't have to recompute it
        return target_error

    if orientation_mode is None:
        if no_position:
            raise ValueError("Unable to optimize against neither position or orientation")

        else:
            def optimize_function(x):
                fk = optimize_basis(x)
                target_error = optimize_target_function(fk)
                return target_error
    else:
        # Only get the first orientation vector
        if orientation_mode == "X":
            target_orientation = target_frame[:3, 0]

            def get_orientation(fk):
                return fk[:3, 0]

        elif orientation_mode == "Y":
            target_orientation = target_frame[:3, 1]

            def get_orientation(fk):
                return fk[:3, 1]

        elif orientation_mode == "Z":
            target_orientation = target_frame[:3, 2]

            def get_orientation(fk):
                return fk[:3, 2]

        elif orientation_mode == "all":
            target_orientation = target_frame[:3, :3]

            def get_orientation(fk):
                return fk[:3, :3]
        else:
            raise ValueError(f"Unknown orientation mode: {orientation_mode}")

        if not no_position:
            def optimize_function(x):
                # Note: This function casts x into a np.float64 array, to have good precision in the computation of the gradients
                fk = optimize_basis(x)

                target_error = optimize_target_function(fk)
                orientation_error = (get_orientation(fk) - target_orientation).ravel()

                # Put more pressure on optimizing the distance to target, to avoid being stuck in a local minimum where the orientation is perfectly reached, but the target is nowhere to be reached
                total_error = np.concatenate([target_error, ORIENTATION_COEFF * orientation_error])

                return total_error
        else:
            def optimize_function(x):
                fk = optimize_basis(x)

                orientation_error = (get_orientation(fk) - target_orientation).ravel()
                total_error = orientation_error

                return total_error

    if starting_nodes_angles is None:
        raise ValueError("starting_nodes_angles must be specified")

    joint_motion_weight = take_joint_motion_weight({"regularization_parameter": regularization_parameter, "joint_motion_weight": joint_motion_weight})["joint_motion_weight"]

    # If the motion of the joints is weighted
    if joint_motion_weight is not None:
        starting_active_angles = chain.active_from_full(starting_nodes_angles)

        # Separate residuals: adding the penalty to each component of the error would bias the solution
        def optimize_total(x):
            return np.concatenate([optimize_function(x), joint_motion_weight * (x - starting_active_angles)])
    else:
        optimize_total = optimize_function

    # Compute bounds
    real_bounds = [link.bounds for link in chain.links]
    # real_bounds = real_bounds[chain.first_active_joint:]
    real_bounds = chain.active_from_full(real_bounds)

    logs.logger.info(f"Bounds: {real_bounds}")

    if max_iter is not None:
        warnings.warn(
            "max_iter is not used anymore in the IK, and using it as a parameter will raise an exception in the "
            "future. Use optimizer_budget instead, which bounds the work of the optimizer the same way for every "
            "optimizer and every backend.",
            DeprecationWarning,
            stacklevel=2)

    optimizer_options = resolve_optimizer_options(optimizer, optimizer_budget, tol, optimizer_kwargs)

    # The starting point must be strictly inside the bounds, see strictly_inside_bounds
    x0 = strictly_inside_bounds(chain.active_from_full(starting_nodes_angles), real_bounds)

    # least squares optimization
    if optimizer == "scalar":
        def optimize_scalar(x):
            return np.linalg.norm(optimize_total(x))
        res = scipy.optimize.minimize(optimize_scalar, x0, bounds=real_bounds, **optimizer_options)
    elif optimizer == "least_squares":
        # We need to unzip the bounds
        real_bounds = np.moveaxis(real_bounds, -1, 0)
        res = scipy.optimize.least_squares(optimize_total, x0, bounds=real_bounds, **optimizer_options)

    if res.status != -1:
        logs.logger.info(f"Inverse kinematic optimisation OK, termination status: {res.status}")
    else:
        logs.logger.warning(f"Inverse kinematic optimisation returned an error: termination status: {res.status}")

    return chain.active_to_full(res.x, starting_nodes_angles)
