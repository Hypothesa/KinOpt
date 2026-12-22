"""Local optimization drivers for kinopt.local.

``run_optimization`` runs one fit with SciPy SLSQP (hard constraints, the default ``scipy-slsqp``) or a
JAXopt solver (quadratic constraint penalty); ``multistart_run_optimization`` runs many starts in parallel
and selects the best.
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from jaxopt import LBFGS, LBFGSB, ProjectedGradient
from jaxopt.projection import projection_box, projection_non_negative
from dataclasses import dataclass
from joblib import Parallel, delayed
from scipy.optimize import minimize
from kinopt.local.config.logconf import LazyLogger

logger = LazyLogger()
jax.config.update("jax_enable_x64", True)

# A start is feasible when its constraint violation (sum of squared residuals) is at most CONSTRAINT_TOL.
CONSTRAINT_TOL = 1e-8
# JAXopt stopping tolerance; also the convergence test on the final solver error.
OPT_SUCCESS_TOL = 1e-4
MAXITER = 200000
# Weight of the quadratic constraint penalty in the JAXopt methods.
PENALTY_WEIGHT = 1e4
# With a stiff objective the penalty is raised by PENALTY_STEP, up to PENALTY_MAX, until the constraints hold.
PENALTY_STEP = 10.0
PENALTY_MAX = 1e8
SLSQP_MAXITER = 20000  # as in the SciPy SLSQP backend of phoskintime@6eb04fa
#: SLSQP's stopping tolerance on the change of the objective. With SciPy's default (1e-6) and finite-difference
#: gradients SLSQP stopped while the KKT stationarity residual was still about 2e-4; with the exact gradient and this
#: tolerance it reaches about 1e-7 (see the documentation, "Convergence and acceptance").
SLSQP_FTOL = 1e-12
#: Acceptance of a start: converged, every constraint residual and bound violation at most ACCEPT_RESIDUAL, and the
#: KKT conditions pass (kinopt.optimality.kkt_diagnostics, default tolerances).
ACCEPT_RESIDUAL = 1e-10


#: How the SLSQP path evaluates sum-to-one constraints given as ``SumToOne`` objects: "jit" (one vector function
#: compiled with ``jax.jit``; bit-identical to evaluating each constraint with JAX) or "numpy" (one NumPy vector
#: function; faster than per-constraint JAX but not bit-identical: NumPy and XLA sum in different orders).
SLSQP_CONSTRAINT_EVAL = "jit"


def _slsqp_constraints(constraints):
    """Return the SciPy SLSQP constraints, merging ``SumToOne`` equality constraints into one vector function.

    SLSQP evaluates each constraint dict, and its finite-difference Jacobian, separately; evaluating 63 small JAX
    expressions one by one dominated the run time. When every equality constraint is a ``SumToOne``, they are
    replaced by a single vector function, with the same values in the same order, so the optimizer sees the same
    constraint system. Other constraints are passed through unchanged.

    Args:
        constraints (list): SciPy-style constraint dicts.

    Returns:
        list: Constraint dicts for ``scipy.optimize.minimize``.
    """
    from kinopt.local.optcon.construct import SumToOne
    eqs = [c for c in constraints if c.get("type", "eq") == "eq"]
    if not eqs or not all(isinstance(c.get("fun"), SumToOne) and not c.get("jac") for c in eqs):
        return constraints
    slices = [(c["fun"].start, c["fun"].count) for c in eqs]
    others = [c for c in constraints if c.get("type", "eq") != "eq"]
    if SLSQP_CONSTRAINT_EVAL == "numpy":
        def eq_vector(x):
            return np.array([np.sum(x[s:s + n]) - 1.0 for s, n in slices])
    elif SLSQP_CONSTRAINT_EVAL == "jit":
        compiled = jax.jit(lambda x: jnp.stack([jnp.sum(x[s:s + n]) - 1 for s, n in slices]))

        def eq_vector(x):
            return np.asarray(compiled(jnp.asarray(x, dtype=jnp.float64)))
    else:
        raise ValueError(f"Unknown SLSQP_CONSTRAINT_EVAL {SLSQP_CONSTRAINT_EVAL!r}")
    return [{"type": "eq", "fun": eq_vector}] + others


def _run_scipy_slsqp(obj_fun, params_initial, bounds, constraints, legacy_scale=None):
    """Minimize with SciPy SLSQP, treating the equality constraints and bounds as hard constraints.

    The objective is the same JAX function, jitted, and SLSQP gets its exact gradient (``jax.grad``, jitted); the
    stopping tolerance is ``SLSQP_FTOL``. After the fit, the KKT conditions are evaluated with SLSQP's multipliers.

    Args:
        obj_fun (callable): Objective function of the parameter vector.
        params_initial (ndarray): Starting parameter vector.
        bounds (list of tuple): One ``(low, high)`` pair per parameter.
        constraints (list): SciPy-style constraint dicts (``{'type': 'eq', 'fun': f}``).
        legacy_scale (float | None): As for `run_optimization`.

    Returns:
        tuple: ``(res, x)``. ``res`` is the SciPy ``OptimizeResult`` with ``fun`` re-evaluated at ``x``
        and added fields: ``constr_violation`` (sum of squared equality residuals plus squared bound
        violations), ``maxcv`` (largest absolute residual or bound violation), ``kkt_stationarity`` and
        ``kkt_passed`` (the KKT verdict with SLSQP's multipliers). ``x`` is the solution
        as a float64 NumPy array.
    """
    obj_jit = jax.jit(obj_fun)
    grad_jit = jax.jit(jax.grad(obj_fun))

    def f(x):
        return float(obj_jit(jnp.asarray(x, dtype=jnp.float64)))

    def jac(x):
        return np.asarray(grad_jit(jnp.asarray(x, dtype=jnp.float64)), dtype=np.float64)

    res = minimize(f, np.asarray(params_initial, dtype=np.float64), method="SLSQP", jac=jac,
                   bounds=bounds, constraints=_slsqp_constraints(constraints),
                   options={"maxiter": SLSQP_MAXITER, "ftol": SLSQP_FTOL})
    x = np.asarray(res.x, dtype=np.float64)
    eq = np.array([float(c["fun"](x)) for c in constraints if c.get("type", "eq") == "eq"])
    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    bound_violation = np.maximum(np.maximum(lb - x, x - ub), 0.0)
    # Same measure as the JAXopt paths (sum of squared equality residuals); maxcv is the largest residual.
    res.constr_violation = float(np.sum(eq * eq) + np.sum(bound_violation ** 2))
    res.maxcv = float(max(np.max(np.abs(eq), initial=0.0), np.max(bound_violation, initial=0.0)))
    res.fun = f(x)
    res.success = bool(res.success)
    # KKT verdict of this start, with SLSQP's own multipliers (kinopt.optimality.kkt_diagnostics).
    res.kkt_stationarity, res.kkt_passed = np.nan, False
    try:
        from kinopt.optimality.kkt_diagnostics import constraint_matrix, kkt_diagnostics, kkt_verdict
        eqs = [c for c in constraints if c.get("type", "eq") == "eq"]
        A, b = constraint_matrix(eqs, len(x))
        multipliers = getattr(res, "multipliers", None)
        if legacy_scale is not None:  # the verdict that decided in KinOpt 0.11.0, only to select the same start
            res.legacy_accepted = bool(res.success and res.maxcv <= ACCEPT_RESIDUAL
                                       and kkt_diagnostics(jac(x), x, A, b, lb, ub, solver_multipliers=multipliers).passed)
        report = kkt_verdict(jac(x), x, A, b, lb, ub, multipliers, scale=legacy_scale or 1.0)
        res.kkt_stationarity = float(report.conditions.set_index("condition").loc["stationarity", "residual"])
        res.kkt_passed = bool(report.passed)
        if legacy_scale is not None and not res.kkt_passed:
            res.legacy_success, res.success = res.success, False
            res.message = (f"{res.message}; stopped early: not a stationary point of the loss (KKT stationarity "
                           f"{res.kkt_stationarity:.2g}, loss_version 1, see KNOWN_ISSUES.md KO1)")
    except (AttributeError, TypeError, ValueError):  # constraints that are not KinOpt's sum-to-one groups
        pass
    return res, x


def _curvature(fun, x, iterations=30):
    """Estimate the largest curvature of ``fun`` at ``x`` (norm of the Hessian, by power iteration)."""
    hvp = jax.jit(lambda v: jax.jvp(jax.grad(fun), (x,), (v,))[1])
    v = jnp.asarray(np.random.default_rng(0).standard_normal(x.shape[0]), dtype=jnp.float64)
    for _ in range(iterations):
        norm = jnp.linalg.norm(v)
        if not (jnp.isfinite(norm) and norm > 0):
            return 1.0
        v = hvp(v / norm)
    size = float(jnp.linalg.norm(v))
    return size if np.isfinite(size) and size > 0 else 1.0


def run_optimization(obj_fun, params_initial, opt_method, bounds, constraints, stiff=False, legacy_scale=None):
    """Run one local optimization with the given method.

    Methods (case-insensitive):

    - ``scipy-slsqp``: SciPy SLSQP with hard constraints (see ``_run_scipy_slsqp``).
    - ``l-bfgs-b`` / ``lbfgs-b`` / ``lbfgsb``, and ``slsqp``: JAXopt ``LBFGSB`` within the bounds on the
      penalized loss.
    - ``trust-constr`` is rejected (it would not keep the sum-to-one constraints).
    - ``projected-gradient`` / ``projected_gradient``: JAXopt ``ProjectedGradient`` with box projection.
    - ``non-negative`` / ``nonnegative``: ``ProjectedGradient`` onto x >= 0 (bounds ignored).
    - ``unconstrained`` / ``lbfgs-unconstrained``: JAXopt ``LBFGS`` without bounds.

    The JAXopt methods minimize ``obj_fun(x) + PENALTY_WEIGHT * penalty(x)``, where the penalty is the
    sum of squared equality residuals (and squared negative parts of ``ineq`` constraints), so the
    sum-to-one constraints hold only approximately. Only dict constraints are penalized; other entries
    (such as a ``LinearConstraint``) are skipped.

    With ``stiff`` (the ``weighted`` loss, where a time at which all sites are nearly equal has a weight up to 1e8) the
    JAXopt methods get two aids that do not change the objective: the penalty is raised (up to ``PENALTY_MAX``) until
    the constraints hold, and the projected-gradient methods divide their problem, and the tolerance with it, by its
    curvature; without that their first step goes to a corner of the box.

    For the JAXopt methods the returned result mimics a SciPy ``OptimizeResult``: ``x``, ``fun`` (the
    unpenalized objective), ``success`` (final solver error <= ``OPT_SUCCESS_TOL`` and penalty
    <= ``CONSTRAINT_TOL``), ``status``, ``message``, ``nit``, ``nfev`` (set to ``nit + 1``, not a count
    of evaluations), ``constr_violation`` and ``maxcv`` (both the penalty value) and ``jaxopt_state``.

    Args:
        obj_fun (callable): Objective function of the parameter vector; must be JAX-traceable for the JAXopt methods.
        params_initial (ndarray): Starting parameter vector.
        opt_method (str): Method name (see above).
        bounds (list of tuple): One ``(low, high)`` pair per parameter.
        constraints (list): SciPy-style constraint dicts ``{'type': 'eq' | 'ineq', 'fun': f}``.
        stiff (bool): The objective has weights of very different size (see above).
        legacy_scale (float | None): Only for ``loss_version = 1``: the factor from that loss to version 2 (1.0 for a
            loss other than ``weighted``). The fit and the selected start are those of KinOpt 0.11.0; whether a start
            converged is judged on the scale of version 2.

    Returns:
        tuple: ``(result, optimized_params)``: the result object and the solution as a NumPy array.

    Raises:
        ValueError: The method is not supported (including ``trust-constr``, which would not keep the
            sum-to-one constraints), or a constraint type is not supported.
        TypeError: A constraint is not a ``{"type", "fun"}`` dict (penalty methods), or its function cannot
            be evaluated on a JAX array.
    """
    method = str(opt_method).strip().lower()
    if method in {"trust-constr", "trust_constr"}:
        raise ValueError(
            "Method 'trust-constr' is not supported: it would not keep KinOpt's sum-to-one constraints "
            "(hard constraints). Use 'scipy-slsqp'."
        )
    if method == "scipy-slsqp":
        return _run_scipy_slsqp(obj_fun, params_initial, bounds, constraints, legacy_scale)
    # The penalty can only apply {"type", "fun"} dicts; anything else must not be dropped silently.
    for c in constraints or []:
        if not (isinstance(c, dict) and callable(c.get("fun"))):
            raise TypeError(
                f"The penalty-based methods apply each constraint as a {{'type', 'fun'}} dict; got a "
                f"{type(c).__name__} constraint, which they cannot apply."
            )
    x0 = jnp.asarray(params_initial, dtype=jnp.float64)
    lb = jnp.asarray([b[0] for b in bounds], dtype=jnp.float64)
    ub = jnp.asarray([b[1] for b in bounds], dtype=jnp.float64)

    def loss(x):
        # obj_fun must stay JAX-traceable here so JAXopt can differentiate it.
        return jnp.asarray(obj_fun(x), dtype=jnp.float64)

    def _constraint_penalty_jax(x):
        """Return the quadratic constraint penalty as a traceable JAX scalar.

        Constraint functions must accept a JAX array and must not convert it to NumPy.
        """
        if not constraints:
            return jnp.array(0.0, dtype=jnp.float64)

        penalty = jnp.array(0.0, dtype=jnp.float64)

        for c in constraints:
            ctype = c.get("type", "eq") if isinstance(c, dict) else "eq"
            cfun = c.get("fun") if isinstance(c, dict) else None

            if cfun is None:
                continue

            try:
                val = jnp.asarray(cfun(x), dtype=jnp.float64)
            except Exception as exc:
                raise TypeError(
                    "A constraint function is not JAX-compatible. "
                    "Rewrite constraint callables so they operate on jax.numpy arrays "
                    "and do not call np.asarray/np.array on traced values."
                ) from exc

            if ctype == "eq":
                penalty = penalty + jnp.sum(jnp.square(val))
            elif ctype == "ineq":
                # scipy-style inequality convention: fun(x) >= 0 is feasible.
                penalty = penalty + jnp.sum(jnp.square(jnp.minimum(val, 0.0)))
            else:
                raise ValueError(f"Unsupported constraint type: {ctype}")

        return penalty

    def _constraint_penalty_numpy(x):
        """Return the quadratic constraint penalty as a float, for reporting (accepts NumPy-only constraints)."""
        if not constraints:
            return 0.0

        x_np = np.asarray(x, dtype=np.float64)
        penalty = 0.0

        for c in constraints:
            ctype = c.get("type", "eq") if isinstance(c, dict) else "eq"
            cfun = c.get("fun") if isinstance(c, dict) else None

            if cfun is None:
                continue

            val = np.asarray(cfun(x_np), dtype=np.float64)

            if ctype == "eq":
                penalty += float(np.sum(val * val))
            elif ctype == "ineq":
                penalty += float(np.sum(np.minimum(val, 0.0) ** 2))
            else:
                raise ValueError(f"Unsupported constraint type: {ctype}")

        return penalty

    supported = {"l-bfgs-b", "lbfgs-b", "lbfgsb", "slsqp", "projected-gradient", "projected_gradient", "non-negative",
                 "nonnegative", "unconstrained", "lbfgs-unconstrained"}
    if method not in supported:
        raise ValueError(
            f"Unsupported local solver '{opt_method}'. "
            "Supported: scipy-slsqp (SciPy SLSQP, hard constraints), L-BFGS-B/lbfgsb, slsqp (LBFGSB + penalty), "
            "projected-gradient, non-negative, unconstrained."
        )

    def solve(x_start, penalty_weight):
        """Run the JAXopt solver once; returns its result and the factor its problem was divided by."""
        def penalized_loss(x):
            return loss(x) + penalty_weight * _constraint_penalty_jax(x)

        if method in {"l-bfgs-b", "lbfgs-b", "lbfgsb", "slsqp"}:
            # JAXopt counterpart of SciPy L-BFGS-B. JAXopt has no SLSQP; that name runs box-constrained LBFGSB on the
            # penalized loss (constraints approximate). Use scipy-slsqp for hard constraints.
            solver = LBFGSB(fun=penalized_loss, maxiter=MAXITER, tol=OPT_SUCCESS_TOL)
            return solver.run(x_start, bounds=(lb, ub)), 1.0
        if method in {"unconstrained", "lbfgs-unconstrained"}:
            solver = LBFGS(fun=penalized_loss, maxiter=MAXITER, tol=OPT_SUCCESS_TOL)
            return solver.run(x_start), 1.0
        scale = _curvature(penalized_loss, x_start) if stiff else 1.0
        fun = (lambda x: penalized_loss(x) / scale) if stiff else penalized_loss
        if method in {"projected-gradient", "projected_gradient"}:
            pg = ProjectedGradient(fun=fun, projection=projection_box, maxiter=MAXITER, tol=OPT_SUCCESS_TOL / scale)
            return pg.run(x_start, hyperparams_proj=(lb, ub)), scale
        pg = ProjectedGradient(fun=fun, projection=projection_non_negative, maxiter=MAXITER, tol=OPT_SUCCESS_TOL / scale)
        return pg.run(x_start), scale

    penalty_weight, earlier = PENALTY_WEIGHT, 0
    result, scale = solve(x0, penalty_weight)
    while (stiff and penalty_weight < PENALTY_MAX and bool(jnp.all(jnp.isfinite(result.params)))
           and _constraint_penalty_numpy(result.params) > CONSTRAINT_TOL):
        earlier += int(result.state.iter_num)
        penalty_weight *= PENALTY_STEP
        result, scale = solve(result.params, penalty_weight)
    x_opt = np.asarray(result.params, dtype=float)

    class JaxoptResult:
        pass

    out = JaxoptResult()
    out.x = x_opt
    out.fun = float(obj_fun(x_opt))
    out.success = True

    # OptimizeResult-like attributes; sheetutils.output_results reads success, message, nit, nfev and fun.
    state = result.state if hasattr(result, "state") else None
    iter_num = getattr(state, "iter_num", None) if state is not None else None
    error = getattr(state, "error", None) if state is not None else None

    try:
        nit = earlier + (int(np.asarray(iter_num)) if iter_num is not None else 0)
    except Exception:
        nit = 0

    try:
        # On the scale of the penalized objective (version 1 of the weighted loss: on the scale of version 2).
        final_error = float(np.asarray(error)) * scale * (legacy_scale or 1.0) if error is not None else np.nan
    except Exception:
        final_error = np.nan

    constr_violation = float(_constraint_penalty_numpy(x_opt))

    converged = (
            np.isfinite(out.fun)
            and (
                    np.isfinite(final_error)
                    and final_error <= OPT_SUCCESS_TOL
            )
    )

    feasible = constr_violation <= CONSTRAINT_TOL

    out.success = bool(converged and feasible)
    if legacy_scale is not None:  # the flag of KinOpt 0.11.0, only to select the same start
        out.legacy_success = bool(np.isfinite(out.fun) and feasible and final_error <= OPT_SUCCESS_TOL * legacy_scale)
    out.status = 0 if out.success else 1

    out.message = (
        f"JAXopt {type(result).__name__} completed; "
        f"success={out.success}; "
        f"converged={converged}; "
        f"feasible={feasible}; "
        f"final_error={final_error:.6g}" if np.isfinite(final_error)
        else f"JAXopt {type(result).__name__} completed; final_error unavailable"
    )

    out.nit = nit
    out.nfev = max(nit + 1, 1)
    out.constr_violation = constr_violation
    out.maxcv = constr_violation
    out.jaxopt_state = state
    return out, out.x


@dataclass
class StartOutcome:
    """Outcome of one start of the multistart optimization.

    Attributes:
        start_id: Index of the start.
        seed: Seed used to sample the starting point.
        result: Result object returned by ``run_optimization``.
        optimized_params: Solution vector.
        fun: Objective value at the solution.
        success: Success flag of the result.
        constr_violation: Constraint violation of the result (sum of squared residuals).
        runtime_s: Wall-clock time of the optimization in seconds.
        max_residual: Largest constraint residual or bound violation.
        kkt_stationarity: Relative KKT stationarity residual (NaN if not evaluated).
        kkt_passed: The KKT conditions pass (``kinopt.optimality.kkt_diagnostics``).
        accepted: ``success``, ``max_residual <= ACCEPT_RESIDUAL`` and ``kkt_passed``.
        legacy_success, legacy_accepted: Only with ``loss_version = 1``: the flags of KinOpt 0.11.0, which select the
            start then (None otherwise).
    """
    start_id: int
    seed: int
    result: object
    optimized_params: np.ndarray
    fun: float
    success: bool
    constr_violation: float
    runtime_s: float
    max_residual: float = float("nan")
    kkt_stationarity: float = float("nan")
    kkt_passed: bool = False
    accepted: bool = False
    legacy_success: bool | None = None
    legacy_accepted: bool | None = None


def _get_attr(x, name, default=None):
    """Return attribute ``name`` of ``x``, or the dict item ``x[name]``, or ``default``.

    Args:
        x (object): Object or dict.
        name (str): Attribute or key name.
        default (object): Value returned when neither exists.

    Returns:
        object: The attribute or item value, or ``default``.
    """
    if hasattr(x, name):
        return getattr(x, name)
    if isinstance(x, dict) and name in x:
        return x[name]
    return default


def _extract_fun(result):
    """Return the objective value of a result (``fun``, else ``fval``, else ``inf``).

    Args:
        result (object): Optimizer result object or dict.

    Returns:
        float: Objective value.
    """
    fun = _get_attr(result, "fun", None)
    if fun is None:
        fun = _get_attr(result, "fval", np.inf)
    return float(fun)


def _extract_success(result):
    """Return the success flag of a result; ``False`` if it has none.

    Args:
        result (object): Optimizer result object or dict.

    Returns:
        bool: Success flag.
    """
    s = _get_attr(result, "success", None)
    if s is None:
        return False
    return bool(s)


def _extract_constr_violation(result):
    """Return the constraint violation of a result (``constr_violation``, else ``maxcv``, else 0).

    Args:
        result (object): Optimizer result object or dict.

    Returns:
        float: Constraint violation.
    """
    cv = _get_attr(result, "constr_violation", None)
    if cv is None:
        cv = _get_attr(result, "maxcv", None)
    if cv is None:
        # Unknown violation is reported as 0 (treated as feasible).
        return 0.0
    return float(cv)


def _sample_initial(params_initial, bounds, rng, strategy="jitter", jitter_scale=0.15):
    """Sample a starting point within the bounds.

    Strategies:

    - ``"jitter"``: ``params_initial + N(0, jitter_scale) * (ub - lb)``, clipped to the bounds.
    - ``"uniform"``: uniform within the bounds.
    - ``"hybrid"``: uniform with probability 0.25, jitter otherwise.

    Any other strategy name uses jitter.

    Args:
        params_initial (ndarray): Reference parameter vector.
        bounds (list of tuple): One ``(low, high)`` pair per parameter.
        rng (numpy.random.Generator): Random generator.
        strategy (str): Sampling strategy (see above).
        jitter_scale (float): Standard deviation of the jitter as a fraction of each bound's span.

    Returns:
        ndarray: The starting point.
    """
    p0 = np.asarray(params_initial, dtype=float).copy()

    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)

    if strategy == "uniform":
        p = rng.uniform(lb, ub)
        return p

    if strategy == "hybrid":
        if rng.random() < 0.25:
            return rng.uniform(lb, ub)

    # Additive jitter scaled by the bound span (works for parameters at 0, unlike multiplicative jitter)
    span = (ub - lb)
    noise = rng.normal(loc=0.0, scale=jitter_scale, size=p0.shape)
    p = p0 + noise * span
    p = np.clip(p, lb, ub)
    return p


def _run_one_start(start_id, seed, obj_fun, params_initial, opt_method, bounds, constraints,
                   init_strategy="hybrid", jitter_scale=0.15, stiff=False, legacy_scale=None):
    """Sample a starting point and run one optimization from it.

    Args:
        start_id (int): Index of the start.
        seed (int): Seed of the generator used by ``_sample_initial``.
        obj_fun (callable): Objective function of the parameter vector.
        params_initial (ndarray): Reference parameter vector for the sampling.
        opt_method (str): Method name passed to ``run_optimization``.
        bounds (list of tuple): One ``(low, high)`` pair per parameter.
        constraints (list): SciPy-style constraint dicts.
        init_strategy (str): Sampling strategy (``"jitter"``, ``"uniform"`` or ``"hybrid"``).
        jitter_scale (float): Jitter standard deviation as a fraction of each bound's span.
        stiff (bool), legacy_scale (float | None): As for ``run_optimization``.

    Returns:
        StartOutcome: Result, solution, objective, success, violation and runtime of the start.
    """
    rng = np.random.default_rng(seed)
    p0 = _sample_initial(params_initial, bounds, rng, strategy=init_strategy, jitter_scale=jitter_scale)

    t0 = time.time()
    result, optimized_params = run_optimization(obj_fun, p0, opt_method, bounds, constraints, stiff, legacy_scale)
    runtime_s = time.time() - t0

    fun = _extract_fun(result)
    success = _extract_success(result)
    cv = _extract_constr_violation(result)

    max_residual = float(_get_attr(result, "maxcv", np.nan))
    kkt_stationarity = float(_get_attr(result, "kkt_stationarity", np.nan))
    kkt_passed = bool(_get_attr(result, "kkt_passed", False))
    accepted = bool(success and max_residual <= ACCEPT_RESIDUAL and kkt_passed)

    logger.info(f"[Start {start_id}] fun={fun:.6g} cv={cv:.3g} success={success} kkt_stationarity="
                f"{kkt_stationarity:.2g} kkt={'pass' if kkt_passed else 'fail'} accepted={accepted} "
                f"runtime={runtime_s:.2f}s")

    return StartOutcome(
        start_id=start_id,
        seed=seed,
        result=result,
        optimized_params=np.asarray(optimized_params, dtype=float),
        fun=fun,
        success=success,
        constr_violation=cv,
        runtime_s=runtime_s,
        max_residual=max_residual,
        kkt_stationarity=kkt_stationarity,
        kkt_passed=kkt_passed,
        accepted=accepted,
        legacy_success=None if legacy_scale is None else bool(_get_attr(result, "legacy_success", success)),
        legacy_accepted=None if legacy_scale is None else bool(_get_attr(result, "legacy_accepted", False)),
    )


def select_start(outcomes, prefer_feasible=True, logger=None):
    """Select the start whose solution is reported.

    The accepted starts (converged, constraint residuals at most ``ACCEPT_RESIDUAL``, KKT conditions passed) come
    first: the one with the lowest objective (then the lowest start id) is selected. If no start is accepted, a
    warning is logged and the earlier rule applies: with ``prefer_feasible`` (feasible means
    ``constr_violation <= CONSTRAINT_TOL``), feasible before infeasible, successful before unsuccessful, then the
    lowest objective (feasible) or the smallest violation (infeasible), then the runtime; without it, the lowest
    objective, then success, violation and runtime.

    Args:
        outcomes (list of StartOutcome): Every start.
        prefer_feasible (bool): Rank feasible starts first in the fallback rule.
        logger (logging.Logger | None): Receives the warning when no start is accepted.

    Returns:
        StartOutcome: The selected start.
    """
    accepted = [o for o in outcomes if (o.accepted if o.legacy_accepted is None else o.legacy_accepted)]
    if accepted:
        return min(accepted, key=lambda o: (o.fun, o.start_id))
    if logger:
        logger.warning(f"No start passed the acceptance rule (converged, residuals <= {ACCEPT_RESIDUAL:g}, KKT "
                       "conditions passed); selecting by the objective among the feasible starts.")

    def key(o: StartOutcome):
        feasible = (o.constr_violation <= CONSTRAINT_TOL)
        success = o.success if o.legacy_success is None else o.legacy_success
        if prefer_feasible:
            # Among feasible starts the objective decides; violation only orders infeasible starts
            return (
                0 if feasible else 1,  # feasible first
                0 if success else 1,  # converged/successful first
                o.fun if feasible else o.constr_violation,
                o.constr_violation if feasible else o.fun,
                o.runtime_s  # then runtime
            )
        return (o.fun, 0 if success else 1, o.constr_violation, o.runtime_s)

    return min(outcomes, key=key)


def multistart_run_optimization(obj_fun, params_initial, opt_method, bounds, constraints,
                                n_starts=24, n_jobs=-1, base_seed=1234,
                                init_strategy="hybrid", jitter_scale=0.15, prefer_feasible=True,
                                logger=None, progress=None, stiff=False, legacy_scale=None):
    """Run several optimization starts in parallel and select the best one.

    Start ``i`` uses seed ``base_seed + i`` to sample its starting point from ``params_initial``
    (``_sample_initial``), so every start, including the first, is a perturbed or random point.
    Starts run with joblib (``loky`` backend).

    The selected start is the accepted start with the lowest objective (``select_start``): converged, every
    constraint residual at most ``ACCEPT_RESIDUAL`` and the KKT conditions passed. If no start is accepted, a
    warning is logged and the feasible start with the lowest objective is selected (see ``select_start``).

    Args:
        obj_fun (callable): Objective function of the parameter vector.
        params_initial (ndarray): Reference parameter vector for the start sampling.
        opt_method (str): Method name passed to ``run_optimization``.
        bounds (list of tuple): One ``(low, high)`` pair per parameter.
        constraints (list): SciPy-style constraint dicts.
        n_starts (int): Number of starts.
        n_jobs (int): Number of parallel jobs; -1 uses all cores.
        base_seed (int): Seed of the first start.
        init_strategy (str): Sampling strategy: ``"jitter"``, ``"uniform"`` or ``"hybrid"``.
        jitter_scale (float): Jitter standard deviation as a fraction of each bound's span.
        prefer_feasible (bool): Rank feasible starts first in the fallback rule (see ``select_start``).
        logger (logging.Logger): Logger for the multistart summary lines; ``None`` disables them.
        progress (callable | None): Called as ``progress(done, total, outcome)`` each time a start finishes.

    Returns:
        tuple: ``(best_result, best_params, outcomes)``: the result object and solution of the selected
        start, and the ``StartOutcome`` of every start in start order.
    """
    seeds = [base_seed + i for i in range(n_starts)]

    if logger:
        logger.info(f"[Multistart] n_starts={n_starts}, n_jobs={n_jobs}, strategy={init_strategy}")

    outcomes = []
    # Results arrive as the starts finish (for progress reporting); they are put back in start order before
    # ranking, so the selection does not depend on completion order.
    for outcome in Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(
        delayed(_run_one_start)(
            i, seeds[i], obj_fun, params_initial, opt_method, bounds, constraints,
            init_strategy, jitter_scale, stiff, legacy_scale
        )
        for i in range(n_starts)
    ):
        outcomes.append(outcome)
        if progress is not None:
            progress(len(outcomes), n_starts, outcome)
    outcomes.sort(key=lambda o: o.start_id)
    best = select_start(outcomes, prefer_feasible=prefer_feasible, logger=logger)
    if logger:
        n_acc = sum(o.accepted for o in outcomes)
        logger.info(
            f"[Multistart] Best start={best.start_id} seed={best.seed} "
            f"fun={best.fun:.6g} cv={best.constr_violation:.3g} success={best.success} "
            f"kkt={'pass' if best.kkt_passed else 'fail'} accepted={best.accepted} "
            f"({n_acc} of {len(outcomes)} starts accepted) runtime={best.runtime_s:.2f}s"
        )

    return best.result, best.optimized_params, outcomes
