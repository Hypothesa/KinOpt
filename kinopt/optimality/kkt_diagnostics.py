"""KKT diagnostics for KinOpt's constrained fit: Lagrange multipliers and the four KKT residuals.

KinOpt solves ``min f(x)`` subject to linear equality constraints ``A x = b`` (Σα = 1 per site, Σβ = 1 per kinase)
and bounds ``l <= x <= u``. At a KKT point there are multipliers λ (free sign) and μ_l, μ_u >= 0 with

- stationarity: ``∇f(x) + Aᵀλ - μ_l + μ_u = 0``;
- primal feasibility: ``A x = b`` and ``l <= x <= u``;
- dual feasibility: ``μ_l >= 0`` and ``μ_u >= 0``;
- complementary slackness: ``μ_l · (x - l) = 0`` and ``μ_u · (u - x) = 0``.

λ comes from the solver when it reports equality multipliers (SciPy SLSQP's ``result.multipliers``, whose sign
convention is the opposite of the one above); otherwise λ is estimated. The bound multipliers are always estimated:
by least squares on the active bounds with μ >= 0 (``scipy.optimize.lsq_linear``, method BVLS). Each residual is
compared with a tolerance and gets a pass/fail verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

#: Default tolerances. Stationarity is relative to max(1, ||∇f||_inf).
DEFAULT_TOLERANCES = {
    "stationarity": 1e-5,
    "primal feasibility": 1e-10,
    "dual feasibility": 1e-10,
    "complementary slackness": 1e-8,
}


@dataclass
class KKTReport:
    """Result of `kkt_diagnostics`.

    Attributes:
        conditions (DataFrame): One row per condition: 'condition', 'residual', 'tolerance', 'passed'.
        multipliers (DataFrame): One row per multiplier: 'kind' ('equality', 'lower', 'upper'), 'index' (row of
            ``A`` or parameter index), 'label', 'value'.
        source (str): 'solver' if λ came from the solver, 'estimated' otherwise.
        passed (bool): True if every condition passed.
        details (dict): Further numbers: gradient norm, active-bound counts, active-set tolerance.
    """

    conditions: pd.DataFrame
    multipliers: pd.DataFrame
    source: str
    passed: bool
    details: dict = field(default_factory=dict)


def kkt_diagnostics(grad, x, A, b, lower, upper, solver_multipliers=None, tolerances=None, active_tol=1e-10,
                    eq_labels=None, param_labels=None):
    """Compute KKT multipliers and residuals at a point.

    Args:
        grad (array): Gradient of the objective at ``x``, shape (n,).
        x (array): Point to check, shape (n,).
        A (array): Equality constraint matrix, shape (m, n).
        b (array): Equality right-hand side, shape (m,).
        lower (array): Lower bounds, shape (n,).
        upper (array): Upper bounds, shape (n,).
        solver_multipliers (array | None): Equality multipliers reported by SciPy SLSQP (``result.multipliers``,
            shape (m,), sign convention ∇f = Σ m_i ∇h_i + bound terms). If None, λ is estimated.
        tolerances (dict | None): Overrides of `DEFAULT_TOLERANCES`.
        active_tol (float): A bound is active when ``x - l <= active_tol`` (or ``u - x <= active_tol``).
        eq_labels (list[str] | None): Labels of the equality constraints (rows of ``A``).
        param_labels (list[str] | None): Labels of the parameters.

    Returns:
        KKTReport: Conditions with verdicts, multipliers and details.
    """
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    g = np.asarray(grad, dtype=float)
    x = np.asarray(x, dtype=float)
    A = np.atleast_2d(np.asarray(A, dtype=float))
    b = np.asarray(b, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    m, n = A.shape

    act_l = np.flatnonzero(x - lower <= active_tol)
    act_u = np.flatnonzero(upper - x <= active_tol)
    E_l = np.zeros((n, act_l.size))
    E_l[act_l, np.arange(act_l.size)] = 1.0
    E_u = np.zeros((n, act_u.size))
    E_u[act_u, np.arange(act_u.size)] = 1.0

    if solver_multipliers is not None:
        source = "solver"
        lam = -np.asarray(solver_multipliers, dtype=float).reshape(m)
        # Bound multipliers from the remaining stationarity residual, mu >= 0.
        M = np.hstack([-E_l, E_u])
        rhs = -(g + A.T @ lam)
        mu = lsq_linear(M, rhs, bounds=(0.0, np.inf), method="bvls").x if M.shape[1] else np.zeros(0)
    else:
        source = "estimated"
        M = np.hstack([A.T, -E_l, E_u])
        lo = np.r_[np.full(m, -np.inf), np.zeros(act_l.size + act_u.size)]
        # BVLS (active set, exact for small dense problems): the system is often rank-deficient (a site with one
        # kinase has alpha = 1, where its sum-to-one row and its upper bound coincide), and the default iterative
        # solver did not finish or returned inexact multipliers on such systems.
        z = lsq_linear(M, -g, bounds=(lo, np.full(M.shape[1], np.inf)), method="bvls").x
        lam, mu = z[:m], z[m:]
    mu_l = np.zeros(n)
    mu_u = np.zeros(n)
    mu_l[act_l] = mu[:act_l.size]
    mu_u[act_u] = mu[act_l.size:]

    gnorm = float(np.max(np.abs(g))) if g.size else 0.0
    stat = float(np.max(np.abs(g + A.T @ lam - mu_l + mu_u))) / max(1.0, gnorm) if n else 0.0
    primal = float(max(np.max(np.abs(A @ x - b), initial=0.0), np.max(lower - x, initial=0.0),
                       np.max(x - upper, initial=0.0), 0.0))
    dual = float(max(-np.min(mu_l, initial=0.0), -np.min(mu_u, initial=0.0), 0.0)) + 0.0  # + 0.0: no -0.0
    comp = float(max(np.max(np.abs(mu_l * (x - lower)), initial=0.0), np.max(np.abs(mu_u * (upper - x)),
                                                                            initial=0.0)))
    rows = [("stationarity", stat), ("primal feasibility", primal), ("dual feasibility", dual),
            ("complementary slackness", comp)]
    conditions = pd.DataFrame([{"condition": c, "residual": r, "tolerance": tol[c], "passed": bool(r <= tol[c])}
                               for c, r in rows])

    eq_labels = list(eq_labels) if eq_labels is not None else [f"constraint {i}" for i in range(m)]
    param_labels = list(param_labels) if param_labels is not None else [f"x{i}" for i in range(n)]
    mult = [{"kind": "equality", "index": i, "label": eq_labels[i], "value": float(lam[i])} for i in range(m)]
    mult += [{"kind": "lower", "index": int(i), "label": param_labels[i], "value": float(mu_l[i])} for i in act_l]
    mult += [{"kind": "upper", "index": int(i), "label": param_labels[i], "value": float(mu_u[i])} for i in act_u]
    multipliers = pd.DataFrame(mult, columns=["kind", "index", "label", "value"])
    details = {"gradient_inf_norm": gnorm, "active_lower": int(act_l.size), "active_upper": int(act_u.size),
               "active_tol": active_tol}
    return KKTReport(conditions, multipliers, source, bool(conditions["passed"].all()), details)


def kkt_verdict(grad, x, A, b, lower, upper, solver_multipliers=None, scale=1.0, **labels):
    """`kkt_diagnostics` with the solver's multipliers and, if they do not pass, with estimated ones.

    A point is a KKT point if any multipliers satisfy the conditions. SLSQP reports those of its last step, which are
    slightly off when the loss has large weights, so a failure with them alone does not reject the point.

    Args:
        grad, x, A, b, lower, upper, solver_multipliers: As for `kkt_diagnostics`.
        scale (float): Factor on the gradient and the multipliers: the conditions are those of ``scale`` times the
            objective (used for version 1 of the ``weighted`` loss, see KNOWN_ISSUES.md, KO1).
        **labels: ``eq_labels`` and ``param_labels``.

    Returns:
        KKTReport: The report with the solver's multipliers, or the one with estimated multipliers if only that passes.
    """
    g = np.asarray(grad, dtype=float) * scale
    solver = None if solver_multipliers is None else np.asarray(solver_multipliers, dtype=float) * scale
    report = kkt_diagnostics(g, x, A, b, lower, upper, solver_multipliers=solver, **labels)
    if report.passed or solver is None:
        return report
    estimated = kkt_diagnostics(g, x, A, b, lower, upper, **labels)
    return estimated if estimated.passed else report


def constraint_matrix(constraints, n_params):
    """Build ``A`` and ``b`` of KinOpt's sum-to-one constraints from ``SumToOne`` constraint dicts.

    Args:
        constraints (list): Constraint dicts whose ``fun`` is a ``SumToOne`` (``start``, ``count``).
        n_params (int): Length of the parameter vector.

    Returns:
        tuple: ``(A, b)`` with ``A`` of shape (m, n_params) and ``b`` all ones.
    """
    A = np.zeros((len(constraints), n_params))
    for i, c in enumerate(constraints):
        f = c["fun"]
        A[i, f.start:f.start + f.count] = 1.0
    return A, np.ones(len(constraints))
