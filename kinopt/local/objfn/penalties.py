"""Optional penalties of the objective (issue #22, step 4): towards uniform α, towards uniform β, on the time derivative.

Each is off unless its strength is set, and none has a default strength. With all three off the objective is the loss
alone, as before. Terms, with ``s`` the scale of ``penalty_scale``:

- uniform α (``alpha_uniform_strength`` λ_α): ``λ_α s Σ (α_ij − 1/|N(i)|)² / n_sites``. Where a ptmlink prior gives
  α a value, the prior's penalty applies to it instead.
- uniform β (``beta_uniform_strength`` λ_β): ``λ_β s Σ (β_kj − 1/|S(k)|)² / n``, over the kinases with several series
  (n of them); a kinase with one series has β = 1 by its constraint.
- time derivative (``derivative_strength`` λ_d): ``λ_d s mean((Ṗ − P̂̇)²) / v``, the slopes taken between successive
  time points with time as a fraction of the time span (so λ_d has no unit), and ``v`` the mean over the sites of the
  variance of their observed slopes.

With the ``base`` loss and the ``weighted`` loss (version 2) every term changes with the size of the changes in the
data as the loss does, so the same strength gives the same weights whatever that size is. ``softl1``, ``cauchy`` and
``arctan`` follow the squared error only while the residuals are small. The prior on α (``alpha_prior_penalty``) is
not scaled, as before.
"""
import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

#: The settings of the penalties, as named in RunConfig, config.toml and the study's kinopt.toml.
PENALTY_SETTINGS = ("alpha_uniform_strength", "beta_uniform_strength", "derivative_strength")
#: Summary-sheet label of each term.
SUMMARY_LABELS = {"alpha_uniform": "Uniform alpha penalty (in the objective)",
                  "beta_uniform": "Uniform beta penalty (in the objective)",
                  "derivative": "Derivative penalty (in the objective)"}
#: At or below this mean variance of the observed slopes the derivative term is not defined.
MIN_SLOPE_VARIANCE = 1e-12


def check_strength(name, value):
    """Return ``value`` as a float, or None; raise ValueError unless it is None or a finite number above 0."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a number above 0 (leave it out for no penalty), got {value!r}")
    return float(value)


def penalty_scale(P, loss_type):
    """Scale ``s`` of the penalties: 1 for the ``weighted`` loss, which is relative already; otherwise the mean over the
    sites of the variance over time of the observed series (TFOpt's ``penalty_scale``)."""
    if loss_type == "weighted":
        return 1.0
    return float(np.mean(np.var(np.asarray(P, dtype=np.float64), axis=1)))


@dataclass(frozen=True)
class Penalties:
    """The penalties of one fit, with every index and constant fixed before the fit (picklable for the workers)."""
    scale: float
    loss_type: str
    alpha_strength: float | None = None
    alpha_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    alpha_target: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_sites: int = 1
    beta_strength: float | None = None
    beta_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    beta_target: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_kinases: int = 0
    derivative_strength: float | None = None
    dtau: np.ndarray = field(default_factory=lambda: np.zeros(0))
    observed_slopes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    slope_variance: float = 1.0

    @property
    def needs_prediction(self) -> bool:
        """Whether ``terms`` needs the predicted series (the derivative term)."""
        return self.derivative_strength is not None

    def terms(self, params, pred=None) -> dict:
        """Return ``{name: value}`` of the terms that are on (JAX scalars); ``pred`` is the prediction, (sites, times)."""
        x = jnp.asarray(params, dtype=jnp.float64)
        out = {}
        if self.alpha_strength is not None:
            d = x[self.alpha_idx] - jnp.asarray(self.alpha_target)
            out["alpha_uniform"] = self.alpha_strength * self.scale * jnp.sum(d * d) / self.n_sites
        if self.beta_strength is not None:  # 0 if no kinase has several series (the fit warns)
            d = x[self.beta_idx] - jnp.asarray(self.beta_target)
            out["beta_uniform"] = self.beta_strength * self.scale * jnp.sum(d * d) / max(self.n_kinases, 1)
        if self.derivative_strength is not None:
            pred = jnp.asarray(pred, dtype=jnp.float64)
            slopes = (pred[:, 1:] - pred[:, :-1]) / jnp.asarray(self.dtau)[None, :]
            d = jnp.asarray(self.observed_slopes) - slopes
            out["derivative"] = self.derivative_strength * self.scale * jnp.mean(d * d) / self.slope_variance
        return out

    def total(self, params, pred=None):
        """Sum of the terms that are on."""
        return sum(self.terms(params, pred).values(), jnp.asarray(0.0, dtype=jnp.float64))

    def record(self) -> dict:
        """The record of the penalties for run_config.json and the bundle's loss record."""
        out = {"scale": self.scale,
               "scale_rule": "1 for the weighted loss; otherwise the mean over the sites of the variance over time of "
                             "the observed series",
               "alpha_uniform": None, "beta_uniform": None, "derivative": None}
        if self.alpha_strength is not None:
            out["alpha_uniform"] = {"strength": self.alpha_strength, "values": int(len(self.alpha_idx)),
                                    "formula": "strength * scale * sum((alpha - 1/|N(i)|)^2) / n_sites",
                                    "n_sites": self.n_sites}
        if self.beta_strength is not None:
            out["beta_uniform"] = {"strength": self.beta_strength, "kinases": self.n_kinases,
                                   "formula": "strength * scale * sum((beta - 1/|S(k)|)^2) / kinases, over the "
                                              "kinases with several series"}
        if self.derivative_strength is not None:
            out["derivative"] = {"strength": self.derivative_strength, "slope_variance": self.slope_variance,
                                 "formula": "strength * scale * mean((observed slope - predicted slope)^2) / "
                                            "slope_variance; slopes between successive times, time as a fraction "
                                            "of the time span"}
        return out


def build_penalties(alpha_uniform_strength, beta_uniform_strength, derivative_strength, *, P, time_points, loss_type,
                    gene_alpha_starts, gene_kinase_counts, kinase_beta_starts, kinase_beta_counts, total_alpha,
                    alpha_prior_mean=None):
    """Return the ``Penalties`` of a fit, or None if no strength is set.

    Args:
        alpha_uniform_strength, beta_uniform_strength, derivative_strength (float | None): The strengths; None is off.
        P (ndarray): Observed site series, (n_sites, n_times).
        time_points (array): The times of P's columns (any unit).
        loss_type (str): The fitted loss (sets the scale).
        gene_alpha_starts, gene_kinase_counts (array of int): First α index and number of kinases of each site.
        kinase_beta_starts, kinase_beta_counts (array of int): First β offset and number of series of each kinase.
        total_alpha (int): Number of α values; β values start at this index.
        alpha_prior_mean (ndarray | None): The ptmlink prior's mean per α (NaN: none); its values win.

    Raises:
        ValueError: A strength is not a number above 0, or the times do not match P.
        InputError: The derivative term is asked for, but the observed slopes do not change.
    """
    strengths = [check_strength(n, v) for n, v in zip(PENALTY_SETTINGS, (alpha_uniform_strength, beta_uniform_strength,
                                                                          derivative_strength))]
    if all(s is None for s in strengths):
        return None
    a_strength, b_strength, d_strength = strengths
    P = np.asarray(P, dtype=np.float64)
    out = {"scale": penalty_scale(P, loss_type), "loss_type": loss_type, "n_sites": int(P.shape[0])}
    if a_strength is not None:
        idx, target = [], []
        for start, count in zip(np.asarray(gene_alpha_starts, int), np.asarray(gene_kinase_counts, int)):
            idx += range(start, start + count)
            target += [1.0 / count] * count
        idx, target = np.asarray(idx, dtype=np.int64), np.asarray(target, dtype=np.float64)
        if alpha_prior_mean is not None:
            free = ~np.isfinite(np.asarray(alpha_prior_mean, dtype=np.float64)[idx])
            idx, target = idx[free], target[free]
        out.update(alpha_strength=a_strength, alpha_idx=idx, alpha_target=target)
    if b_strength is not None:
        idx, target, n = [], [], 0
        for start, count in zip(np.asarray(kinase_beta_starts, int), np.asarray(kinase_beta_counts, int)):
            if count > 1:
                idx += range(int(total_alpha) + start, int(total_alpha) + start + count)
                target += [1.0 / count] * count
                n += 1
        out.update(beta_strength=b_strength, beta_idx=np.asarray(idx, dtype=np.int64),
                   beta_target=np.asarray(target, dtype=np.float64), n_kinases=n)
    if d_strength is not None:
        from kinopt.inputs import InputError
        t = np.asarray(time_points, dtype=np.float64)
        if t.shape != (P.shape[1],):
            raise ValueError(f"{len(t)} time points for {P.shape[1]} columns of observed data")
        dtau = np.diff((t - t[0]) / (t[-1] - t[0]))
        slopes = np.diff(P, axis=1) / dtau[None, :]
        variance = float(np.mean(np.var(slopes, axis=1))) if slopes.shape[1] else 0.0
        if not variance > MIN_SLOPE_VARIANCE:
            raise InputError("derivative_strength needs observed slopes that change over time (at least three time "
                             "points, and sites that do not change at a constant rate)")
        out.update(derivative_strength=d_strength, dtau=dtau, observed_slopes=slopes, slope_variance=variance)
    return Penalties(**out)
