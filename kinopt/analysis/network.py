"""Network readouts of a fitted KinOpt model: kinase activities, contributions, knockouts and summaries.

Calculations ported from KinOpt 0.10's Streamlit app ``app/kinopt.py`` (``compute_all``, ``build_ko_heatmap_matrix``,
``build_alpha_network``, ``build_egfr_control_dag`` and the ``fig_*`` helpers) and its script
``kinopt_network_readout.py`` (both removed in 0.11.0). Drawing code is not ported; every function returns a tidy
``pandas.DataFrame`` (snake_case columns) that carries the data of one table or figure
(see ``kinopt/analysis/FIGURES.md``).

Model (as fitted by ``kinopt.local``), for target site ``i = (protein, psite)`` with kinases ``k``::

    a_k(t)        = sum_j beta_kj * X_kj(t)          # kinase activity ("latent" A_j(t) in the sources)
    c_ik(t)       = alpha_ik * a_k(t)                 # contribution of kinase k to site i
    prediction(t) = transform(sum_k c_ik(t))          # kinopt.local uses transform = clip at 0

``X_kj`` are the input1 rows of kinase ``k``: its protein row (empty/NaN ``Psite``) and its phosphosite
rows. Pass the same (scaled) input1 table that the fit used.

With a fitted baseline share ``b_i`` (column ``Baseline Share`` of ``alpha``; KinOpt's setting ``baseline_share``) the
model is ``transform(b_i + (1 - b_i) * sum_k c_ik(t))``, and a contribution is ``(1 - b_i) * alpha_ik * a_k(t)``. The
baseline is never a kinase: dominance and shares are among the kinases only, and a knockout leaves it in place.

Inputs:

- ``alpha``: "Alpha Values" sheet, columns ``Gene`` (or ``GeneID``/``Protein``), ``Psite``, ``Kinase``,
  ``Alpha``.
- ``beta``: "Beta Values" sheet, columns ``Kinase``, ``Psite`` (NaN = protein row), ``Beta``.
- ``series``: input1 table, columns ``GeneID`` (or ``Gene``/``Protein``/``Kinase``), ``Psite``, time columns
  (named by the time in minutes).
- ``observed``: optional "Observed" sheet (``GeneID``, ``Psite``, time columns).

Conventions shared with the sources:

- AUC is the trapezoidal integral over *normalized* time ``t / (max(t) + 1e-12)`` (both sources); pass
  ``normalize_time=False`` for minutes.
- "abs" magnitudes are ``AUC(|y|)`` and ``max(|y|)``.

Missing values are NaN, never 0: a kinase without Beta rows (or without any input1 series) has NaN
activity and NaN contributions. The sources used zeros there. Sums over kinases ignore missing
contributions, which gives the same numbers as the sources' zeros, except that a site whose kinases are
all missing is NaN instead of 0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from kinopt.local.utils.timecols import time_columns

EPS = 1e-12
"""Small constant of both sources (time normalization, shares, renormalisation)."""

TRANSFORMS = ("clip", "none", "softplus")

_PROTEIN_ALPHA = ["Gene", "GeneID", "Protein"]
_PROTEIN_SERIES = ["GeneID", "Gene", "Protein", "Kinase", "mRNA"]
_PSITE = ["Psite", "PSite", "Position", "Site"]


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------

def _find_col(df: pd.DataFrame, candidates: list[str]) -> str:
    cols = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    raise KeyError(f"Could not find any of {candidates} in columns={list(df.columns)}")


def _norm_id(x) -> str:
    """Normalize an identifier; NaN/None/'nan'/'none'/'' all become '' (the protein row of a kinase)."""
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    s = str(x).strip()
    if s.lower() in {"nan", "none"}:
        return ""
    return s


def _out_id(s: str):
    """Identifier for output: '' (missing) becomes NaN."""
    return np.nan if s == "" else s


def _time_cols(n: int, time_cols: list[str] | None, table: pd.DataFrame | None = None) -> list[str]:
    cols = list(time_cols) if time_cols is not None else [] if table is None else time_columns(table.columns, what="series")
    if len(cols) != n:
        raise ValueError(f"time_cols ({len(cols)}) and time_points ({n}) differ in length")
    return cols


def _time_axis(time_points, normalize_time: bool) -> np.ndarray:
    t = np.asarray(time_points, dtype=np.float64)
    return t / (t.max() + EPS) if normalize_time else t


def auc(values, time_points, *, normalize_time: bool = True) -> float:
    """Trapezoidal area under a curve, as ``_auc`` of both sources.

    Args:
        values (array-like): Curve values, one per time point.
        time_points (array-like): Time points (minutes).
        normalize_time (bool): Integrate over ``t / (max(t) + 1e-12)`` (sources' default) instead of minutes.

    Returns:
        float: The area (NaN if any value is NaN).
    """
    return float(trapezoid(np.asarray(values, dtype=np.float64), _time_axis(time_points, normalize_time)))


def apply_transform(values, transform: str = "none") -> np.ndarray:
    """Apply the output transform of the model to a summed signal.

    Args:
        values (array-like): Unclipped sum of contributions.
        transform (str): ``"none"`` (default, the default of ``kinopt.local`` from 0.11.0), ``"clip"``
            (``max(0, x)``, its default up to 0.10.0), or ``"softplus"`` (``log1p(exp(x))``, computed stably as
            ``logaddexp(0, x)``).

    Returns:
        numpy.ndarray: Transformed values (NaN stays NaN).

    Raises:
        ValueError: Unknown ``transform``.
    """
    x = np.asarray(values, dtype=np.float64)
    if transform == "clip":
        return np.where(np.isnan(x), np.nan, np.maximum(x, 0.0))
    if transform == "none":
        return x.copy()
    if transform == "softplus":
        return np.logaddexp(0.0, x)
    raise ValueError(f"Unknown transform {transform!r}; expected one of {TRANSFORMS}")


def _windows(n_t: int, n_early: int, n_late: int) -> dict[str, np.ndarray]:
    # app/kinopt.py::_windows (the script's version is the same with n_early = n_late = 4 and no clamping)
    n_early = max(1, min(n_early, n_t))
    n_late = max(1, min(n_late, n_t))
    early = np.arange(0, min(n_early, n_t))
    late = np.arange(max(0, n_t - n_late), n_t)
    mid = np.setdiff1d(np.arange(n_t), np.union1d(early, late))
    if len(mid) == 0:
        mid = np.arange(n_t)
    return {"early": early, "mid": mid, "late": late}


def time_windows(time_points, *, n_early: int = 4, n_late: int = 4) -> pd.DataFrame:
    """Early / mid / late windows used for dominance, by time index.

    Early = first ``n_early`` points, late = last ``n_late`` points, mid = the rest; if nothing is left,
    mid = all points. Both counts are clamped to ``[1, n_time]`` (app; the script fixed both to 4). Early
    and late overlap when ``n_early + n_late > n_time``.

    Args:
        time_points (array-like): Time points (minutes).
        n_early (int): Number of early points (app default 4).
        n_late (int): Number of late points (app default 4).

    Returns:
        pandas.DataFrame: Columns ``window`` (early/mid/late), ``time_index``, ``time``.
    """
    t = np.asarray(time_points, dtype=np.float64)
    rows = [{"window": w, "time_index": int(i), "time": float(t[i])}
            for w, idx in _windows(len(t), n_early, n_late).items() for i in idx]
    return pd.DataFrame(rows, columns=["window", "time_index", "time"])


def _series_map(df: pd.DataFrame, cols: list[str], candidates: list[str]) -> dict[tuple[str, str], np.ndarray]:
    gene_col = _find_col(df, candidates)
    psite_col = _find_col(df, _PSITE)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing time columns: {missing}")
    values = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    out = {}
    for g, p, y in zip(df[gene_col], df[psite_col], values):
        out[(_norm_id(g), _norm_id(p))] = y  # duplicates: last row wins, as in the sources' dicts
    return out


def _check_bounds(beta_bound) -> tuple[float, float]:
    if np.isscalar(beta_bound):
        b = float(beta_bound)
        return -b, b
    lo, hi = beta_bound
    return float(lo), float(hi)


def _at_bound(beta: float, lo: float, hi: float, tol: float):
    if np.isnan(beta):
        return pd.NA
    return bool(beta <= lo + tol or beta >= hi - tol)


# ----------------------------------------------------------------------------------------------
# Shared model evaluation
# ----------------------------------------------------------------------------------------------

@dataclass
class _Model:
    time: np.ndarray
    t_auc: np.ndarray
    kinases: dict[str, np.ndarray] = field(default_factory=dict)  # kinase -> a_k(t) (NaN if no series)
    site_rows: list[dict] = field(default_factory=list)
    beta_kinases: list[str] = field(default_factory=list)
    targets: dict[tuple[str, str], tuple[list[str], np.ndarray]] = field(default_factory=dict)
    observed: dict[tuple[str, str], np.ndarray] | None = None
    baseline: dict[tuple[str, str], float] = field(default_factory=dict)  # b per target; absent: none was fitted

    def contribution_matrix(self, key) -> tuple[list[str], np.ndarray, np.ndarray]:
        kins, alpha = self.targets[key]
        n_t = len(self.time)
        c = np.full((len(kins), n_t), np.nan)
        for i, k in enumerate(kins):
            a_k = self.kinases.get(k)
            if a_k is not None and not np.isnan(alpha[i]):
                c[i] = alpha[i] * a_k
        if key in self.baseline:
            c *= 1.0 - self.baseline[key]
        return kins, alpha, c


def _missing_row(c: np.ndarray) -> np.ndarray:
    return np.all(np.isnan(c), axis=1)


def _sum_rows(c: np.ndarray) -> np.ndarray:
    """Sum of contributions over kinases; missing rows ignored, all missing -> NaN."""
    if c.shape[0] == 0 or _missing_row(c).all():
        return np.full(c.shape[1], np.nan)
    return np.nansum(c, axis=0)


def _build(beta, series, time_points, *, alpha=None, observed=None,
           fallback_series=None, time_cols=None, normalize_time=True, min_alpha=0.0,
           beta_bound=4.0, bound_tol=1e-9) -> _Model:
    t = np.asarray(time_points, dtype=np.float64)
    cols = _time_cols(len(t), time_cols, next((d for d in (series, fallback_series) if d is not None), None))
    m = _Model(time=t, t_auc=_time_axis(t, normalize_time))
    lo, hi = _check_bounds(beta_bound)

    primary = _series_map(series, cols, _PROTEIN_SERIES) if series is not None else {}
    fallback = _series_map(fallback_series, cols, _PROTEIN_SERIES) if fallback_series is not None else {}
    if observed is not None:
        m.observed = _series_map(observed, cols, _PROTEIN_SERIES)

    if beta is not None:
        kcol, pcol, bcol = _find_col(beta, ["Kinase"]), _find_col(beta, _PSITE), _find_col(beta, ["Beta", "beta"])
        b = pd.DataFrame({"kinase": beta[kcol].map(_norm_id), "psite": beta[pcol].map(_norm_id),
                          "beta": pd.to_numeric(beta[bcol], errors="coerce").astype(np.float64)})
        for kin, grp in b.groupby("kinase", sort=False):
            m.beta_kinases.append(kin)
            act = np.zeros(len(t))
            n_used = 0
            for ksite, bkj in zip(grp["psite"], grp["beta"]):
                y = primary.get((kin, ksite))
                if y is None:
                    y = fallback.get((kin, ksite))  # app: Observed/Estimated first, then input1
                has_ts = y is not None
                if has_ts and not np.isnan(bkj):
                    act = act + bkj * y
                    n_used += 1
                m.site_rows.append({
                    "kinase": kin, "psite": _out_id(ksite), "beta": bkj,
                    "beta_at_bound": _at_bound(bkj, lo, hi, bound_tol), "has_timeseries": has_ts,
                    "site_auc_abs": float(trapezoid(np.abs(y), m.t_auc)) if has_ts else np.nan,
                })
            m.kinases[kin] = act if n_used else np.full(len(t), np.nan)

    if alpha is not None:
        gcol, pcol = _find_col(alpha, _PROTEIN_ALPHA), _find_col(alpha, _PSITE)
        kcol, acol = _find_col(alpha, ["Kinase"]), _find_col(alpha, ["Alpha", "alpha"])
        e = pd.DataFrame({"protein": alpha[gcol].map(_norm_id), "psite": alpha[pcol].map(_norm_id),
                          "kinase": alpha[kcol].map(_norm_id),
                          "alpha": pd.to_numeric(alpha[acol], errors="coerce").astype(np.float64)})
        if "Baseline Share" in alpha:
            m.baseline = {(g, p): float(b) for g, p, b in zip(e["protein"], e["psite"], alpha["Baseline Share"])}
        if min_alpha > 0.0:  # app: "Min |alpha| edge filter", applied before every computation
            e = e[e["alpha"].abs() >= min_alpha]
        for key, grp in e.groupby(["protein", "psite"], sort=False):
            m.targets[key] = (grp["kinase"].tolist(), grp["alpha"].to_numpy(dtype=np.float64))
    return m




# ----------------------------------------------------------------------------------------------
# Kinase level
# ----------------------------------------------------------------------------------------------

def kinase_activity(beta: pd.DataFrame, series: pd.DataFrame, time_points, *,
                    time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None
                    ) -> pd.DataFrame:
    """Kinase activities ``a_k(t) = sum_j beta_kj * X_kj(t)`` ("latent A_j(t)" of the sources).

    Sites whose series is missing (or whose Beta is NaN) are left out of the sum, as in the sources; a kinase
    with no usable site has NaN activity (the sources returned zeros).

    Args:
        beta (pandas.DataFrame): Beta table (``Kinase``, ``Psite``, ``Beta``).
        series (pandas.DataFrame): input1 table (``GeneID``, ``Psite``, time columns).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: Columns ``kinase``, ``time``, ``activity``; one row per kinase and time point,
        kinases in Beta-table order.
    """
    m = _build(beta, series, time_points, fallback_series=fallback_series, time_cols=time_cols)
    rows = [(k, float(tt), float(v)) for k, a in m.kinases.items() for tt, v in zip(m.time, a)]
    return pd.DataFrame(rows, columns=["kinase", "time", "activity"])


def kinase_site_detail(beta: pd.DataFrame, series: pd.DataFrame, time_points, *,
                       time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None,
                       normalize_time: bool = True, beta_bound=4.0, bound_tol: float = 1e-9) -> pd.DataFrame:
    """Per-Beta-site composition of each kinase activity (the app's ``latent_site_detail``).

    ``importance = |beta| * AUC(|X_kj|)`` is the sources' proxy for how much a site drives ``a_k(t)``; it is
    NaN when the site has no series.

    Args:
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        normalize_time (bool): AUC over normalized time (sources) instead of minutes.
        beta_bound (float | tuple[float, float]): Beta bounds; a float ``b`` means ``(-b, b)`` (sources: 4.0).
        bound_tol (float): A Beta is at a bound if ``beta <= lower + tol`` or ``beta >= upper - tol``
            (sources: ``|beta| >= bound - tol`` with tol 1e-9).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: Columns ``kinase``, ``psite`` (NaN for the protein row), ``beta``, ``beta_at_bound``,
        ``has_timeseries``, ``site_auc_abs``, ``importance``, ``importance_share`` (importance over the kinase
        total + 1e-12). Sorted per kinase as the app: sites with series first, then by importance descending.
    """
    m = _build(beta, series, time_points, fallback_series=fallback_series, time_cols=time_cols,
               normalize_time=normalize_time, beta_bound=beta_bound, bound_tol=bound_tol)
    d = pd.DataFrame(m.site_rows, columns=["kinase", "psite", "beta", "beta_at_bound", "has_timeseries",
                                           "site_auc_abs"])
    d["beta_at_bound"] = d["beta_at_bound"].astype("boolean")
    d["importance"] = d["beta"].abs() * d["site_auc_abs"]
    d["importance_share"] = d["importance"] / (d.groupby("kinase")["importance"].transform("sum") + EPS)
    order = {k: i for i, k in enumerate(m.beta_kinases)}
    d["_k"] = d["kinase"].map(order)
    d = d.sort_values(["_k", "has_timeseries", "importance"], ascending=[True, False, False], na_position="last")
    return d.drop(columns="_k").reset_index(drop=True)


def bound_pressure(beta: pd.DataFrame, *, beta_bound=4.0, bound_tol: float = 1e-9) -> pd.DataFrame:
    """Beta values at (or within ``bound_tol`` of) the bounds, per kinase.

    Sources: ``beta_at_bound = |beta| >= beta_bound - bound_tol`` with ``beta_bound = 4.0`` and
    ``bound_tol = 1e-9``; ``frac_beta_at_bound`` is the x axis of the app's "Constraint pressure vs control
    load" figure. NaN Betas are not counted (the sources filled them with 0).

    Args:
        beta (pandas.DataFrame): Beta table (``Kinase``, ``Psite``, ``Beta``).
        beta_bound (float | tuple[float, float]): Bounds; a float ``b`` means ``(-b, b)``.
        bound_tol (float): Tolerance.

    Returns:
        pandas.DataFrame: One row per kinase: ``kinase``, ``n_beta_sites``, ``n_beta_at_bound``,
        ``frac_beta_at_bound`` (over non-NaN Betas), ``n_beta_at_lower``, ``n_beta_at_upper``.
    """
    lo, hi = _check_bounds(beta_bound)
    kcol, bcol = _find_col(beta, ["Kinase"]), _find_col(beta, ["Beta", "beta"])
    d = pd.DataFrame({"kinase": beta[kcol].map(_norm_id),
                      "beta": pd.to_numeric(beta[bcol], errors="coerce").astype(np.float64)})
    valid = d["beta"].notna()
    d["lower"] = valid & (d["beta"] <= lo + bound_tol)
    d["upper"] = valid & (d["beta"] >= hi - bound_tol)
    d["at"] = d["lower"] | d["upper"]
    d["valid"] = valid
    g = d.groupby("kinase", sort=False)
    out = pd.DataFrame({
        "n_beta_sites": g.size(),
        "n_beta_at_bound": g["at"].sum().astype(int),
        "n_valid": g["valid"].sum(),
        "n_beta_at_lower": g["lower"].sum().astype(int),
        "n_beta_at_upper": g["upper"].sum().astype(int),
    }).reset_index()
    out["frac_beta_at_bound"] = np.where(out["n_valid"] > 0, out["n_beta_at_bound"] / out["n_valid"].clip(lower=1),
                                         np.nan)
    return out[["kinase", "n_beta_sites", "n_beta_at_bound", "frac_beta_at_bound", "n_beta_at_lower",
                "n_beta_at_upper"]]


def kinase_activity_summary(beta: pd.DataFrame, series: pd.DataFrame, time_points, *,
                            time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None,
                            normalize_time: bool = True, beta_bound=4.0, bound_tol: float = 1e-9) -> pd.DataFrame:
    """Kinase activity summary (sources' ``kinopt_latent_kinase_activity_summary.csv``).

    Args:
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        normalize_time (bool): AUC over normalized time.
        beta_bound (float | tuple[float, float]): Beta bounds (default ``(-4, 4)``).
        bound_tol (float): Bound tolerance.
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: One row per kinase: ``kinase``, ``n_beta_sites``, ``n_beta_at_bound``,
        ``frac_beta_at_bound``, ``n_sites_missing`` (Beta rows without a series), ``top_kinase_site`` (NaN
        for the protein row or when no site has a series), ``top_kinase_site_share`` (top importance over the
        total + 1e-12), ``latent_auc_abs`` (``AUC(|a_k|)``), ``latent_peak_abs`` (``max |a_k|``). Sorted by
        ``latent_auc_abs`` then ``frac_beta_at_bound``, descending (sources).
    """
    m = _build(beta, series, time_points, fallback_series=fallback_series, time_cols=time_cols,
               normalize_time=normalize_time, beta_bound=beta_bound, bound_tol=bound_tol)
    detail = pd.DataFrame(m.site_rows)
    bp = bound_pressure(beta, beta_bound=beta_bound, bound_tol=bound_tol).set_index("kinase")
    rows = []
    for kin in m.beta_kinases:
        sites = detail[detail["kinase"] == kin]
        ok = sites[sites["has_timeseries"]].copy()
        top_site, top_share = np.nan, np.nan
        if len(ok):
            ok["importance"] = ok["beta"].abs() * ok["site_auc_abs"]
            ok = ok.sort_values("importance", ascending=False, na_position="last")
            top_site = ok.iloc[0]["psite"]
            top_share = float(ok.iloc[0]["importance"] / (ok["importance"].sum() + EPS))
        a = m.kinases[kin]
        rows.append({
            "kinase": kin,
            "n_beta_sites": int(bp.at[kin, "n_beta_sites"]),
            "n_beta_at_bound": int(bp.at[kin, "n_beta_at_bound"]),
            "frac_beta_at_bound": float(bp.at[kin, "frac_beta_at_bound"]),
            "n_sites_missing": int((~sites["has_timeseries"]).sum()),
            "top_kinase_site": top_site,
            "top_kinase_site_share": top_share,
            "latent_auc_abs": float(trapezoid(np.abs(a), m.t_auc)),
            "latent_peak_abs": float(np.max(np.abs(a))) if not np.isnan(a).all() else np.nan,
        })
    cols = ["kinase", "n_beta_sites", "n_beta_at_bound", "frac_beta_at_bound", "n_sites_missing",
            "top_kinase_site", "top_kinase_site_share", "latent_auc_abs", "latent_peak_abs"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["latent_auc_abs", "frac_beta_at_bound"], ascending=[False, False]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Target level
# ----------------------------------------------------------------------------------------------

def contributions(alpha: pd.DataFrame, beta: pd.DataFrame, series: pd.DataFrame, time_points,
                  *, time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None,
                  min_alpha: float = 0.0) -> pd.DataFrame:
    """Contributions ``c_ik(t) = alpha_ik * a_k(t)`` of each kinase to each target site.

    Args:
        alpha (pandas.DataFrame): Alpha table (``Gene``, ``Psite``, ``Kinase``, ``Alpha``).
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        min_alpha (float): Drop edges with ``|alpha| < min_alpha`` first (app's "Min |alpha| edge filter",
            default 0 = keep all; the script has no filter).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: Columns ``protein``, ``psite``, ``kinase``, ``time``, ``contribution``; NaN when the
        kinase has no activity (no Beta rows or no series).
    """
    m = _build(beta, series, time_points, alpha=alpha, fallback_series=fallback_series, time_cols=time_cols,
               min_alpha=min_alpha)
    rows = []
    for key in m.targets:
        kins, _, c = m.contribution_matrix(key)
        for i, k in enumerate(kins):
            rows.extend((key[0], _out_id(key[1]), k, float(tt), float(v)) for tt, v in zip(m.time, c[i]))
    return pd.DataFrame(rows, columns=["protein", "psite", "kinase", "time", "contribution"])


def reconstruction(alpha: pd.DataFrame, beta: pd.DataFrame, series: pd.DataFrame, time_points,
                   *, observed: pd.DataFrame | None = None, transform: str = "none",
                   time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None,
                   min_alpha: float = 0.0) -> pd.DataFrame:
    """Reconstructed target curves ``transform(sum_k c_ik(t))``.

    Pass the run's ``prediction_transform`` to reproduce its Estimated sheet: ``"none"`` (default, the default of
    ``kinopt.local`` from 0.11.0, and the unclipped sum the former app plotted as "Predicted (sum)") or ``"clip"``
    (the default up to 0.10.0).

    Args:
        alpha (pandas.DataFrame): Alpha table.
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        observed (pandas.DataFrame | None): Observed sheet; adds ``value_observed``.
        transform (str): ``"clip"``, ``"none"`` or ``"softplus"`` (see ``apply_transform``).
        min_alpha (float): Edge filter on ``|alpha|`` (app; default 0).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: Columns ``protein``, ``psite``, ``time``, ``value_reconstructed`` and, with
        ``observed``, ``value_observed`` (NaN when the site is not in the observed table).
    """
    m = _build(beta, series, time_points, alpha=alpha, observed=observed, fallback_series=fallback_series,
               time_cols=time_cols, min_alpha=min_alpha)
    rows = []
    for key in m.targets:
        _, _, c = m.contribution_matrix(key)
        y = apply_transform(_sum_rows(c) + m.baseline.get(key, 0.0), transform)
        obs = m.observed.get(key) if m.observed is not None else None
        for j, tt in enumerate(m.time):
            row = {"protein": key[0], "psite": _out_id(key[1]), "time": float(tt), "value_reconstructed": float(y[j])}
            if m.observed is not None:
                row["value_observed"] = float(obs[j]) if obs is not None else np.nan
            rows.append(row)
    cols = ["protein", "psite", "time", "value_reconstructed"] + (["value_observed"] if observed is not None else [])
    return pd.DataFrame(rows, columns=cols)


def _target_stats(m: _Model, n_early: int, n_late: int, transform: str) -> list[dict]:
    windows = _windows(len(m.time), n_early, n_late)
    out = []
    for key in m.targets:
        kins, _, c = m.contribution_matrix(key)
        missing = _missing_row(c)
        abs_c = np.abs(np.nan_to_num(c, nan=0.0))  # missing kinases weigh 0, as the sources' zero rows
        frac = abs_c / (abs_c.sum(axis=0) + EPS)
        rec = {"key": key, "n_kinases": len(kins), "n_missing": int(missing.sum())}
        if len(kins) and not missing.all():
            tot = abs_c.sum(axis=1)
            j = int(np.argmax(tot))
            rec["overall"] = (kins[j], float(tot[j] / (abs_c.sum() + EPS)))
            for name, idx in windows.items():
                w = frac[:, idx].sum(axis=1)
                jj = int(np.argmax(w))
                rec[name] = (kins[jj], float(w[jj] / (w.sum() + EPS)))
        else:
            for name in ("overall", "early", "mid", "late"):
                rec[name] = (np.nan, np.nan)
        pred = apply_transform(_sum_rows(c) + m.baseline.get(key, 0.0), transform)
        rec["pred_auc_abs"] = float(trapezoid(np.abs(pred), m.t_auc))
        rec["pred_peak_abs"] = float(np.max(np.abs(pred))) if not np.isnan(pred).all() else np.nan
        obs = m.observed.get(key) if m.observed is not None else None
        rec["obs_auc_abs"] = float(trapezoid(np.abs(obs), m.t_auc)) if obs is not None else np.nan
        rec["obs_peak_abs"] = float(np.max(np.abs(obs))) if obs is not None else np.nan
        out.append(rec)
    return out


def target_dominance(alpha: pd.DataFrame, beta: pd.DataFrame, series: pd.DataFrame, time_points,
                     *, n_early: int = 4, n_late: int = 4, time_cols: list[str] | None = None,
                     fallback_series: pd.DataFrame | None = None, min_alpha: float = 0.0) -> pd.DataFrame:
    """Dominant kinase of each target overall and per time window (sources' "dominant_*" columns).

    With ``f_ik(t) = |c_ik(t)| / (sum_k |c_ik(t)| + 1e-12)``:

    - overall: ``argmax_k sum_t |c_ik(t)|``, share ``sum_t |c_ik| / (sum_{k,t} |c_ik| + 1e-12)``;
    - window W: ``w_k = sum_{t in W} f_ik(t)``, dominant ``argmax_k w_k``, share ``w_k / (sum_k w_k + 1e-12)``.

    Windows: see ``time_windows`` (defaults 4 early / 4 late points; app sliders, script constants).

    Args:
        alpha (pandas.DataFrame): Alpha table.
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        n_early (int): Early window length.
        n_late (int): Late window length.
        min_alpha (float): Edge filter on ``|alpha|`` (app; default 0).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: One row per target and window (``overall``, ``early``, ``mid``, ``late``):
        ``protein``, ``psite``, ``window``, ``dominant_kinase``, ``share``, ``n_kinases``,
        ``n_missing_kinases`` (kinases without activity). Dominant kinase and share are NaN when all kinases
        of the target are missing.
    """
    m = _build(beta, series, time_points, alpha=alpha, fallback_series=fallback_series, time_cols=time_cols,
               min_alpha=min_alpha)
    rows = []
    for rec in _target_stats(m, n_early, n_late, "none"):
        for w in ("overall", "early", "mid", "late"):
            k, s = rec[w]
            rows.append({"protein": rec["key"][0], "psite": _out_id(rec["key"][1]), "window": w,
                         "dominant_kinase": k, "share": s, "n_kinases": rec["n_kinases"],
                         "n_missing_kinases": rec["n_missing"]})
    return pd.DataFrame(rows, columns=["protein", "psite", "window", "dominant_kinase", "share", "n_kinases",
                                       "n_missing_kinases"])


def target_fragility(alpha: pd.DataFrame, beta: pd.DataFrame, series: pd.DataFrame, time_points,
                     *, observed: pd.DataFrame | None = None, transform: str = "none",
                     time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None,
                     normalize_time: bool = True, min_alpha: float = 0.0) -> pd.DataFrame:
    """Per-target fragility and signal magnitudes (non-window columns of ``kinopt_target_dominant_kinases.csv``).

    ``fragility`` is the overall dominance share (sources: "High dominant_overall_share => target is effectively
    controlled by one kinase (fragile / single-driver)").

    Args:
        alpha (pandas.DataFrame): Alpha table.
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        observed (pandas.DataFrame | None): Observed sheet for ``obs_auc_abs`` / ``obs_peak_abs`` (NaN without).
        transform (str): Transform of the predicted curve before ``pred_*`` (sources: ``"none"``, the unclipped
            sum; ``"clip"`` matches the fitted model).
        normalize_time (bool): AUC over normalized time.
        min_alpha (float): Edge filter on ``|alpha|`` (app; default 0).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: One row per target: ``protein``, ``psite``, ``n_kinases``, ``n_missing_kinases``,
        ``dominant_kinase``, ``fragility``, ``pred_auc_abs``, ``pred_peak_abs``, ``obs_auc_abs``,
        ``obs_peak_abs``. Sorted by ``fragility`` descending, then ``n_kinases`` ascending (sources).
    """
    m = _build(beta, series, time_points, alpha=alpha, observed=observed, fallback_series=fallback_series,
               time_cols=time_cols, normalize_time=normalize_time, min_alpha=min_alpha)
    rows = [{"protein": r["key"][0], "psite": _out_id(r["key"][1]), "n_kinases": r["n_kinases"],
             "n_missing_kinases": r["n_missing"], "dominant_kinase": r["overall"][0], "fragility": r["overall"][1],
             "pred_auc_abs": r["pred_auc_abs"], "pred_peak_abs": r["pred_peak_abs"],
             "obs_auc_abs": r["obs_auc_abs"], "obs_peak_abs": r["obs_peak_abs"]}
            for r in _target_stats(m, 4, 4, transform)]
    cols = ["protein", "psite", "n_kinases", "n_missing_kinases", "dominant_kinase", "fragility", "pred_auc_abs",
            "pred_peak_abs", "obs_auc_abs", "obs_peak_abs"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["fragility", "n_kinases"], ascending=[False, True]).reset_index(drop=True)


def observed_vs_reconstructed(fragility: pd.DataFrame, *, outlier_quantile: float = 0.95,
                              max_labels: int = 5, label: str = "inside") -> pd.DataFrame:
    """Data of the app's "Observed vs reconstructed target magnitude" scatter.

    From ``target_fragility(..., observed=...)``: rows with both magnitudes, ``perp_dist = |pred - obs| / sqrt(2)``
    (distance to ``y = x``), ``band_threshold = quantile(perp_dist, outlier_quantile)`` (app default 0.95) and
    ``band_offset = band_threshold * sqrt(2)`` (the band lines are ``y = x +/- band_offset``). The app labelled
    the ``max_labels`` (default 5) points *inside* the band closest to the diagonal (``label="inside"``);
    ``label="outside"`` labels the points outside the band farthest from it.

    Args:
        fragility (pandas.DataFrame): Output of ``target_fragility`` (needs ``obs_auc_abs``, ``pred_auc_abs``).
        outlier_quantile (float): Band quantile.
        max_labels (int): Number of labelled points.
        label (str): ``"inside"`` (app) or ``"outside"``.

    Returns:
        pandas.DataFrame: One row per target with both magnitudes: ``protein``, ``psite``, ``obs_auc_abs``,
        ``pred_auc_abs``, ``perp_dist``, ``in_band``, ``labelled``, ``band_threshold``, ``band_offset``.

    Raises:
        ValueError: Unknown ``label``.
    """
    if label not in ("inside", "outside"):
        raise ValueError("label must be 'inside' or 'outside'")
    cols = ["protein", "psite", "obs_auc_abs", "pred_auc_abs", "perp_dist", "in_band", "labelled",
            "band_threshold", "band_offset"]
    d = fragility.dropna(subset=["pred_auc_abs", "obs_auc_abs"])[["protein", "psite", "obs_auc_abs",
                                                                  "pred_auc_abs"]].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    d["perp_dist"] = np.abs(d["pred_auc_abs"] - d["obs_auc_abs"]) / np.sqrt(2)
    thr = float(np.quantile(d["perp_dist"].to_numpy(), outlier_quantile))
    d["in_band"] = d["perp_dist"] <= thr
    if label == "inside":
        chosen = d[d["in_band"]].sort_values("perp_dist", ascending=True).head(max_labels).index
    else:
        chosen = d[~d["in_band"]].sort_values("perp_dist", ascending=False).head(max_labels).index
    d["labelled"] = d.index.isin(chosen)
    d["band_threshold"] = thr
    d["band_offset"] = thr * np.sqrt(2)
    return d[cols].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Load and knockouts
# ----------------------------------------------------------------------------------------------

def edge_load(alpha: pd.DataFrame, beta: pd.DataFrame, series: pd.DataFrame, time_points, *,
              time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None,
              normalize_time: bool = True, min_alpha: float = 0.0) -> pd.DataFrame:
    """Signal routed through each edge: ``AUC(|alpha_ik * a_k(t)|)`` (sources' ``edge_load``).

    Also the ranking of the app's target drilldown, which drew the top-k contributions by ``AUC(|c_ik|)``.

    Args:
        alpha (pandas.DataFrame): Alpha table.
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        normalize_time (bool): AUC over normalized time.
        min_alpha (float): Edge filter on ``|alpha|`` (app; default 0).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: One row per edge: ``kinase``, ``protein``, ``psite``, ``alpha``, ``edge_load_auc_abs``
        (NaN when the kinase has no activity; the sources dropped such edges), ``rank_in_target`` (1 = largest
        load of the target's kinases; NaN for missing).
    """
    m = _build(beta, series, time_points, alpha=alpha, fallback_series=fallback_series, time_cols=time_cols,
               normalize_time=normalize_time, min_alpha=min_alpha)
    rows = []
    for key in m.targets:
        kins, a, c = m.contribution_matrix(key)
        for i, k in enumerate(kins):
            rows.append({"kinase": k, "protein": key[0], "psite": _out_id(key[1]), "alpha": float(a[i]),
                         "edge_load_auc_abs": float(trapezoid(np.abs(c[i]), m.t_auc))})
    out = pd.DataFrame(rows, columns=["kinase", "protein", "psite", "alpha", "edge_load_auc_abs"])
    out["rank_in_target"] = (out.groupby(["protein", "psite"], dropna=False)["edge_load_auc_abs"]
                             .rank(ascending=False, method="min"))
    return out


def kinase_load(alpha: pd.DataFrame, beta: pd.DataFrame, series: pd.DataFrame, time_points, *,
                time_cols: list[str] | None = None, fallback_series: pd.DataFrame | None = None,
                normalize_time: bool = True, min_alpha: float = 0.0, beta_bound=4.0,
                bound_tol: float = 1e-9) -> pd.DataFrame:
    """Network load of each kinase (sources' ``kinopt_kinase_load.csv``).

    ``total_load_auc_abs = sum_i AUC(|alpha_ik * a_k(t)|)`` over the kinase's targets ("hub load");
    ``n_targets`` counts edges whose kinase has an activity. Merged with the activity summary columns.

    Args:
        alpha (pandas.DataFrame): Alpha table.
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        normalize_time (bool): AUC over normalized time.
        min_alpha (float): Edge filter on ``|alpha|`` (app; default 0).
        beta_bound (float | tuple[float, float]): Beta bounds (default ``(-4, 4)``).
        bound_tol (float): Bound tolerance.
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: One row per kinase with at least one edge with activity: ``kinase``, ``n_targets``,
        ``total_load_auc_abs``, ``frac_beta_at_bound``, ``n_beta_at_bound``, ``latent_auc_abs``,
        ``latent_peak_abs``. Sorted by ``total_load_auc_abs`` then ``n_targets``, descending (sources).
    """
    kw = dict(time_cols=time_cols, fallback_series=fallback_series, normalize_time=normalize_time)
    el = edge_load(alpha, beta, series, time_points, min_alpha=min_alpha, **kw).dropna(subset=["edge_load_auc_abs"])
    summ = kinase_activity_summary(beta, series, time_points, beta_bound=beta_bound, bound_tol=bound_tol, **kw)
    out = (el.groupby("kinase").agg(n_targets=("edge_load_auc_abs", "size"),
                                    total_load_auc_abs=("edge_load_auc_abs", "sum")).reset_index()
           .merge(summ[["kinase", "frac_beta_at_bound", "n_beta_at_bound", "latent_auc_abs", "latent_peak_abs"]],
                  on="kinase", how="left")
           .sort_values(["total_load_auc_abs", "n_targets"], ascending=[False, False]))
    return out.reset_index(drop=True)


def knockouts(alpha: pd.DataFrame, beta: pd.DataFrame, series: pd.DataFrame, time_points, *,
              renormalize: bool = True, transform: str = "none", time_cols: list[str] | None = None,
              fallback_series: pd.DataFrame | None = None, normalize_time: bool = True,
              min_alpha: float = 0.0) -> pd.DataFrame:
    """In-silico knockouts: set ``alpha_ik = 0`` for one kinase of a target and recompute the target curve.

    With ``renormalize=True`` (default of both sources) the remaining alphas are divided by their sum when that
    sum exceeds 1e-12 (keeps ``sum_k alpha_ik = 1``); otherwise they are kept. Magnitudes are ``AUC(|y|)`` and
    ``max |y|`` of the (transformed) curve; the sources used the unclipped sum (``transform="none"``).

    Sign conventions:

    - ``delta_auc = knockout_auc_abs - baseline_auc_abs`` and ``delta_peak`` likewise: the change *caused by*
      the knockout (removing the only kinase of a site without renormalisation gives
      ``delta_auc = -baseline_auc_abs``).
    - ``delta_auc_abs = baseline - knockout`` and ``delta_peak_abs`` likewise: the sources' columns, kept with
      their names and sign; positive means the kinase supports the target ("activating edge" in the app).

    Args:
        alpha (pandas.DataFrame): Alpha table.
        beta (pandas.DataFrame): Beta table.
        series (pandas.DataFrame): input1 table.
        renormalize (bool): Renormalise the remaining alphas.
        transform (str): Transform of the curves before the magnitudes (``"none"``, ``"clip"``, ``"softplus"``).
        normalize_time (bool): AUC over normalized time.
        min_alpha (float): Edge filter on ``|alpha|`` (app; default 0).
        time_points (array-like): Time points in minutes, from the run's configuration (no default).
        time_cols (list[str] | None): Time columns of the series tables (default: the columns named by a time).
        fallback_series (pandas.DataFrame | None): Second series table, looked up when a (kinase, psite) is not
            in ``series``. The app looked kinase sites up in the Observed (or Estimated) sheet first and in
            input1 second (pass ``series=observed, fallback_series=input1``); the script used the Observed
            sheet only (``series=observed``). The model-consistent choice is ``series=input1``.

    Returns:
        pandas.DataFrame: One row per edge: ``protein``, ``psite``, ``kinase``, ``renormalize_alpha``,
        ``baseline_auc_abs``, ``baseline_peak_abs``, ``knockout_auc_abs``, ``knockout_peak_abs``, ``delta_auc``,
        ``delta_peak``, ``delta_auc_abs``, ``delta_peak_abs``, ``ko_rank_site`` (rank of ``delta_auc_abs``
        within the target, descending, method "min"). Sorted by protein, psite, ko_rank_site (sources).
        Missing kinases count as 0 in the sums; a target whose kinases are all missing gives NaN.
    """
    m = _build(beta, series, time_points, alpha=alpha, fallback_series=fallback_series, time_cols=time_cols,
               normalize_time=normalize_time, min_alpha=min_alpha)
    rows = []
    for key in m.targets:
        kins, a, c = m.contribution_matrix(key)
        missing = _missing_row(c)
        acts = np.array([m.kinases.get(k, np.full(len(m.time), np.nan)) for k in kins]).reshape(len(kins), -1)
        acts = np.where(missing[:, None], 0.0, np.nan_to_num(acts, nan=0.0)) if len(kins) else acts
        a0, b = np.where(np.isnan(a), 0.0, a), m.baseline.get(key, 0.0)
        all_missing = bool(missing.all())

        def magnitudes(weights):
            if all_missing:
                return np.nan, np.nan
            y = apply_transform((1.0 - b) * (weights @ acts) + b, transform)
            return float(trapezoid(np.abs(y), m.t_auc)), float(np.max(np.abs(y)))

        base_auc, base_peak = magnitudes(a0)
        for i, k in enumerate(kins):
            a_ko = a0.copy()
            a_ko[i] = 0.0
            if renormalize:
                s = a_ko.sum()
                if s > EPS:
                    a_ko = a_ko / s
            ko_auc, ko_peak = magnitudes(a_ko)
            rows.append({"protein": key[0], "psite": _out_id(key[1]), "kinase": k, "renormalize_alpha": renormalize,
                         "baseline_auc_abs": base_auc, "baseline_peak_abs": base_peak,
                         "knockout_auc_abs": ko_auc, "knockout_peak_abs": ko_peak,
                         "delta_auc": ko_auc - base_auc, "delta_peak": ko_peak - base_peak,
                         "delta_auc_abs": base_auc - ko_auc, "delta_peak_abs": base_peak - ko_peak})
    cols = ["protein", "psite", "kinase", "renormalize_alpha", "baseline_auc_abs", "baseline_peak_abs",
            "knockout_auc_abs", "knockout_peak_abs", "delta_auc", "delta_peak", "delta_auc_abs", "delta_peak_abs"]
    ko = pd.DataFrame(rows, columns=cols)
    ko["ko_rank_site"] = ko.groupby(["protein", "psite"], dropna=False)["delta_auc_abs"].rank(ascending=False,
                                                                                             method="min")
    return ko.sort_values(["protein", "psite", "ko_rank_site"]).reset_index(drop=True)


def _psite_sort_key(psite: str):
    # app/kinopt.py::_psite_sort_key: Y1068 -> (1068, 'Y1068'); no digits -> (1e18, s)
    s = str(psite)
    m = re.search(r"(\d+)", s)
    return (int(m.group(1)), s) if m else (10 ** 18, s)


def knockout_matrix(ko: pd.DataFrame, *, value_col: str = "delta_auc_abs", top_pos_edges: int = 80,
                    top_neg_edges: int = 80, min_abs: float = 0.0, max_kinases: int = 60,
                    max_targets: int = 120) -> pd.DataFrame:
    """Kinase x target grid behind the app's knockout heatmap (``build_ko_heatmap_matrix``).

    Steps (app defaults in brackets): drop NaN effects and ``|effect| < min_abs`` [0]; keep the
    ``top_pos_edges`` [80] largest and ``top_neg_edges`` [80] smallest effects (duplicates dropped); keep the
    ``max_kinases`` [60] kinases and ``max_targets`` [120] targets with the largest ``sum |effect|``; order
    kinases by ``sum |effect|`` and targets by protein ``sum |effect|``, then residue number within a protein;
    duplicates are averaged. Empty cells are NaN here (the app's plot matrix filled them with 0).

    Args:
        ko (pandas.DataFrame): Output of ``knockouts``.
        value_col (str): Effect column (app: ``"delta_auc_abs"`` or ``"delta_peak_abs"``).
        top_pos_edges (int): Number of largest effects kept.
        top_neg_edges (int): Number of smallest (most negative) effects kept.
        min_abs (float): Minimum ``|effect|``.
        max_kinases (int): Maximum rows.
        max_targets (int): Maximum columns.

    Returns:
        pandas.DataFrame: Full grid, one row per (kinase, target): ``kinase``, ``protein``, ``psite``,
        ``kinase_order`` (row, 0 = top), ``target_order`` (column, 0 = left), ``metric`` (= ``value_col``),
        ``effect`` (NaN for empty cells), ``selected`` (the cell is one of the kept edges, the app's
        ``df_long`` download).
    """
    cols = ["kinase", "protein", "psite", "kinase_order", "target_order", "metric", "effect", "selected"]
    if ko is None or ko.empty:
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame({"protein": ko["protein"].astype(str), "psite": ko["psite"].astype(str),
                      "kinase": ko["kinase"].astype(str), "effect": pd.to_numeric(ko[value_col], errors="coerce")})
    d = d.dropna(subset=["effect"])
    if min_abs > 0:
        d = d[d["effect"].abs() >= float(min_abs)]
    if d.empty:
        return pd.DataFrame(columns=cols)
    pos = d.sort_values("effect", ascending=False).head(int(top_pos_edges))
    neg = d.sort_values("effect", ascending=True).head(int(top_neg_edges))
    d = pd.concat([pos, neg]).drop_duplicates(subset=["protein", "psite", "kinase"])

    def abs_sum(s):
        return float(np.nansum(np.abs(s.to_numpy())))

    kin_order = d.groupby("kinase")["effect"].apply(abs_sum).sort_values(ascending=False)
    tar_order = d.groupby(["protein", "psite"])["effect"].apply(abs_sum).sort_values(ascending=False)
    kinases = kin_order.head(int(max_kinases)).index.tolist()
    targets = set(tar_order.head(int(max_targets)).index.tolist())
    d = d[d["kinase"].isin(kinases)]
    d = d[[t in targets for t in zip(d["protein"], d["psite"])]]
    if d.empty:
        return pd.DataFrame(columns=cols)

    kinases = d.groupby("kinase")["effect"].apply(abs_sum).sort_values(ascending=False).index.tolist()
    genes = d.groupby("protein")["effect"].apply(abs_sum).sort_values(ascending=False).index.tolist()
    ordered = [(g, p) for g in genes
               for p in sorted(d.loc[d["protein"] == g, "psite"].unique().tolist(), key=_psite_sort_key)]
    agg = d.groupby(["kinase", "protein", "psite"])["effect"].mean()
    rows = []
    for i, k in enumerate(kinases):
        for j, (g, p) in enumerate(ordered):
            v = agg.get((k, g, p), np.nan)
            rows.append({"kinase": k, "protein": g, "psite": p, "kinase_order": i, "target_order": j,
                         "metric": value_col, "effect": float(v), "selected": not np.isnan(v)})
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------------------------
# Network tables (data of the app's gravis graphs)
# ----------------------------------------------------------------------------------------------

def network_edges(alpha: pd.DataFrame, ko: pd.DataFrame | None = None, fragility: pd.DataFrame | None = None, *,
                  edge_mode: str = "alpha", min_alpha: float = 0.0, kinases: list[str] | None = None,
                  proteins: list[str] | None = None, exclude_kinase: str | None = None) -> pd.DataFrame:
    """Edges of the app's alpha network (``build_alpha_network``): kinase -> target ``protein|psite``.

    Filters as in the app's network tab: ``min_alpha`` (|alpha| filter), ``kinases`` / ``proteins`` (keep
    only these), ``exclude_kinase`` (the "knockout preview": that kinase's edges are only hidden, nothing is
    recomputed). ``sign`` is the sign of the knockout effect ``delta_auc_abs`` in both edge modes (the app's
    caption said alpha mode used sign(alpha), but the code always used the knockout sign); the app's
    "Activating edges" / "Suppressing edges" graphs are ``sign > 0`` / ``sign < 0``.

    Args:
        alpha (pandas.DataFrame): Alpha table.
        ko (pandas.DataFrame | None): Output of ``knockouts`` (for ``delta_auc_abs`` and ``sign``).
        fragility (pandas.DataFrame | None): Output of ``target_fragility`` (for ``kinase_is_dominant``).
        edge_mode (str): ``"alpha"`` (weight ``|alpha|``) or ``"ko"`` (weight ``|delta_auc_abs|``).
        min_alpha (float): Edge filter on ``|alpha|``.
        kinases (list[str] | None): Keep only these kinases.
        proteins (list[str] | None): Keep only these target proteins.
        exclude_kinase (str | None): Hide this kinase's edges.

    Returns:
        pandas.DataFrame: One row per edge: ``kinase``, ``target`` (``protein|psite``), ``protein``, ``psite``,
        ``alpha``, ``delta_auc_abs`` (NaN without a knockout row; the app used 0), ``sign`` (+1, -1, 0; NaN
        without a knockout row), ``weight``, ``kinase_is_dominant`` (the kinase is the overall dominant kinase
        of some target in the shown edges; black nodes in the app).

    Raises:
        ValueError: Unknown ``edge_mode``.
    """
    if edge_mode not in ("alpha", "ko"):
        raise ValueError("edge_mode must be 'alpha' or 'ko'")
    gcol, pcol = _find_col(alpha, _PROTEIN_ALPHA), _find_col(alpha, _PSITE)
    kcol, acol = _find_col(alpha, ["Kinase"]), _find_col(alpha, ["Alpha", "alpha"])
    e = pd.DataFrame({"kinase": alpha[kcol].map(_norm_id), "protein": alpha[gcol].map(_norm_id),
                      "psite": alpha[pcol].map(_norm_id),
                      "alpha": pd.to_numeric(alpha[acol], errors="coerce").astype(np.float64)})
    if min_alpha > 0.0:
        e = e[e["alpha"].abs() >= min_alpha]
    if kinases:
        e = e[e["kinase"].isin(kinases)]
    if proteins:
        e = e[e["protein"].isin(proteins)]
    if exclude_kinase is not None:
        e = e[e["kinase"] != str(exclude_kinase)]
    e = e.copy()
    e["target"] = e["protein"] + "|" + e["psite"]
    if ko is not None and not ko.empty:
        km = {(_norm_id(g), _norm_id(p), _norm_id(k)): v
              for g, p, k, v in zip(ko["protein"], ko["psite"], ko["kinase"], ko["delta_auc_abs"])}
        e["delta_auc_abs"] = [km.get(t, np.nan) for t in zip(e["protein"], e["psite"], e["kinase"])]
    else:
        e["delta_auc_abs"] = np.nan
    e["sign"] = np.sign(e["delta_auc_abs"])
    e["weight"] = e["alpha"].abs() if edge_mode == "alpha" else e["delta_auc_abs"].abs()
    dominant = set()
    if fragility is not None and not fragility.empty:
        dm = {(_norm_id(g), _norm_id(p)): k for g, p, k in
              zip(fragility["protein"], fragility["psite"], fragility["dominant_kinase"])}
        dominant = {dm.get(t) for t in zip(e["protein"], e["psite"])} - {None}
    e["kinase_is_dominant"] = e["kinase"].isin(dominant)
    e["psite"] = e["psite"].map(_out_id)
    return e[["kinase", "target", "protein", "psite", "alpha", "delta_auc_abs", "sign", "weight",
              "kinase_is_dominant"]].reset_index(drop=True)


def network_nodes(edges: pd.DataFrame) -> pd.DataFrame:
    """Nodes of a network built from ``network_edges`` (or a sign-filtered subset of it).

    Args:
        edges (pandas.DataFrame): Output of ``network_edges``.

    Returns:
        pandas.DataFrame: One row per node: ``node``, ``kind`` (``kinase`` / ``target``), ``protein``,
        ``psite`` (NaN for kinases), ``is_dominant`` (kinases only), ``degree`` (the app sized nodes by
        ``base + 2 * log1p(degree)``).
    """
    cols = ["node", "kind", "protein", "psite", "is_dominant", "degree"]
    if edges.empty:
        return pd.DataFrame(columns=cols)
    kin = edges.groupby("kinase").agg(degree=("target", "size"), is_dominant=("kinase_is_dominant", "first"))
    kin = kin.reset_index().rename(columns={"kinase": "node"})
    kin["kind"], kin["protein"], kin["psite"] = "kinase", np.nan, np.nan
    tar = edges.groupby("target", sort=False).agg(degree=("kinase", "size"), protein=("protein", "first"),
                                                  psite=("psite", "first")).reset_index()
    tar = tar.rename(columns={"target": "node"})
    tar["kind"], tar["is_dominant"] = "target", np.nan
    return pd.concat([kin[cols], tar[cols]], ignore_index=True)


def control_dag(ko: pd.DataFrame, protein: str, *, topk_per_site: int = 17,
                min_effect: float = 1e-10) -> pd.DataFrame:
    """Edges of the app's control DAG ``protein -> site -> kinase`` (``build_egfr_control_dag``).

    Knockout rows of ``protein`` with ``|delta_auc_abs| > min_effect`` (app: 1e-10); per site the
    ``topk_per_site`` (app default 17) kinases with the largest ``|delta_auc_abs|``. Protein -> site edges have
    weight 0.5 and sign +1; site -> kinase edges have weight ``|delta_auc_abs|`` and sign +1 (activating,
    solid) if ``delta_auc_abs > 0`` else -1 (inhibitory, dashed).

    Args:
        ko (pandas.DataFrame): Output of ``knockouts``.
        protein (str): Root protein, as named in ``ko`` (an accession in the tables of a run); there is no default.
        topk_per_site (int): Kinases kept per site.
        min_effect (float): Minimum ``|delta_auc_abs|``.

    Returns:
        pandas.DataFrame: One row per edge: ``source``, ``target``, ``source_kind``, ``target_kind``
        (``protein`` / ``psite`` / ``kinase``), ``psite``, ``kinase``, ``weight``, ``sign``, ``delta_auc_abs``.
        Empty when the protein has no row above ``min_effect``.
    """
    cols = ["source", "target", "source_kind", "target_kind", "psite", "kinase", "weight", "sign", "delta_auc_abs"]
    eg = ko[ko["protein"].astype(str) == str(protein)].copy()
    eg["abs_delta"] = eg["delta_auc_abs"].abs()
    eg = eg[eg["abs_delta"] > min_effect]
    if eg.empty:
        return pd.DataFrame(columns=cols)
    eg["psite"] = eg["psite"].astype(str)
    eg = eg.sort_values(["psite", "abs_delta"], ascending=[True, False]).groupby("psite", as_index=False).head(
        topk_per_site)
    rows = [{"source": str(protein), "target": f"site::{s}", "source_kind": "protein", "target_kind": "psite",
             "psite": s, "kinase": np.nan, "weight": 0.5, "sign": 1, "delta_auc_abs": np.nan}
            for s in sorted(eg["psite"].unique())]
    for r in eg.itertuples(index=False):
        rows.append({"source": f"site::{r.psite}", "target": f"kin::{r.kinase}", "source_kind": "psite",
                     "target_kind": "kinase", "psite": r.psite, "kinase": r.kinase,
                     "weight": float(abs(r.delta_auc_abs)), "sign": 1 if r.delta_auc_abs > 0 else -1,
                     "delta_auc_abs": float(r.delta_auc_abs)})
    return pd.DataFrame(rows, columns=cols)
