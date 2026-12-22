"""Curve similarity between observed and estimated site curves (discrete Fréchet distance).

Port of KinOpt 0.10's script ``curve_similarity.py`` (removed in 0.11.0; output ``frechet_kinopt.csv``). The
script imported ``frechet_distance`` from ``common.frechet``, a PhosKinTime module that is not part of KinOpt; it is
implemented here (Eiter & Mannila, 1994, discrete Fréchet distance with Euclidean point distance).

Interpretation (from the script): the Fréchet distance is the minimum "leash length" needed to walk along
both curves in order; lower is better, 0 means identical curves. It is scale dependent, so compare values
within one data set (the quantile buckets below are per call).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kinopt.local.utils.timecols import time_columns
from kinopt.analysis.network import _PSITE, _find_col


def frechet_distance(a, b) -> float:
    """Discrete Fréchet distance between two polylines.

    Args:
        a (array-like): First curve, shape ``(n,)`` (1-D values) or ``(n, d)`` (points).
        b (array-like): Second curve, shape ``(m,)`` or ``(m, d)`` with the same ``d``.

    Returns:
        float: The distance (NaN if any coordinate is NaN).

    Raises:
        ValueError: Empty curves or different point dimensions.
    """
    p = np.asarray(a, dtype=np.float64)
    q = np.asarray(b, dtype=np.float64)
    p = p[:, None] if p.ndim == 1 else p
    q = q[:, None] if q.ndim == 1 else q
    if p.shape[0] == 0 or q.shape[0] == 0:
        raise ValueError("Curves must not be empty")
    if p.shape[1] != q.shape[1]:
        raise ValueError(f"Point dimensions differ: {p.shape[1]} vs {q.shape[1]}")
    if np.isnan(p).any() or np.isnan(q).any():
        return float("nan")
    d = np.sqrt(((p[:, None, :] - q[None, :, :]) ** 2).sum(axis=2))
    n, m = d.shape
    ca = np.empty((n, m))
    ca[0, 0] = d[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], d[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], d[0, j])
    for i in range(1, n):
        for j in range(1, m):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d[i, j])
    return float(ca[-1, -1])


def _coords(y: np.ndarray, x: np.ndarray | None) -> np.ndarray:
    # Script's _row_coords_from_y: x = 0..T-1 without time points, else x / max(x) (no epsilon)
    if x is None:
        x = np.arange(y.shape[0], dtype=np.float64)
    else:
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y length mismatch")
        x = x / x.max()
    return np.column_stack([x, y.astype(np.float64)])


def _bucket(v: float, q50: float, q90: float, q99: float):
    if np.isnan(v):
        return np.nan
    if v <= q50:
        return "best_half"
    if v <= q90:
        return "mid"
    if v <= q99:
        return "poor"
    return "worst_1pct"


def curve_similarity(observed: pd.DataFrame, estimated: pd.DataFrame, time_points, *,
                     time_cols: list[str] | None = None, align: str = "key") -> pd.DataFrame:
    """Fréchet distance per site between the Observed and Estimated curves (script ``compute_frechet_per_row``).

    Each curve becomes the polyline ``(t / max(t), y)`` (``time_points=None``: ``(0..T-1, y)``, as the script
    without time points). Rows with any NaN are skipped (``frechet`` NaN, ``has_nan`` True). Ranks: 1 = smallest
    distance, NaN last (method "min"). Buckets from the quantiles of the finite distances:
    ``best_half`` (<= q50), ``mid`` (<= q90), ``poor`` (<= q99), ``worst_1pct``; NaN distance gives a NaN bucket
    (the script wrote the string "nan"). The quantiles are also in ``result.attrs["frechet_quantiles"]``.

    Args:
        observed (pandas.DataFrame): Observed sheet (``GeneID`` or ``Gene``, ``Psite``, time columns).
        estimated (pandas.DataFrame): Estimated sheet (``Gene``, ``Psite``, time columns).
        time_points (array-like | None): Time points in minutes, from the run's configuration (required; None
            uses the column index).
        time_cols (list[str] | None): Curve columns; default: the columns named by a time.
        align (str): ``"key"`` matches rows on (protein, psite); ``"position"`` pairs rows by order, as the
            script did (KinOpt's exporter writes both sheets in the same order, so both give the same result).

    Returns:
        pandas.DataFrame: One row per observed site: ``protein``, ``psite``, ``row_index`` (row of the observed
        table), ``frechet``, ``has_nan``, ``frechet_rank``, ``frechet_bucket``.

    Raises:
        ValueError: Row-count or curve-shape mismatch, sites missing from ``estimated`` (``align="key"``), or
            unknown ``align``.
    """
    if align not in ("key", "position"):
        raise ValueError("align must be 'key' or 'position'")
    g_obs = _find_col(observed, ["Gene", "GeneID", "Protein", "mRNA"])
    p_obs = _find_col(observed, _PSITE)
    g_est = _find_col(estimated, ["Gene", "GeneID", "Protein", "mRNA"])
    p_est = _find_col(estimated, _PSITE)
    if observed.shape[0] != estimated.shape[0]:
        raise ValueError(f"Row count mismatch: observed={observed.shape[0]} estimated={estimated.shape[0]}")

    def curve_cols(df, ids):
        if time_cols is not None:
            return list(time_cols)
        return time_columns([c for c in df.columns if c not in ids], what="curves")

    y_obs = observed[curve_cols(observed, {g_obs, p_obs})].to_numpy(dtype=np.float64)
    est = estimated.reset_index(drop=True)
    if align == "key":
        pos = {(str(g), str(p)): i for i, (g, p) in enumerate(zip(est[g_est], est[p_est]))}
        idx = [pos.get((str(g), str(p))) for g, p in zip(observed[g_obs], observed[p_obs])]
        if any(i is None for i in idx):
            raise ValueError("Some observed sites are not in the estimated table")
        est = est.iloc[idx].reset_index(drop=True)
    y_est = est[curve_cols(est, {g_est, p_est})].to_numpy(dtype=np.float64)
    if y_obs.shape != y_est.shape:
        raise ValueError(f"Curve shape mismatch: observed={y_obs.shape} estimated={y_est.shape}")

    x = None if time_points is None else np.asarray(time_points, dtype=np.float64)
    nan_mask = np.isnan(y_obs).any(axis=1) | np.isnan(y_est).any(axis=1)
    dist = np.full(y_obs.shape[0], np.nan)
    for i in range(y_obs.shape[0]):
        if not nan_mask[i]:
            dist[i] = frechet_distance(_coords(y_obs[i], x), _coords(y_est[i], x))

    out = pd.DataFrame({"protein": observed[g_obs].to_numpy(), "psite": observed[p_obs].to_numpy(),
                        "row_index": np.arange(y_obs.shape[0]), "frechet": dist, "has_nan": nan_mask})
    out["frechet_rank"] = out["frechet"].rank(method="min", ascending=True, na_option="bottom").astype("Int64")
    finite = out["frechet"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(finite):
        q50, q90, q99 = (float(finite.quantile(q)) for q in (0.50, 0.90, 0.99))
        out["frechet_bucket"] = [_bucket(v, q50, q90, q99) for v in out["frechet"]]
        out.attrs["frechet_quantiles"] = {"q50": q50, "q90": q90, "q99": q99}
    else:
        out["frechet_bucket"] = np.nan
    return out
