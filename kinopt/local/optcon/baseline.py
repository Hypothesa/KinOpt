"""The optional baseline share b of each site (setting ``baseline_share``; issue #22).

``prediction_i(t) = b_i + sum_k a_ik * A_k(t)`` with ``b_i + sum_k a_ik = 1`` and ``0 <= b_i <= 1``: a part of the site that
does not change, like a kinase whose activity stays 1. That is how it is fitted: every site gets one more α, of a
constant series of ones, so the objective, the bounds and the sum-to-one constraints are those of any other fit and the
prediction stays 1 where every series is 1.

The results report ``alpha_ik = a_ik / sum_l a_il``, the kinases' shares of the part that is not baseline, which sum to 1
as without the option, and b on its own.
"""
import numpy as np
import pandas as pd

from kinopt.local.utils.timecols import time_columns

#: Name of the constant series among the kinases of a fit; it never appears in the results.
BASELINE = "(baseline)"
#: Above this baseline share a site's kinases explain almost nothing, and their shares mean little: flagged.
HIGH_BASELINE = 0.95
#: Below this sum of a site's α nothing is left to divide: its kinases get equal shares (and the site is flagged).
_NOTHING_LEFT = 1e-13


def add_baseline(series, interactions):
    """Return both tables with the constant series, and with it as the last kinase of every site."""
    ones = pd.DataFrame([{"GeneID": BASELINE, "Psite": np.nan, **{t: 1.0 for t in time_columns(series.columns)}}])
    return (pd.concat([series, ones[series.columns]], ignore_index=True),
            interactions.assign(Kinase=[[*kinases, BASELINE] for kinases in interactions["Kinase"]]))


def split_baseline(params, gene_kinase_counts, total_alpha, unique_kinases, kinase_beta_starts):
    """Split fitted parameter vectors into the reported ones and the baseline shares.

    Args:
        params (ndarray): Fitted parameters, shape (n, n_params) (or one vector).
        gene_kinase_counts (ndarray): Number of α per site in the fit, the baseline's included (the last of its site).
        total_alpha (int): Number of α in the fit.
        unique_kinases (list): Kinases in the order of the β, with ``BASELINE``.
        kinase_beta_starts (ndarray): Offset of each kinase's first β.

    Returns:
        tuple: ``(reported, shares)``: α (scaled to sum 1 per site) and β without the baseline's, shape (n, n_params -
        n_sites - 1), and b per site, shape (n, n_sites).
    """
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    alpha, shares, start = [], [], 0
    for count in np.asarray(gene_kinase_counts, dtype=int):
        site, b = params[:, start:start + count - 1], params[:, start + count - 1]
        total = site.sum(axis=1, keepdims=True)
        left = total > _NOTHING_LEFT
        alpha.append(np.where(left, site / np.where(left, total, 1.0), 1.0 / (count - 1)))
        shares.append(b)
        start += count
    beta = np.delete(params[:, total_alpha:], int(kinase_beta_starts[unique_kinases.index(BASELINE)]), axis=1)
    return np.hstack([*alpha, beta]), np.column_stack(shares)
