"""Regression tests for KinOpt defect K1 (kinase row ordering vs. beta offsets).

The synthetic input lists kinases out of sorted order (first appearance in input2: ZK, AK, MK;
sorted: AK, MK, ZK), and each kinase has a different number of series (ZK 3, AK 1, MK 2), so any
mismatch between the kinase row layout and the beta offsets puts beta on another kinase's series.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kinopt.local.optcon import build_K_data, build_P_initial, convert_to_sparse, precompute_mappings
from kinopt.local.objfn import estimated_series, objective_wrapper
from kinopt.local.utils.params import compute_metrics, extract_parameters
from kinopt.local.exporter import sheetutils

TIMES = [0, 0.5, 0.75, 1, 2, 4, 8, 16, 30, 60, 120, 240, 480, 960]
TIME = [f"{t:g}" for t in TIMES]

SERIES_ROWS = [
    ("ZK", None), ("ZK", "S_1"), ("ZK", "T_2"),
    ("AK", None),
    ("MK", None), ("MK", "Y_5"),
    ("SUB1", "S_10"), ("SUB2", "S_20"), ("SUB3", "T_30"),
]

INPUT2_ROWS = [
    ("SUB1", "S_10", ["ZK", "AK"]),
    ("SUB2", "S_20", ["MK"]),
    ("SUB3", "T_30", ["AK", "MK", "ZK"]),
    ("ZK", "S_1", ["MK"]),
]


def _full_df():
    rng = np.random.default_rng(7)
    rows = []
    for gene, psite in SERIES_ROWS:
        rows.append({"GeneID": gene, "Psite": np.nan if psite is None else psite,
                     **dict(zip(TIME, rng.uniform(0.5, 2.0, size=len(TIME))))})
    return pd.DataFrame(rows)


def _interact_df(rows):
    return pd.DataFrame([{"GeneID": g, "Psite": p, "Kinase": list(k)} for g, p, k in rows])


def _series(full_df, gene, psite):
    psite_col = full_df["Psite"].fillna("")
    row = full_df[(full_df["GeneID"] == gene) & (psite_col == ("" if psite is None or pd.isna(psite) else psite))]
    assert len(row) == 1
    return row.iloc[0][TIME].to_numpy(dtype=float)


def _build(full_df, interact_df):
    P_initial, P_array = build_P_initial(full_df, interact_df)
    K_index, K_array, _ = build_K_data(full_df, interact_df, True)
    _, K_data, K_indices, K_indptr = convert_to_sparse(K_array)
    (unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
     kinase_beta_counts, kinase_beta_starts) = precompute_mappings(P_initial, K_index)
    n_params = total_alpha + int(np.sum(kinase_beta_counts))
    return SimpleNamespace(**locals())


def _labels(m):
    """Position of every named alpha/beta in the parameter vector, as the exporter labels them."""
    alpha_pos, beta_pos = extract_parameters(m.P_initial, m.gene_kinase_counts, m.total_alpha,
                                             m.unique_kinases, m.K_index, np.arange(m.n_params))
    alpha_pos = {(g, p, k): int(i) for (g, p), ks in alpha_pos.items() for k, i in ks.items()}
    beta_pos = {(k, "" if pd.isna(p) else p): int(i) for (k, p), i in beta_pos.items()}
    return alpha_pos, beta_pos


def _predict(m, params):
    return np.asarray(estimated_series(params, m.P_array.shape[1], m.P_array.shape[0],
                                       m.gene_alpha_starts, m.gene_kinase_counts, m.gene_kinase_idx,
                                       m.total_alpha, m.kinase_beta_starts, m.kinase_beta_counts,
                                       m.K_data, m.K_indices, m.K_indptr))


def test_each_kinase_activity_uses_only_its_own_series():
    full_df = _full_df()
    m = _build(full_df, _interact_df(INPUT2_ROWS))
    alpha_pos, beta_pos = _labels(m)
    sites = list(m.P_initial.keys())

    for (kin, psite), b_idx in beta_pos.items():
        params = np.zeros(m.n_params)
        params[list(alpha_pos.values())] = 1.0
        params[b_idx] = 1.0
        pred = _predict(m, params)
        expected_series = _series(full_df, kin, psite)
        for i, site in enumerate(sites):
            if kin in m.P_initial[site]["Kinases"]:
                np.testing.assert_allclose(
                    pred[i], expected_series, rtol=0, atol=1e-12,
                    err_msg=f"beta({kin},{psite or 'protein'}) is not applied to its own series at {site}")
            else:
                np.testing.assert_array_equal(pred[i], 0.0)


@pytest.mark.parametrize("order", [[3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]])
def test_reordering_input2_rows_does_not_change_results(order):
    full_df = _full_df()
    rng = np.random.default_rng(11)
    ref = _build(full_df, _interact_df(INPUT2_ROWS))
    ref_alpha, ref_beta = _labels(ref)
    alpha_named = dict(zip(ref_alpha, rng.uniform(0.0, 1.0, size=len(ref_alpha))))
    beta_named = dict(zip(ref_beta, rng.uniform(-1.0, 1.0, size=len(ref_beta))))

    def evaluate(rows):
        m = _build(full_df, _interact_df(rows))
        alpha_pos, beta_pos = _labels(m)
        assert set(alpha_pos) == set(alpha_named) and set(beta_pos) == set(beta_named)
        params = np.zeros(m.n_params)
        for key, v in alpha_named.items():
            params[alpha_pos[key]] = v
        for key, v in beta_named.items():
            params[beta_pos[key]] = v
        est = pd.DataFrame(_predict(m, params), index=pd.MultiIndex.from_tuples(list(m.P_initial)), columns=TIME)
        losses = {lt: float(objective_wrapper(params, m.P_array, m.P_array.shape[1], m.gene_alpha_starts,
                                              m.gene_kinase_counts, m.gene_kinase_idx, m.total_alpha,
                                              m.kinase_beta_starts, m.kinase_beta_counts, m.K_data,
                                              m.K_indices, m.K_indptr, np.ones(m.P_array.shape[1]), lt))
                  for lt in ("base", "softl1")}
        return est.sort_index(), losses

    est_ref, loss_ref = evaluate(INPUT2_ROWS)
    est_perm, loss_perm = evaluate([INPUT2_ROWS[i] for i in order])
    pd.testing.assert_frame_equal(est_perm, est_ref, check_exact=False, rtol=0, atol=1e-12)
    for lt in loss_ref:
        assert loss_perm[lt] == pytest.approx(loss_ref[lt], rel=0, abs=1e-12)


def test_written_estimated_sheet_reproduces_with_own_beta(tmp_path, monkeypatch):
    full_df = _full_df()
    m = _build(full_df, _interact_df(INPUT2_ROWS))
    params = np.random.default_rng(3).uniform(0.05, 1.0, size=m.n_params)

    alpha_values, beta_values = extract_parameters(m.P_initial, m.gene_kinase_counts, m.total_alpha,
                                                   m.unique_kinases, m.K_index, params)
    P_est, residuals, mse, rmse, mae, mape, r2 = compute_metrics(
        params, m.P_array, m.P_array.shape[1], m.gene_alpha_starts, m.gene_kinase_counts, m.gene_kinase_idx,
        m.total_alpha, m.kinase_beta_starts, m.kinase_beta_counts, m.K_data, m.K_indices, m.K_indptr)

    out_file = tmp_path / "kinopt_results.xlsx"
    for name in ("plot_fits_for_gene", "plot_cumulative_residuals", "plot_autocorrelation_residuals",
                 "plot_histogram_residuals", "plot_qqplot_residuals"):
        monkeypatch.setattr(sheetutils, name, lambda *a, **k: None)
    result = SimpleNamespace(success=True, message="synthetic", nit=0, nfev=0, fun=0.0)
    sheetutils.output_results(m.P_initial, m.P_array, P_est, residuals, alpha_values, beta_values,
                              result, mse, rmse, mae, mape, r2,
                              out_file=out_file, time_points=TIMES)

    sheets = pd.read_excel(out_file, sheet_name=None)
    alpha, beta = sheets["Alpha Values"], sheets["Beta Values"]
    est = sheets["Estimated"]
    beta["Psite"] = beta["Psite"].fillna("")
    for row in est.itertuples(index=False):
        pred = np.zeros(len(TIME))
        for a in alpha[(alpha.Gene == row.Gene) & (alpha.Psite == row.Psite)].itertuples():
            activity = sum(b.Beta * _series(full_df, a.Kinase, b.Psite) for b in beta[beta.Kinase == a.Kinase].itertuples())
            pred += a.Alpha * activity
        np.testing.assert_allclose(np.asarray(row[2:2 + len(TIME)], dtype=float), np.clip(pred, 0.0, None), rtol=0, atol=1e-12,
                                   err_msg=f"Estimated {row.Gene} {row.Psite} not reproduced with own beta")


def test_mismatched_kinase_row_layout_is_rejected():
    full_df = _full_df()
    interact_df = _interact_df(INPUT2_ROWS)
    P_initial, _ = build_P_initial(full_df, interact_df)
    K_index, _, _ = build_K_data(full_df, interact_df, True)
    first_appearance = {k: K_index[k] for k in ("ZK", "AK", "MK")}
    with pytest.raises(ValueError, match="kinase order"):
        precompute_mappings(P_initial, first_appearance)
