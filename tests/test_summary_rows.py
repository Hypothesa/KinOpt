"""Summary sheet: the objective is labelled by its loss; a true unweighted SSE row is added (issue #5)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kinopt.local.exporter import sheetutils
from kinopt.local.utils.params import compute_metrics, extract_parameters
from test_k1_kinase_ordering import INPUT2_ROWS, TIMES, _build, _full_df, _interact_df


@pytest.mark.parametrize("loss_type", ["weighted", "base"])
def test_summary_has_labelled_objective_and_true_sse(tmp_path, monkeypatch, loss_type):
    for name in ("plot_fits_for_gene", "plot_cumulative_residuals", "plot_autocorrelation_residuals",
                 "plot_histogram_residuals", "plot_qqplot_residuals"):
        monkeypatch.setattr(sheetutils, name, lambda *a, **k: None)
    m = _build(_full_df(), _interact_df(INPUT2_ROWS))
    params = np.random.default_rng(3).uniform(0.05, 1.0, size=m.n_params)
    alpha, beta = extract_parameters(m.P_initial, m.gene_kinase_counts, m.total_alpha, m.unique_kinases,
                                     m.K_index, params)
    metrics = compute_metrics(params, m.P_array, m.P_array.shape[1], m.gene_alpha_starts, m.gene_kinase_counts,
                              m.gene_kinase_idx, m.total_alpha, m.kinase_beta_starts, m.kinase_beta_counts,
                              m.K_data, m.K_indices, m.K_indptr)
    result = SimpleNamespace(success=True, message="synthetic", nit=0, nfev=0, fun=0.123456)
    sheetutils.output_results(m.P_initial, m.P_array, metrics[0], metrics[1], alpha, beta, result, *metrics[2:],
                              loss_type=loss_type,
                              out_file=tmp_path / "kinopt_results.xlsx", time_points=TIMES)
    summary = pd.read_excel(tmp_path / "kinopt_results.xlsx", sheet_name="Summary").set_index("Metric").Value
    assert "SSE" in summary.index and f"Objective ({loss_type})" in summary.index
    assert float(summary[f"Objective ({loss_type})"]) == pytest.approx(0.123456)
    assert float(summary["SSE"]) == pytest.approx(float(np.sum(metrics[1] ** 2)), rel=1e-12)
