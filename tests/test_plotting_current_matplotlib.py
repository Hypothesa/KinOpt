"""The exporter's plots work with current Matplotlib, which no longer has `matplotlib.cm.get_cmap`."""
from types import SimpleNamespace

import matplotlib as mpl
import numpy as np

from kinopt.local.exporter import plotout, sheetutils
from kinopt.local.utils.params import compute_metrics, extract_parameters
from test_k1_kinase_ordering import INPUT2_ROWS, TIMES, _build, _full_df, _interact_df


def test_output_results_plots_without_cm_get_cmap(tmp_path, monkeypatch):
    monkeypatch.delattr(mpl.cm, "get_cmap", raising=False)  # removed in current Matplotlib
    m = _build(_full_df(), _interact_df(INPUT2_ROWS))
    params = np.random.default_rng(3).uniform(0.05, 1.0, size=m.n_params)
    alpha, beta = extract_parameters(m.P_initial, m.gene_kinase_counts, m.total_alpha, m.unique_kinases,
                                     m.K_index, params)
    metrics = compute_metrics(params, m.P_array, m.P_array.shape[1], m.gene_alpha_starts, m.gene_kinase_counts,
                              m.gene_kinase_idx, m.total_alpha, m.kinase_beta_starts, m.kinase_beta_counts,
                              m.K_data, m.K_indices, m.K_indptr)
    sheetutils.output_results(m.P_initial, m.P_array, metrics[0], metrics[1], alpha, beta,
                              SimpleNamespace(success=True, message="synthetic", nit=0, nfev=0, fun=0.0),
                              *metrics[2:],
                              out_file=tmp_path / "kinopt_results.xlsx", out_dir=tmp_path, time_points=TIMES)
    assert any(p.name.startswith("SUB1_") for p in tmp_path.iterdir())
