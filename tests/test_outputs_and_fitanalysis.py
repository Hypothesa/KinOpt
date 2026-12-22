"""Output organiser files only real genes; `python -m kinopt.fitanalysis` runs on an existing results folder."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from kinopt.local.utils.iodata import organize_output_files

ROOT = Path(__file__).resolve().parents[1]


def test_organiser_files_genes_only_and_keeps_the_workbook(tmp_path):
    for name in ("ABL2_fit.png", "ABL2_S_620_residuals.html", "MAPK14_fit.png", "multistart_summary.csv",
                 "multistart_params.npz", "kinopt_results.xlsx", "Goodness_of_Fit.png", "kinase_substrate.csv"):
        (tmp_path / name).write_text("x")
    organize_output_files(tmp_path, genes={"ABL2", "MAPK14", "MAPK1"}, keep={"kinopt_results.xlsx"})
    folders = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
    assert folders == ["ABL2", "General", "MAPK14"]
    assert sorted(p.name for p in (tmp_path / "ABL2").iterdir()) == ["ABL2_S_620_residuals.html", "ABL2_fit.png"]
    assert (tmp_path / "kinopt_results.xlsx").exists()
    assert {"multistart_summary.csv", "multistart_params.npz", "Goodness_of_Fit.png",
            "kinase_substrate.csv"} <= {p.name for p in (tmp_path / "General").iterdir()}


def test_fitanalysis_entry_point_runs_on_a_results_folder(tmp_path, monkeypatch):
    # A results workbook written by the exporter for the synthetic K1 input.
    from kinopt.local.exporter import sheetutils
    from kinopt.local.utils.params import compute_metrics, extract_parameters
    from test_k1_kinase_ordering import INPUT2_ROWS, TIMES, _build, _full_df, _interact_df

    project = tmp_path / "project"
    results = project / "results"
    results.mkdir(parents=True)
    m = _build(_full_df(), _interact_df(INPUT2_ROWS))
    params = np.random.default_rng(3).uniform(0.05, 1.0, size=m.n_params)
    alpha, beta = extract_parameters(m.P_initial, m.gene_kinase_counts, m.total_alpha, m.unique_kinases,
                                     m.K_index, params)
    metrics = compute_metrics(params, m.P_array, m.P_array.shape[1], m.gene_alpha_starts, m.gene_kinase_counts,
                              m.gene_kinase_idx, m.total_alpha, m.kinase_beta_starts, m.kinase_beta_counts,
                              m.K_data, m.K_indices, m.K_indptr)
    for name in ("plot_fits_for_gene", "plot_cumulative_residuals", "plot_autocorrelation_residuals",
                 "plot_histogram_residuals", "plot_qqplot_residuals"):
        monkeypatch.setattr(sheetutils, name, lambda *a, **k: None)
    P_est, residuals = metrics[0], metrics[1]
    sheetutils.output_results(m.P_initial, m.P_array, P_est, residuals, alpha, beta,
                              SimpleNamespace(success=True, message="synthetic", nit=0, nfev=0, fun=0.0),
                              *metrics[2:],
                              out_file=results / "kinopt_results.xlsx", time_points=TIMES)

    for pkg in ("kinopt", "config"):
        shutil.copytree(ROOT / pkg, project / pkg, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "config_loader.py", project)
    cfg = (ROOT / "config.toml").read_text()
    cfg = cfg.replace('results_dir   = "results_test"', 'results_dir   = "results"')
    cfg = cfg.replace('logs_dir      = "results_test/logs"', 'logs_dir      = "results/logs"')
    (project / "config.toml").write_text(cfg)
    run = subprocess.run([sys.executable, "-m", "kinopt.fitanalysis"], cwd=project, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(project), "MPLBACKEND": "Agg"}, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    assert (results / "kinase_substrate.csv").exists()
    assert (results / "Goodness_of_Fit.png").exists()
