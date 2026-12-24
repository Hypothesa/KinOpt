"""kinopt.KinOpt: each method returns what the existing function returns on the same invented study."""
import shutil
from pathlib import Path

import matplotlib
import pandas as pd
import pytest
from matplotlib.figure import Figure

import kinopt
from kinopt import api
from kinopt.analysis.readout import network_readout

STUDY = Path(__file__).parent / "data" / "ecosystem_study_2"
FAST = dict(plots=False, fit_analysis=False, report=False, n_jobs=1, quiet=True)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("facade") / "study"
    shutil.copytree(STUDY, folder)
    return kinopt.KinOpt(folder).fit(**FAST)


def test_kinopt_is_importable_from_the_package():
    from kinopt.facade import KinOpt
    assert kinopt.KinOpt is KinOpt


def test_a_folder_without_a_result_opens_empty_and_says_to_fit(tmp_path):
    shutil.copytree(STUDY, tmp_path / "s")
    k = kinopt.KinOpt(tmp_path / "s")
    assert k.results_dir is None and k.bundle is None
    with pytest.raises(RuntimeError, match=r"call \.fit\(\) first"):
        k.activity()


def test_fit_is_run_study_and_returns_self(fitted, tmp_path):
    shutil.copytree(STUDY, tmp_path / "s")
    expected = api.run_study(tmp_path / "s", **FAST)
    assert fitted.results_dir == fitted.folder / "results_kinopt"
    assert fitted.bundle is not None and fitted.bundle.is_file() and fitted.bundle.parent == fitted.results_dir
    a = api.read_results(fitted.results_dir).sheets["Alpha Values"]
    b = api.read_results(expected.results_dir).sheets["Alpha Values"]
    pd.testing.assert_frame_equal(a, b)


def test_a_folder_with_a_result_opens_on_it(fitted):
    again = kinopt.KinOpt(fitted.folder)
    assert again.results_dir == fitted.results_dir and again.bundle == fitted.bundle
    assert kinopt.KinOpt(fitted.folder, condition="no such condition").results_dir is None


def test_the_tables_are_those_of_network_readout(fitted):
    expected = network_readout(fitted.results_dir)
    got = fitted.tables()
    assert got.keys() == expected.keys()
    for name in expected:
        pd.testing.assert_frame_equal(got[name], expected[name])
    pd.testing.assert_frame_equal(fitted.activity(), expected["kinase_activity"])
    pd.testing.assert_frame_equal(fitted.contributions(), expected["contributions"])
    pd.testing.assert_frame_equal(fitted.knockouts(), expected["knockout_matrix"])
    pd.testing.assert_frame_equal(fitted.fragile(), expected["target_fragility"])


def test_contributions_of_one_site(fitted):
    table = network_readout(fitted.results_dir)["contributions"]
    site = table["site_id"].dropna().iloc[0]
    expected = table[table["site_id"] == site].reset_index(drop=True)
    pd.testing.assert_frame_equal(fitted.contributions(site), expected)
    with pytest.raises(KeyError, match="not a fitted site"):
        fitted.contributions("Q00000-S-1-phospho")


def test_the_figures_are_drawn_from_the_tables_without_pyplot(fitted):
    backend = matplotlib.get_backend()
    tables = network_readout(fitted.results_dir)
    site = tables["contributions"]["site_id"].dropna().iloc[0]
    for fig in (fitted.plot_activity(top=2), fitted.plot_contributions(site), fitted.plot_knockouts()):
        assert isinstance(fig, Figure)
    assert matplotlib.get_backend() == backend
    lines = fitted.plot_activity(top=2).axes[0].get_lines()
    top = tables["kinase_load"].sort_values("total_load_auc_abs", ascending=False)["kinase"].head(2).tolist()
    assert len(lines) == len(top)
    act = tables["kinase_activity"]
    first = act[act["kinase"] == top[0]].sort_values("time")
    assert list(lines[0].get_ydata()) == list(first["activity"])
    drawn = {line.get_label() for line in fitted.plot_contributions(site).axes[0].get_lines()}
    assert len(drawn) == tables["contributions"].query("site_id == @site")["kinase"].nunique()


# ------------------------------------------------------------------------------------------------ round 2

def test_the_round_2_tables_are_those_of_network_readout(fitted):
    rt = network_readout(fitted.results_dir)
    for method, name in (("load", "kinase_load"), ("edge_load", "edge_load"), ("dominant", "target_dominance"),
                         ("effects", "kinase_activity_summary"), ("bounds", "bound_pressure"),
                         ("quality", "observed_vs_reconstructed"), ("similarity", "curve_similarity"),
                         ("edges", "network_edges")):
        pd.testing.assert_frame_equal(getattr(fitted, method)(), rt[name], obj=method)
    site = rt["edge_load"]["site_id"].dropna().iloc[0]
    for method, name in (("edge_load", "edge_load"), ("dominant", "target_dominance")):
        expected = rt[name][rt[name]["site_id"] == site].reset_index(drop=True)
        pd.testing.assert_frame_equal(getattr(fitted, method)(site), expected, obj=method)
    kinase = rt["kinase_site_detail"]["kinase"].iloc[0]
    expected = rt["kinase_site_detail"][rt["kinase_site_detail"]["kinase"] == kinase].reset_index(drop=True)
    pd.testing.assert_frame_equal(fitted.components(kinase), expected)
    with pytest.raises(KeyError, match="not a kinase"):
        fitted.components("KIN1")


def test_windows_are_time_windows_of_the_runs_times(fitted):
    from kinopt.analysis import load_run, time_windows
    pd.testing.assert_frame_equal(fitted.windows(), time_windows(load_run(fitted.results_dir).time_points))


def test_curves_are_the_observed_and_estimated_sheets(fitted):
    from kinopt.analysis import load_run
    run = load_run(fitted.results_dir)
    curves = fitted.curves()
    assert list(curves.columns) == ["site_id", "gene", "time", "observed", "fitted"]
    assert len(curves) == run.observed.shape[0] * len(run.time_points)
    from kinopt.local.utils.timecols import parse_time_header
    times = [c for c in run.observed.columns if parse_time_header(c) is not None]
    first = curves[curves["site_id"] == curves["site_id"].iloc[0]]
    assert list(first["observed"]) == list(run.observed.iloc[0][times].astype(float))
    assert list(first["fitted"]) == list(run.estimated.iloc[0][times].astype(float))
    assert list(first["time"]) == [float(t) for t in times]
    pd.testing.assert_frame_equal(fitted.curves(curves["site_id"].iloc[0]), first.reset_index(drop=True))


def test_edges_with_min_alpha_and_the_dag(fitted):
    from kinopt.analysis import control_dag, load_run, network_edges
    from kinopt.analysis.readout import add_ids
    rt, run = network_readout(fitted.results_dir), load_run(fitted.results_dir)
    genes = run.run_config["genes"]
    pd.testing.assert_frame_equal(fitted.edges(min_alpha=0.0), rt["network_edges"])
    expected = add_ids(network_edges(run.alpha, rt["knockouts"], rt["target_fragility"], min_alpha=0.5), genes)
    pd.testing.assert_frame_equal(fitted.edges(min_alpha=0.5), expected)
    assert len(fitted.edges(min_alpha=0.5)) < len(rt["network_edges"])
    protein = rt["knockouts"]["protein"].iloc[0]
    pd.testing.assert_frame_equal(fitted.dag(protein), add_ids(control_dag(rt["knockouts"], protein=protein), genes))
    with pytest.raises(KeyError, match="not a protein with a fitted site"):
        fitted.dag("SUBA")


def test_weights_starts_checks_and_dropped(fitted):
    from kinopt.bundle.build import build_tables
    results = api.read_results(fitted.results_dir)
    weights = fitted.weights()
    assert set(weights) == {"alpha", "beta"}
    pd.testing.assert_frame_equal(weights["alpha"], results.sheets["Alpha Values"])
    pd.testing.assert_frame_equal(weights["beta"], results.sheets["Beta Values"])
    pd.testing.assert_frame_equal(fitted.starts(), results.multistart)
    tables = build_tables(fitted.results_dir)[0]
    checks = fitted.checks()
    assert set(checks) == {"constraint_checks", "kkt_conditions", "prediction_check"}
    for name, table in checks.items():
        pd.testing.assert_frame_equal(table, tables[name])
    pd.testing.assert_frame_equal(fitted.dropped(), tables["dropped_kinase_edges"])
    assert len(fitted.dropped()) > 0


def test_check_verify_and_write_tables(fitted, tmp_path, capsys):
    from kinopt.bundle import check_bundle
    pd.testing.assert_frame_equal(fitted.check(), api.validate_study(fitted.folder).checks)
    assert fitted.verify().ok and fitted.verify().errors == check_bundle(fitted.bundle).errors
    out = fitted.write_tables(tmp_path / "tables")
    assert out == tmp_path / "tables" and "readout tables in" in capsys.readouterr().out
    rt = network_readout(fitted.results_dir)
    assert sorted(p.stem for p in out.glob("*.csv")) == sorted(rt)
    pd.testing.assert_frame_equal(pd.read_csv(out / "kinase_load.csv"), rt["kinase_load"], check_dtype=False)


def test_files_the_run_did_not_write_name_the_setting(fitted):
    with pytest.raises(FileNotFoundError, match="fit_analysis = true"):
        fitted.page()
    with pytest.raises(FileNotFoundError, match="report = true"):
        fitted.report_page()
    # the constraint checks of every run draw these two; plots and fit_analysis add the others
    assert set(fitted.figures()) == {"constraint_residuals", "observed_range"}


def test_page_figures_and_report_are_the_files_the_run_wrote(tmp_path):
    shutil.copytree(STUDY, tmp_path / "s")
    k = kinopt.KinOpt(tmp_path / "s").fit(n_jobs=1, quiet=True)
    root = k.results_dir
    assert k.page() == root / "General" / "sankey.html" and k.report_page() == root / "report.html"
    figures = k.figures()
    assert {"General/Goodness_of_Fit", "General/kld", "General/multistart_fun_vs_rank_runtime"} <= set(figures)
    assert all(p.is_file() and p.suffix == ".png" for p in figures.values())
    assert sorted(figures.values()) == sorted(p for p in root.rglob("*.png") if p.relative_to(root).parts[0] != "study")


def test_no_method_switches_the_backend(fitted):
    import subprocess
    import sys
    # kinopt.fitanalysis and kinopt.local.exporter.plotout switch the backend when imported; nothing here may import them
    code = ("import sys, matplotlib; matplotlib.use('svg'); import kinopt; k = kinopt.KinOpt(sys.argv[1])\n"
            "k.load(); k.checks(); k.curves(); k.plot_activity(); k.plot_knockouts()\n"
            "for f in (k.page, k.figures, k.report_page):\n"
            "    try: f()\n"
            "    except FileNotFoundError: pass\n"
            "bad = [m for m in sys.modules if m.startswith(('kinopt.fitanalysis', 'kinopt.local.exporter.plotout'))]\n"
            "print(bad, matplotlib.get_backend()); assert not bad and matplotlib.get_backend() == 'svg'")
    run = subprocess.run([sys.executable, "-c", code, str(fitted.folder)], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 0, run.stdout + run.stderr
