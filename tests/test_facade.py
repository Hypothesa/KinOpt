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
