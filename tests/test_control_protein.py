"""The control graph has no built-in protein: the user names one (``control_protein``), or its table is empty."""
import pandas as pd
import pytest

from kinopt import api
from kinopt.analysis import control_dag
from kinopt.bundle import check_bundle
from kinopt.inputs import InputError
from test_api import write_project
from test_kinase_data_fallback import bundle_manifest, bundle_table


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    proj = write_project(tmp_path_factory.mktemp("control"))
    return api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, n_jobs=1, n_starts=2)


def run(cfg, name, **settings):
    result = api.run(cfg.replace(results_dir=cfg.results_dir.parent / name, **settings), quiet=True)
    assert check_bundle(result.bundle).ok
    items = {s["item"] for s in bundle_manifest(result.bundle)["skipped"]}
    return result, bundle_table(result.bundle, "control_dag"), "rows of table control_dag" in items


def test_the_named_protein_is_used_and_nothing_is_assumed(cfg):
    result, table, skipped = run(cfg, "none")
    assert table.empty and "source" in table and skipped
    alpha = pd.read_excel(result.workbook, sheet_name="Alpha Values")
    shared = alpha[alpha.duplicated("Site ID", keep=False)].iloc[0]  # a site with several kinases
    _, by_accession, skipped = run(cfg, "accession", control_protein=shared["Gene"])
    assert not by_accession.empty and not skipped
    assert set(by_accession.loc[by_accession["source_kind"] == "protein", "source"]) == {shared["Gene"]}
    _, by_symbol, _ = run(cfg, "symbol", control_protein=shared["Gene Symbol"])
    pd.testing.assert_frame_equal(by_symbol, by_accession)


def test_an_unknown_or_ambiguous_protein_stops_before_the_fit(cfg):
    with pytest.raises(InputError, match="'NOPE' has no fitted site"):
        api.run(cfg.replace(control_protein="NOPE"), quiet=True)
    with pytest.raises(InputError, match="symbol of several: A1, A2"):
        api._control_protein("G", {"A1", "A2"}, {"A1": "G", "A2": "G"})
    assert cfg.replace(control_protein=" ").control_protein is None


def test_the_function_needs_a_protein():
    with pytest.raises(TypeError, match="protein"):
        control_dag(pd.DataFrame())
