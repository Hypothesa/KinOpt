"""Kinases without data: drop (default), error, drop_sites, and the deprecated estimate_missing_kinases."""
import io
import json
import zipfile

import pandas as pd
import pytest

from kinopt import api
from kinopt.bundle import check_bundle
from kinopt.examples import ACCESSIONS, write_network
from kinopt.inputs import InputError
from kinopt.local.config.constants import parse_args_namespace
from tests.test_api import write_project
from tests.test_study_folder import EDGES, FAST, tables, write_study

AK, MK, ZK = (ACCESSIONS[g] for g in ("AK", "MK", "ZK"))
SITE = {g: f"{ACCESSIONS[g]}-{s}-phospho" for g, s in (("SUB1", "S-10"), ("SUB2", "S-20"), ("SUB3", "T-30"))}


def study_without(tmp_path, *kinases, name="study"):
    """The invented study with the series of some kinases removed."""
    prot, ptm = tables()
    return write_study(tmp_path / name, prot=prot[~prot["gene"].isin(kinases)], ptm=ptm)


def bundle_table(path, name):
    with zipfile.ZipFile(path) as z:
        member = next(n for n in z.namelist() if n.endswith(f"tables/{name}.parquet"))
        return pd.read_parquet(io.BytesIO(z.read(member)))


def bundle_manifest(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read(min((n for n in z.namelist() if n.endswith("manifest.json")), key=len)))


def alphas(sheets):
    return sheets["Alpha Values"].set_index(["Gene", "Psite", "Kinase"])["Alpha"]


def test_drop_keeps_the_site_with_its_other_kinases(tmp_path):
    result = api.run_study(study_without(tmp_path, "AK"), **FAST)
    assert result.config.kinase_data_fallback == "drop"
    sheets = api.read_results(result.results_dir).sheets
    a = sheets["Alpha Values"]
    assert AK not in set(a["Kinase"]) and set(a["Gene"]) == {ACCESSIONS[g] for g in SITE}
    # the weights are flagged, not only the sites
    assert a.set_index("Gene")["Conditional"].groupby("Gene").first().to_dict() == {
        ACCESSIONS["SUB1"]: True, ACCESSIONS["SUB2"]: False, ACCESSIONS["SUB3"]: True}
    assert a.groupby("Gene")["Alpha"].sum().tolist() == pytest.approx([1.0] * 3)
    lost = sheets["Dropped Kinase Edges"]
    assert set(lost["Kinase"]) == {AK} and set(lost["Site ID"]) == {SITE["SUB1"], SITE["SUB3"]}

    assert check_bundle(result.bundle).ok
    m = bundle_manifest(result.bundle)
    data = m["kinase_data"]
    assert data == json.loads((result.results_dir / "run_config.json").read_text())["kinase_data"]
    assert data["fallback"] == "drop" and m["config"]["kinase_data_fallback"] == "drop"
    assert [k["kinase"] for k in data["kinases_without_data"]] == [AK]
    assert {(e["source_id"], e["target_id"]) for e in data["dropped_edges"]} == {(AK, SITE["SUB1"]), (AK, SITE["SUB3"])}
    assert {s["site_id"]: s["remaining_kinases"] for s in data["conditional_sites"]} == {
        SITE["SUB1"]: [ZK], SITE["SUB3"]: sorted([MK, ZK])}
    assert data["sites_without_kinase"] == data["sites_dropped"] == []
    assert {"kinases_without_data", "conditional_weights"} <= {w["code"] for w in m["warnings"]}
    weights = bundle_table(result.bundle, "edge_weights")
    assert set(weights.loc[weights["conditional"], "site_id"]) == {SITE["SUB1"], SITE["SUB3"]}
    starts = bundle_table(result.bundle, "multistart_parameters")
    alpha = starts[starts["parameter"] == "alpha"]
    assert set(alpha.loc[alpha["conditional"].astype(bool), "site_id"]) == {SITE["SUB1"], SITE["SUB3"]}
    assert starts.loc[starts["parameter"] == "beta", "conditional"].isna().all()
    dropped = bundle_table(result.bundle, "dropped_kinase_edges")
    assert len(dropped) == 2
    # the symbol of a kinase without any series comes from the network
    assert dropped["kinase_gene"].tolist() == ["AK", "AK"] == [k["gene"] for k in data["kinases_without_data"]] * 2
    assert sorted(dropped["gene"]) == ["SUB1", "SUB3"]

    # the fit is the one of a network that never had these edges
    other = study_without(tmp_path, "AK", name="other")
    for f in (other / "network").iterdir():
        f.unlink()
    (other / "network").rmdir()
    write_network(other / "network", [(g, p, ",".join(k for k in ks.split(",") if k != "AK")) for g, p, ks in EDGES])
    same = api.read_results(api.run_study(other, **FAST).results_dir).sheets
    pd.testing.assert_series_equal(alphas(sheets), alphas(same), check_exact=True)


def test_a_site_that_loses_its_only_kinase_is_not_fitted_and_listed(tmp_path):
    study = study_without(tmp_path, "MK")
    report = api.validate_study(study)
    assert report.ok and list(report.skipped["GeneID"]) == [ACCESSIONS["SUB2"]]
    result = api.run_study(study, **FAST)
    sheets = api.read_results(result.results_dir).sheets
    assert ACCESSIONS["SUB2"] not in set(sheets["Alpha Values"]["Gene"])
    lost = sheets["Dropped Kinase Edges"].set_index("Site ID")["Site Fitted"]
    assert not lost[SITE["SUB2"]] and lost[SITE["SUB3"]]
    data = bundle_manifest(result.bundle)["kinase_data"]
    assert data["sites_without_kinase"] == [SITE["SUB2"]]
    assert [s["site_id"] for s in data["conditional_sites"]] == [SITE["SUB3"]]
    prot, ptm = tables()  # only a protein that is no kinase
    none = write_study(tmp_path / "none", prot=prot[prot["gene"] == "AK"].assign(protein=ACCESSIONS["SUB1"], gene="SUB1"), ptm=ptm)
    with pytest.raises(InputError, match="kinase with data"):
        api.run_study(none, **FAST)


def test_error_stops_and_drop_sites_drops_whole_sites(tmp_path):
    study = study_without(tmp_path, "AK")
    assert api.validate_study(study).ok
    (study / "kinopt.toml").write_text('[kinopt]\nkinase_data_fallback = "error"\n')
    assert "kinase without series" in set(api.validate_study(study).errors["check"])
    with pytest.raises(InputError, match=AK):
        api.run_study(study, **FAST)
    # One site is left: the weighted loss needs sites that differ.
    with pytest.raises(InputError, match="needs sites that differ"):
        api.run_study(study, kinase_data_fallback="drop_sites", **FAST)
    result = api.run_study(study, kinase_data_fallback="drop_sites", loss_type="base", **FAST)
    a = api.read_results(result.results_dir).sheets["Alpha Values"]
    assert set(a["Gene"]) == {ACCESSIONS["SUB2"]} and not a["Conditional"].any()
    data = bundle_manifest(result.bundle)["kinase_data"]
    assert data["sites_dropped"] == sorted([SITE["SUB1"], SITE["SUB3"]]) and data["conditional_sites"] == []
    assert len(data["dropped_edges"]) == 5  # every edge of both sites
    with pytest.raises(ValueError, match="not supported"):
        api.run_study(study, kinase_data_fallback="ignore", **FAST)


def test_all_kinases_with_data_drop_nothing(tmp_path):
    result = api.run_study(study_without(tmp_path), **FAST)
    assert check_bundle(result.bundle).ok
    data = bundle_manifest(result.bundle)["kinase_data"]
    assert data["kinases_without_data"] == data["dropped_edges"] == data["conditional_sites"] == []
    assert bundle_table(result.bundle, "dropped_kinase_edges").empty


def test_estimate_missing_kinases_is_a_deprecated_alias(tmp_path):
    cfg = write_project(tmp_path) / "config.toml"
    new = 'kinase_data_fallback = "drop"\n'
    text = cfg.read_text()
    assert new in text and api.load_config(cfg).kinase_data_fallback == "drop"
    for old, meant in (("true", "error"), ("false", "drop_sites")):
        cfg.write_text(text.replace(new, f"estimate_missing_kinases = {old}\n"))
        with pytest.warns(FutureWarning, match="kinase_data_fallback"):
            config = api.load_config(cfg)
        assert config.kinase_data_fallback == meant and config.estimate_missing_kinases is None
        with pytest.warns(FutureWarning):
            assert parse_args_namespace(["--config", str(cfg)]).kinase_data_fallback == meant
        # either name given by the caller replaces the one of the file
        assert api.load_config(cfg, kinase_data_fallback="drop").kinase_data_fallback == "drop"
        assert parse_args_namespace(["--config", str(cfg), "--kinase_data_fallback", "drop"]).kinase_data_fallback == "drop"
        # a run_config.json of an older version rebuilds as it ran
        record = {k: v for k, v in config.to_dict().items() if k != "kinase_data_fallback"}
        with pytest.warns(FutureWarning):
            assert api.RunConfig(**record, estimate_missing_kinases=old == "true").kinase_data_fallback == meant
        with pytest.warns(FutureWarning):
            assert config.replace(estimate_missing_kinases=old != "true").kinase_data_fallback != meant
    cfg.write_text(text)
    with pytest.warns(FutureWarning):
        assert parse_args_namespace(["--config", str(cfg), "--estimate_missing_kinases", "no"]).kinase_data_fallback == "drop_sites"
    cfg.write_text(text.replace(new, new + "estimate_missing_kinases = true\n"))
    with pytest.raises(ValueError, match="disagree"):
        api.load_config(cfg)


def test_a_kinase_with_only_phosphosites_has_data(tmp_path):
    """The ecosystem's definition: the protein or any phosphosite; the bundle says which."""
    prot, ptm = tables()
    def own_site(g):
        return ptm[ptm["gene"] == "SUB1"].assign(protein=ACCESSIONS[g], gene=g, position=99)
    study = write_study(tmp_path / "study", prot=prot[prot["gene"] != "AK"], ptm=pd.concat([ptm, own_site("AK"), own_site("ZK")]))
    result = api.run_study(study, **FAST)
    assert check_bundle(result.bundle).ok
    data = bundle_manifest(result.bundle)["kinase_data"]
    assert data["kinases_without_data"] == data["dropped_edges"] == []
    assert {k["kinase"]: k["data"] for k in data["kinases_with_data"]} == {AK: "phosphosites", ZK: "both", MK: "protein"}
    assert AK in set(api.read_results(result.results_dir).sheets["Alpha Values"]["Kinase"])
