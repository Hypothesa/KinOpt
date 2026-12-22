"""Kinases with incomplete data (issue #22): one test per case, on invented curves made with known weights."""
import json

import numpy as np
import pandas as pd
import pytest

from kinopt import api
from kinopt.bundle import check_bundle
from kinopt.examples import ACCESSIONS
from kinopt.inputs import InputError
from tests.test_kinase_data_fallback import bundle_manifest, bundle_table
from tests.test_study_folder import FAST, MECHANISM, write_study

TIMES = [0, 0.5, 4, 24]  # hours
MINUTES = [0, 30, 240, 1440]
CURVES = {"ZK": [1, 2.4, 1.7, 0.8], "AK": [1, 0.6, 1.5, 2.2], "MK": [1, 1.3, 0.5, 1.1]}  # the activities
SHARES = {("SUB1", "S", 10): {"ZK": 0.7, "AK": 0.3}, ("SUB2", "S", 20): {"MK": 1.0},
          ("SUB3", "T", 30): {"AK": 0.5, "MK": 0.2, "ZK": 0.3}}
#: Two phosphosites per kinase whose mean is its activity: true beta 0.5 and 0.5.
WOBBLE = np.array([0, 0.3, -0.2, 0.25])
AK, MK, ZK = (ACCESSIONS[g] for g in ("AK", "MK", "ZK"))
FIT = {**FAST, "n_starts": 6}


def study(root, protein=("ZK", "AK", "MK"), sites=(), one_site=(), baseline=None, drive=None):
    """A study whose sites are exact mixtures; the kinases' own data are chosen per kinase."""
    def row(gene, values, **site):
        return {"protein": ACCESSIONS[gene], "gene": gene, **site, **dict(zip(TIMES, values))}
    prot = pd.DataFrame([row("SUB1", [1, 1.1, 1.2, 1.3]), *(row(k, CURVES[k]) for k in protein)])  # SUB1 is no kinase
    ptm = []
    for (gene, residue, position), shares in SHARES.items():
        b = (baseline or {}).get(gene, 0.0)
        y = b + (1 - b) * sum(a * np.array(CURVES[k]) for k, a in shares.items())
        ptm.append(row(gene, y, residue=residue, position=position, ptm="phospho"))
    for k in sites:
        for position, sign in ((100, 1), (200, -1)):
            ptm.append(row(k, np.array(CURVES[k]) + sign * WOBBLE, residue="S", position=position, ptm="phospho"))
    for k in one_site:
        ptm.append(row(k, CURVES[k], residue="S", position=100, ptm="phospho"))
    return write_study(root, prot=prot, ptm=pd.DataFrame(ptm), mechanism=MECHANISM + (drive or ""))


def drive(kinase=AK, values=None, kind="pchip", extra=""):
    """The declared drive of one kinase: its true activity at the study's times (minutes)."""
    values = CURVES["AK"] if values is None else values
    return (f'\n[[inputs]]\nid = "kinase_drive"\nkind = "{kind}"\nknots = {MINUTES}\nvalues = {list(map(float, values))}\n'
            f'kinases = ["{kinase}"]\nsource = "invented"\n{extra}')


def sheets(result):
    return api.read_results(result.results_dir).sheets


def assert_shares(result, sites=SHARES):
    a = sheets(result)["Alpha Values"].set_index(["Gene Symbol", "Kinase Symbol"])["Alpha"]
    for (gene, _, _), shares in sites.items():
        for kinase, share in shares.items():
            assert a[(gene, kinase)] == pytest.approx(share, abs=0.01), (gene, kinase)


def status(result):
    return bundle_table(result.bundle, "regulator_weights").groupby("kinase")["beta_status"].agg(set).to_dict()


# ------------------------------------------------------------------------------------- one test per row of the table

def test_phosphosites_only(tmp_path):
    """Scenario A: alpha and beta are fitted."""
    result = api.run_study(study(tmp_path / "s", protein=(), sites=("ZK", "AK", "MK")), **FIT)
    assert_shares(result)
    assert sheets(result)["Beta Values"]["Beta"].tolist() == pytest.approx([0.5] * 6, abs=0.02)
    assert status(result) == {k: {"fitted"} for k in (AK, MK, ZK)}


def test_protein_only(tmp_path):
    """Scenario B: alpha is fitted; beta is 1 by its constraint, and no unmeasured site gets one."""
    result = api.run_study(study(tmp_path / "s"), **FIT)
    assert_shares(result)
    beta = sheets(result)["Beta Values"]
    assert beta["Beta"].tolist() == pytest.approx([1.0] * 3) and beta["Psite"].isna().all()
    assert status(result) == {k: {"fixed_single_series"} for k in (AK, MK, ZK)}
    assert set(beta["Status"]) == {"fixed_single_series"}


def test_one_phosphosite_only_is_not_a_fitted_beta(tmp_path):
    result = api.run_study(study(tmp_path / "s", protein=("ZK", "MK"), one_site=("AK",)), **FIT)
    assert_shares(result)
    assert status(result)[AK] == {"fixed_single_series"}
    assert {k["kinase"]: k["data"] for k in bundle_manifest(result.bundle)["kinase_data"]["kinases_with_data"]}[AK] == "phosphosites"


def test_different_cases_in_one_study(tmp_path):
    result = api.run_study(study(tmp_path / "s", protein=("ZK",), sites=("MK",), drive=drive()), **FIT)
    assert_shares(result)
    assert status(result) == {ZK: {"fixed_single_series"}, MK: {"fitted"}, AK: {"declared_drive"}}


def test_no_data_and_no_drive_follows_the_fallback(tmp_path):
    result = api.run_study(study(tmp_path / "s", protein=("ZK", "MK")), **FIT)
    data = bundle_manifest(result.bundle)["kinase_data"]
    assert [k["kinase"] for k in data["kinases_without_data"]] == [AK] and data["declared_drives"] == []
    assert AK not in status(result)


# ---------------------------------------------------------------------------------------------------- declared drive

def test_a_declared_drive_is_the_series_of_a_kinase_without_data(tmp_path):
    root = study(tmp_path / "s", protein=("ZK", "MK"), drive=drive())
    report = api.validate_study(root)
    assert report.ok and report.checks.set_index("check").loc["declared kinase drives", "count"] == 1
    result = api.run_study(root, **FIT)
    assert_shares(result)
    out = sheets(result)
    assert not out["Alpha Values"]["Conditional"].any() and out["Dropped Kinase Edges"].empty
    assert check_bundle(result.bundle).ok
    manifest = bundle_manifest(result.bundle)
    data = manifest["kinase_data"]
    assert data["dropped_edges"] == data["kinases_without_data"] == data["conditional_sites"] == []
    assert AK not in {k["kinase"] for k in data["kinases_with_data"]}
    d, = data["declared_drives"]
    assert (d["kinase"], d["gene"], d["kind"], d["source"], d["scale_factor"], d["reference_min"]) == (
        AK, "AK", "pchip", "invented", 1.0, 0.0)
    assert d["values"] == pytest.approx(CURVES["AK"])
    assert "declared_drives" in {w["code"] for w in manifest["warnings"]}


def test_the_drive_is_used_with_every_fallback(tmp_path):
    root = study(tmp_path / "s", protein=("ZK", "MK"), drive=drive())
    for fallback in ("error", "drop_sites"):
        result = api.run_study(root, results_dir=tmp_path / fallback, kinase_data_fallback=fallback, **FIT)
        assert_shares(result)


def test_the_scale_of_a_drive_does_not_matter(tmp_path):
    three = study(tmp_path / "s", protein=("ZK", "MK"), drive=drive(values=3 * np.array(CURVES["AK"])))
    result = api.run_study(three, **FIT)
    assert_shares(result)
    assert bundle_manifest(result.bundle)["kinase_data"]["declared_drives"][0]["scale_factor"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("entry, message", [
    (drive(values=[0, 1, 2, 3]), "at the reference time"),
    (drive(values=[1, -1, 2, 3]), "negative"),
    ('\n[[inputs]]\nid = "kinase_drive"\nkind = "kinopt_activity"\n', "kinopt_activity"),
    ('\n[[inputs]]\nid = "kinase_drive"\nkind = "expr"\nvalue = "__import__(\'os\')"\ngrid = [0, 1]\n', "not allowed"),
    ('\n[[inputs]]\nid = "kinase_drive"\nkind = "expr"\nvalue = "x + 1"\ngrid = [0, 1]\n', "only read t"),
    ('\n[[inputs]]\nid = "kinase_drive"\nkind = "expr"\nvalue = "1 + 1 / (t - 30)"\ngrid = [0, 1]\n', "t = 30"),
    (drive().replace("values = [1.0, ", "values = ["), "3 values for 4 knots"),
    (drive().replace(str(MINUTES), "[0, 30, 240, 300]").replace('kind = "pchip"', 'kind = "pchip"\nextrapolate = "baseline"'), "last knot"),
])
def test_a_drive_that_cannot_be_used_stops_the_run(tmp_path, entry, message):
    root = study(tmp_path / "s", protein=("ZK", "MK"), drive=entry)
    with pytest.raises(InputError, match=message):
        api.run_study(root, **FIT)
    assert message.split()[0] in " ".join(api.validate_study(root).errors["detail"])


def test_measured_data_are_kept_and_the_unused_drive_is_reported(tmp_path):
    plain = api.run_study(study(tmp_path / "a"), **FIT)
    both = study(tmp_path / "b", drive=drive(values=[1, 5, 5, 5]))
    result = api.run_study(both, **FIT)
    pd.testing.assert_frame_equal(sheets(plain)["Alpha Values"], sheets(result)["Alpha Values"])
    data = bundle_manifest(result.bundle)["kinase_data"]
    assert data["declared_drives"] == [] and data["drives_not_used"] == [AK]
    row = api.validate_study(both).checks.set_index("check").loc["declared drives not used"]
    assert row["status"] == "warning" and AK in row["detail"]
    # an entry KinOpt could not read does not matter if no kinase needs it
    api.run_study(study(tmp_path / "c", drive='\n[[inputs]]\nid = "kinase_drive"\nkind = "kinopt_activity"\n'), **FIT)


def test_drive_kinds_are_evaluated_as_phoskintime_does():
    from scipy.interpolate import PchipInterpolator
    from kinopt.inputs.drive import drive_series
    t = [0, 10, 30, 60, 100]
    base = {"id": "kinase_drive", "reference_min": 0.0}
    knots, values = [0, 20, 60], [2.0, 4.0, 1.0]
    table, factor = drive_series({**base, "kind": "table", "knots": knots, "values": values}, "K", t)
    assert factor == 0.5 and table == pytest.approx([1, 1.5, 0.5 * 3.25, 0.5, 0.5])
    pchip, _ = drive_series({**base, "kind": "pchip", "knots": knots, "values": {"K": values}}, "K", t)
    assert pchip == pytest.approx([*(PchipInterpolator(knots, values)(t[:4]) / 2), 0.5])
    expr, _ = drive_series({**base, "kind": "expr", "grid": [0, 1],
                            "value": "if_else(t < 30, 1 + t^2, max(clip(t, 0, 50), sqrt(4)) - -1)"}, "K", t)
    assert expr == pytest.approx([1, 101, 31, 51, 51])


def test_a_kinase_acting_on_its_own_measured_site_is_flagged(tmp_path):
    from kinopt.examples import write_network
    root = study(tmp_path / "s", protein=("ZK", "MK"), one_site=("AK",))
    for f in (root / "network").iterdir():
        f.unlink()
    (root / "network").rmdir()
    write_network(root / "network", [("SUB1", "S_10", "ZK,AK"), ("AK", "S_100", "AK,ZK")])
    result = api.run_study(root, **FIT)
    assert bundle_manifest(result.bundle)["kinase_data"]["own_site_edges"] == [
        {"source_id": AK, "target_id": f"{AK}-S-100-phospho"}]
    assert "kinases acting on their own fitted site" in set(api.validate_study(root).checks["check"])


# ---------------------------------------------------------------------------------------------------- baseline share

def test_the_baseline_share_is_recovered(tmp_path):
    root = study(tmp_path / "s", baseline={"SUB1": 0.4})
    result = api.run_study(root, baseline_share=True, **FIT)
    assert_shares(result)  # the kinases' shares are those of the part that is not baseline, and sum to 1
    alpha = sheets(result)["Alpha Values"]
    b = alpha.groupby("Gene Symbol")["Baseline Share"].first()
    assert b["SUB1"] == pytest.approx(0.4, abs=0.01)
    assert b[["SUB2", "SUB3"]].tolist() == pytest.approx([0, 0], abs=0.01)
    assert alpha.groupby("Gene")["Alpha"].sum().tolist() == pytest.approx([1] * 3, abs=1e-12)
    estimated = sheets(result)["Estimated"]
    assert estimated["0"].tolist() == pytest.approx([1] * 3, abs=1e-9)  # still 1 where every series is 1
    np.testing.assert_allclose(estimated[["0", "30", "240", "1440"]], sheets(result)["Observed"][["0", "30", "240", "1440"]], atol=1e-3)


def test_the_bundle_of_a_baseline_run(tmp_path):
    result = api.run_study(study(tmp_path / "s", baseline={"SUB1": 0.4}), baseline_share=True, **FIT)
    assert check_bundle(result.bundle).ok
    manifest = bundle_manifest(result.bundle)
    assert manifest["baseline_share"]["fitted"] and manifest["baseline_share"]["high_sites"] == []
    weights, betas = bundle_table(result.bundle, "edge_weights"), bundle_table(result.bundle, "regulator_weights")
    assert set(weights["kinase"]) == set(betas["kinase"]) == {AK, MK, ZK}  # the baseline is not a kinase
    assert weights.groupby("gene")["baseline_share"].first()["SUB1"] == pytest.approx(0.4, abs=0.01)
    assert bundle_table(result.bundle, "reconstruction")["reproduced"].all()
    assert bundle_table(result.bundle, "multistart").set_index("selected").loc[True, "accepted"]
    # A reader of the starts finds the layout and the numbers of the workbook (PhosKinTime checks both).
    npz = np.load(next(result.results_dir.rglob("multistart_params.npz")))
    out = sheets(result)
    row = npz["params"][list(npz["start_id"]).index(result.selected_start)]
    np.testing.assert_allclose(row, [*out["Alpha Values"]["Alpha"], *out["Beta Values"]["Beta"]], atol=1e-14)
    assert npz["baseline_share"].shape == (FIT["n_starts"], 3)
    ko = bundle_table(result.bundle, "knockouts").set_index(["gene", "kinase"])
    assert ko.loc[("SUB2", MK), "knockout_peak_abs"] == pytest.approx(0, abs=0.01)
    assert bundle_table(result.bundle, "observed_vs_reconstructed")["perp_dist"].max() < 1e-3


def test_a_site_that_never_changes_is_flagged(tmp_path):
    root = study(tmp_path / "s", baseline={"SUB1": 1.0})
    result = api.run_study(root, baseline_share=True, **FIT)
    alpha = sheets(result)["Alpha Values"]
    assert alpha.groupby("Gene Symbol")["Baseline High"].first().to_dict() == {"SUB1": True, "SUB2": False, "SUB3": False}
    assert alpha.groupby("Gene")["Alpha"].sum().tolist() == pytest.approx([1] * 3)
    manifest = bundle_manifest(result.bundle)
    assert manifest["baseline_share"]["high_sites"] == [f"{ACCESSIONS['SUB1']}-S-10-phospho"]
    assert "baseline_high" in {w["code"] for w in manifest["warnings"]}
    assert check_bundle(result.bundle).ok


def test_the_baseline_is_off_by_default_and_has_its_limits(tmp_path):
    root = study(tmp_path / "s")
    result = api.run_study(root, **FIT)
    assert not result.config.baseline_share and "Baseline Share" not in sheets(result)["Alpha Values"]
    manifest = bundle_manifest(result.bundle)
    assert manifest["baseline_share"] == {"fitted": False}
    assert bundle_table(result.bundle, "edge_weights")["baseline_share"].isna().all()
    assert "baseline_share" not in np.load(next(result.results_dir.rglob("multistart_params.npz")))
    for bad in (dict(scaling_method="min_max"), dict(alpha_prior=tmp_path, alpha_prior_strength=1.0)):
        with pytest.raises(ValueError, match="baseline_share"):
            result.config.replace(baseline_share=True, **bad)


def test_the_baseline_option_of_the_command_line(tmp_path):
    from kinopt.cli import main
    root = study(tmp_path / "s", baseline={"SUB1": 0.4})
    assert main(["run", str(root), "--baseline-share", "--n-starts", "2", "--no-plots", "--no-fit-analysis", "--no-report"]) == 0
    assert json.loads((root / "results_kinopt" / "run_config.json").read_text())["config"]["baseline_share"] is True
