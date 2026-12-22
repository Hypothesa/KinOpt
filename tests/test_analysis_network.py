"""kinopt.analysis.network: hand-checkable activities, contributions, reconstructions, knockouts and summaries."""
import numpy as np
import pandas as pd
import pytest

from kinopt.analysis import (auc, bound_pressure, contributions, control_dag, edge_load, kinase_activity,
                             kinase_activity_summary, kinase_load, kinase_site_detail, knockout_matrix, knockouts,
                             network_edges, network_nodes, observed_vs_reconstructed, reconstruction,
                             target_dominance, target_fragility, time_windows)
from kinopt.analysis.network import apply_transform

T = [0.0, 1.0, 2.0, 4.0]
TN = np.array(T) / (4.0 + 1e-12)  # normalized time of the AUCs
X = ["0", "1", "2", "4"]

# a_KA = 1 * [1, 2, 3, 4] + 2 * [0, 1, 0, 1] = [1, 4, 3, 6];  a_KB = -0.5 * [2, 2, 2, 2] = [-1, -1, -1, -1]
A_KA = np.array([1.0, 4.0, 3.0, 6.0])
A_KB = np.array([-1.0, -1.0, -1.0, -1.0])


@pytest.fixture
def data():
    input1 = pd.DataFrame({"GeneID": ["KA", "KA", "KB", "G1", "G1", "G2"],
                           "Psite": [np.nan, "S10", np.nan, "S1", "Y5", "T3"],
                           "0": [1, 0, 2, 0.1, 1, 0], "1": [2, 1, 2, 0.2, 4, 0],
                           "2": [3, 0, 2, 0.1, 3, 0], "4": [4, 1, 2, 0.5, 6, 0]})
    beta = pd.DataFrame({"Kinase": ["KA", "KA", "KB"], "Psite": [np.nan, "S10", np.nan], "Beta": [1.0, 2.0, -0.5]})
    alpha = pd.DataFrame({"Gene": ["G1", "G1", "G1", "G2"], "Psite": ["S1", "S1", "Y5", "T3"],
                          "Kinase": ["KA", "KB", "KA", "KB"], "Alpha": [0.25, 0.75, 1.0, 1.0]})
    observed = pd.DataFrame({"GeneID": ["G1", "G1", "G2"], "Psite": ["S1", "Y5", "T3"],
                             "0": [0.1, 1, 0], "1": [0.2, 4, 0], "2": [0.1, 3, 0], "4": [0.5, 6, 0]})
    return alpha, beta, input1, observed


def _curve(df, value, **keys):
    sel = np.ones(len(df), dtype=bool)
    for k, v in keys.items():
        sel &= (df[k] == v).to_numpy()
    return df.loc[sel].sort_values("time")[value].to_numpy()


def test_kinase_activity_is_beta_weighted_sum(data):
    _, beta, input1, _ = data
    act = kinase_activity(beta, input1, T)
    assert list(act.columns) == ["kinase", "time", "activity"]
    assert act.shape == (8, 3)
    np.testing.assert_allclose(_curve(act, "activity", kinase="KA"), A_KA)
    np.testing.assert_allclose(_curve(act, "activity", kinase="KB"), A_KB)


def test_contributions_equal_alpha_times_activity(data):
    alpha, beta, input1, _ = data
    c = contributions(alpha, beta, input1, T)
    assert list(c.columns) == ["protein", "psite", "kinase", "time", "contribution"]
    assert c.shape == (16, 5)
    np.testing.assert_allclose(_curve(c, "contribution", protein="G1", psite="S1", kinase="KA"), 0.25 * A_KA)
    np.testing.assert_allclose(_curve(c, "contribution", protein="G1", psite="S1", kinase="KB"), 0.75 * A_KB)
    np.testing.assert_allclose(_curve(c, "contribution", protein="G2", psite="T3", kinase="KB"), A_KB)


def test_contributions_sum_to_unclipped_reconstruction(data):
    alpha, beta, input1, observed = data
    c = contributions(alpha, beta, input1, T)
    summed = c.groupby(["protein", "psite", "time"], as_index=False)["contribution"].sum()
    rec = reconstruction(alpha, beta, input1, T, transform="none")
    merged = summed.merge(rec, on=["protein", "psite", "time"])
    assert len(merged) == 12
    np.testing.assert_allclose(merged["contribution"], merged["value_reconstructed"])

    clipped = reconstruction(alpha, beta, input1, T, observed=observed, transform="clip")
    assert list(clipped.columns) == ["protein", "psite", "time", "value_reconstructed", "value_observed"]
    expected = np.maximum(0.25 * A_KA + 0.75 * A_KB, 0.0)  # [0, 0.25, 0, 0.75]
    np.testing.assert_allclose(_curve(clipped, "value_reconstructed", protein="G1", psite="S1"), expected)
    np.testing.assert_allclose(_curve(clipped, "value_observed", protein="G1", psite="Y5"), [1, 4, 3, 6])
    assert (_curve(clipped, "value_reconstructed", protein="G2", psite="T3") == 0).all()


def test_softplus_is_stable_and_unknown_transform_raises():
    np.testing.assert_allclose(apply_transform([1000.0, -1000.0, 0.0], "softplus"), [1000.0, 0.0, np.log(2.0)])
    assert np.isnan(apply_transform([np.nan], "clip")[0])
    with pytest.raises(ValueError):
        apply_transform([1.0], "relu")


def test_auc_uses_normalized_time_by_default():
    assert auc([1, 1, 1, 1], T) == pytest.approx(1.0)
    assert auc([1, 1, 1, 1], T, normalize_time=False) == pytest.approx(4.0)


def test_knockout_of_only_kinase_without_renormalisation(data):
    alpha, beta, input1, _ = data
    ko = knockouts(alpha, beta, input1, T, renormalize=False)
    expected_cols = ["protein", "psite", "kinase", "renormalize_alpha", "baseline_auc_abs", "baseline_peak_abs",
                     "knockout_auc_abs", "knockout_peak_abs", "delta_auc", "delta_peak", "delta_auc_abs",
                     "delta_peak_abs", "ko_rank_site"]
    assert list(ko.columns) == expected_cols
    assert len(ko) == 4
    r = ko[(ko["protein"] == "G1") & (ko["psite"] == "Y5")].iloc[0]
    base = np.trapezoid(np.abs(A_KA), TN) if hasattr(np, "trapezoid") else np.trapz(np.abs(A_KA), TN)
    assert r["baseline_auc_abs"] == pytest.approx(base)
    assert r["knockout_auc_abs"] == 0.0
    assert r["delta_auc"] == pytest.approx(-base)
    assert r["delta_peak"] == pytest.approx(-6.0)
    assert r["delta_auc_abs"] == pytest.approx(base)  # legacy sign: baseline - knockout


def test_knockout_renormalisation(data):
    alpha, beta, input1, _ = data
    on = knockouts(alpha, beta, input1, T, renormalize=True)
    off = knockouts(alpha, beta, input1, T, renormalize=False)

    def row(ko):
        return ko[(ko["protein"] == "G1") & (ko["psite"] == "S1") & (ko["kinase"] == "KA")].iloc[0]

    # remaining alpha of KB: 0.75 -> 1.0 with renormalisation; curve |-alpha| over normalized time [0, 1)
    assert row(on)["knockout_auc_abs"] == pytest.approx(1.0)
    assert row(off)["knockout_auc_abs"] == pytest.approx(0.75)
    assert row(on)["knockout_peak_abs"] == pytest.approx(1.0)
    assert bool(row(on)["renormalize_alpha"]) and not bool(row(off)["renormalize_alpha"])
    # a site with a single kinase: nothing left to renormalise
    only = on[(on["protein"] == "G2")].iloc[0]
    assert only["knockout_auc_abs"] == 0.0 and only["delta_auc"] == pytest.approx(-only["baseline_auc_abs"])


def test_missing_kinase_is_nan_not_zero(data):
    alpha, beta, input1, _ = data
    alpha = pd.concat([alpha, pd.DataFrame({"Gene": ["G3"], "Psite": ["S9"], "Kinase": ["KZ"], "Alpha": [1.0]})])
    c = contributions(alpha, beta, input1, T)
    assert c.loc[c["kinase"] == "KZ", "contribution"].isna().all()
    rec = reconstruction(alpha, beta, input1, T)
    assert rec.loc[rec["protein"] == "G3", "value_reconstructed"].isna().all()
    assert "KZ" not in set(kinase_activity(beta, input1, T)["kinase"])
    ko = knockouts(alpha, beta, input1, T)
    assert ko.loc[ko["protein"] == "G3", "delta_auc"].isna().all()
    el = edge_load(alpha, beta, input1, T)
    assert np.isnan(el.loc[el["kinase"] == "KZ", "edge_load_auc_abs"]).all()
    assert "KZ" not in set(kinase_load(alpha, beta, input1, T)["kinase"])


def test_fallback_series_supplies_missing_sites(data):
    _, beta, input1, _ = data
    primary = input1[input1["Psite"] != "S10"]
    no_fallback = kinase_activity(beta, primary, T)
    np.testing.assert_allclose(_curve(no_fallback, "activity", kinase="KA"), [1, 2, 3, 4])
    with_fallback = kinase_activity(beta, primary, T, fallback_series=input1)
    np.testing.assert_allclose(_curve(with_fallback, "activity", kinase="KA"), A_KA)


def test_time_windows():
    w = time_windows(T, n_early=1, n_late=1)
    assert list(w.columns) == ["window", "time_index", "time"]
    assert w.groupby("window")["time_index"].apply(list).to_dict() == {"early": [0], "mid": [1, 2], "late": [3]}
    default = time_windows(T)  # 4 + 4 points cover everything: mid falls back to all points
    assert default.groupby("window").size().to_dict() == {"early": 4, "late": 4, "mid": 4}


def test_target_dominance_and_fragility(data):
    alpha, beta, input1, observed = data
    dom = target_dominance(alpha, beta, input1, T, n_early=1, n_late=1)
    assert list(dom.columns) == ["protein", "psite", "window", "dominant_kinase", "share", "n_kinases",
                                 "n_missing_kinases"]
    assert len(dom) == 3 * 4
    g = dom[(dom["protein"] == "G1") & (dom["psite"] == "S1")].set_index("window")
    # |c_KA| = [0.25, 1, 0.75, 1.5], |c_KB| = 0.75
    assert g.loc["overall", "dominant_kinase"] == "KA" and g.loc["overall", "share"] == pytest.approx(3.5 / 6.5)
    assert g.loc["early", "dominant_kinase"] == "KB" and g.loc["early", "share"] == pytest.approx(0.75)
    assert g.loc["late", "dominant_kinase"] == "KA" and g.loc["late", "share"] == pytest.approx(1.5 / 2.25)
    assert g.loc["mid", "dominant_kinase"] == "KA"
    assert g.loc["mid", "share"] == pytest.approx((1 / 1.75 + 0.5) / 2)

    fr = target_fragility(alpha, beta, input1, T, observed=observed)
    assert list(fr.columns) == ["protein", "psite", "n_kinases", "n_missing_kinases", "dominant_kinase",
                                "fragility", "pred_auc_abs", "pred_peak_abs", "obs_auc_abs", "obs_peak_abs"]
    assert fr["fragility"].is_monotonic_decreasing
    s1 = fr[fr["psite"] == "S1"].iloc[0]
    assert s1["fragility"] == pytest.approx(3.5 / 6.5)
    assert s1["pred_peak_abs"] == pytest.approx(0.75)  # max |0.25 a_KA - 0.75| (unclipped, as the sources)
    assert s1["obs_peak_abs"] == pytest.approx(0.5)

    ovr = observed_vs_reconstructed(fr, outlier_quantile=0.5, max_labels=1)
    assert list(ovr.columns) == ["protein", "psite", "obs_auc_abs", "pred_auc_abs", "perp_dist", "in_band",
                                 "labelled", "band_threshold", "band_offset"]
    np.testing.assert_allclose(ovr["perp_dist"], np.abs(ovr["pred_auc_abs"] - ovr["obs_auc_abs"]) / np.sqrt(2))
    assert ovr["labelled"].sum() == 1 and ovr.loc[ovr["labelled"], "in_band"].all()


def test_bound_pressure_and_site_detail():
    beta = pd.DataFrame({"Kinase": ["KA", "KA", "KA", "KB"], "Psite": [np.nan, "S1", "S2", np.nan],
                         "Beta": [4.0, -4.0 + 1e-10, 1.0, np.nan]})
    bp = bound_pressure(beta)
    assert list(bp.columns) == ["kinase", "n_beta_sites", "n_beta_at_bound", "frac_beta_at_bound",
                                "n_beta_at_lower", "n_beta_at_upper"]
    ka = bp.set_index("kinase").loc["KA"]
    assert ka["n_beta_at_bound"] == 2 and ka["frac_beta_at_bound"] == pytest.approx(2 / 3)
    assert ka["n_beta_at_lower"] == 1 and ka["n_beta_at_upper"] == 1
    assert np.isnan(bp.set_index("kinase").loc["KB", "frac_beta_at_bound"])
    asym = bound_pressure(beta, beta_bound=(0.0, 4.0), bound_tol=0.0)
    assert asym.set_index("kinase").loc["KA", "n_beta_at_lower"] == 1


def test_summary_load_and_site_detail(data):
    alpha, beta, input1, _ = data
    summ = kinase_activity_summary(beta, input1, T)
    ka = summ.set_index("kinase").loc["KA"]
    assert ka["latent_peak_abs"] == 6.0 and ka["n_beta_sites"] == 2 and ka["n_sites_missing"] == 0
    # importance |beta| * AUC(|X|): protein row 1 * 2.75, S10 2 * 0.5 -> the protein row (NaN psite) leads
    assert pd.isna(ka["top_kinase_site"]) and ka["top_kinase_site_share"] == pytest.approx(2.75 / 3.75)
    detail = kinase_site_detail(beta, input1, T)
    assert list(detail.columns) == ["kinase", "psite", "beta", "beta_at_bound", "has_timeseries", "site_auc_abs",
                                    "importance", "importance_share"]
    assert detail["psite"].isna().sum() == 2  # protein rows stay NaN

    el = edge_load(alpha, beta, input1, T)
    load = kinase_load(alpha, beta, input1, T)
    assert list(load.columns) == ["kinase", "n_targets", "total_load_auc_abs", "frac_beta_at_bound",
                                  "n_beta_at_bound", "latent_auc_abs", "latent_peak_abs"]
    for k in ("KA", "KB"):
        row = load.set_index("kinase").loc[k]
        assert row["total_load_auc_abs"] == pytest.approx(el.loc[el["kinase"] == k, "edge_load_auc_abs"].sum())
        assert row["n_targets"] == 2


def test_knockout_matrix_and_networks(data):
    alpha, beta, input1, _ = data
    ko = knockouts(alpha, beta, input1, T)
    mat = knockout_matrix(ko)
    assert list(mat.columns) == ["kinase", "protein", "psite", "kinase_order", "target_order", "metric", "effect",
                                 "selected"]
    n_k, n_t = mat["kinase"].nunique(), mat[["protein", "psite"]].drop_duplicates().shape[0]
    assert len(mat) == n_k * n_t
    assert mat.loc[~mat["selected"], "effect"].isna().all()
    assert mat["selected"].sum() == 4
    assert knockout_matrix(ko, max_kinases=1)["kinase"].nunique() == 1

    edges = network_edges(alpha, ko, target_fragility(alpha, beta, input1, T), exclude_kinase="KB")
    assert set(edges["kinase"]) == {"KA"}
    assert (edges["sign"] == np.sign(edges["delta_auc_abs"])).all()
    nodes = network_nodes(edges)
    assert set(nodes["kind"]) == {"kinase", "target"}
    assert nodes.loc[nodes["node"] == "KA", "degree"].item() == 2

    dag = control_dag(ko, protein="G1", topk_per_site=1)
    assert list(dag.columns) == ["source", "target", "source_kind", "target_kind", "psite", "kinase", "weight",
                                 "sign", "delta_auc_abs"]
    assert (dag["source_kind"] == "protein").sum() == 2 and (dag["target_kind"] == "kinase").sum() == 2
    assert control_dag(ko, protein="NOPE").empty


def test_min_alpha_filter(data):
    alpha, beta, input1, _ = data
    c = contributions(alpha, beta, input1, T, min_alpha=0.5)
    assert not ((c["protein"] == "G1") & (c["psite"] == "S1") & (c["kinase"] == "KA")).any()
