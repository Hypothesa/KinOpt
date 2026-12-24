"""The optional penalties of issue #22, step 4: towards uniform α, towards uniform β, and on the time derivative.

Each is off unless its strength is set; with all three off a fit is that of KinOpt 0.13.0
(tests/test_default_fit_unchanged.py). The curves are invented.
"""
import json

import numpy as np
import pandas as pd
import pytest

from kinopt import api
from kinopt.bundle import check_bundle
from kinopt.examples import ACCESSIONS
from kinopt.inputs import InputError
from kinopt.local.objfn.penalties import build_penalties, penalty_scale
from tests.test_incomplete_kinase_data import CURVES, FIT, SHARES, TIMES, WOBBLE, sheets, study
from tests.test_study_folder import MECHANISM, write_study

# Three sites: one kinase, two kinases, three kinases (alpha 0..5). Kinase 0 has two series (beta 6, 7), kinase 1 one
# (beta 8), kinase 2 three (beta 9..11): the beta layout differs from the alpha layout, so a mix-up shows.
COUNTS = dict(gene_alpha_starts=np.array([0, 1, 3]), gene_kinase_counts=np.array([1, 2, 3]),
              kinase_beta_starts=np.array([0, 2, 3]), kinase_beta_counts=np.array([2, 1, 3]), total_alpha=6)
P = np.array([[1.0, 1.4, 1.2, 0.9], [1.0, 0.7, 1.5, 2.0], [1.0, 1.1, 0.6, 1.3]])
MINUTES = np.array([0.0, 30.0, 240.0, 1440.0])
CONFIG = api.RunConfig(input1="in.csv", network="net", ids="ids.csv", results_dir="out", time_unit="min",
                       value_type="linear_fc")


def build(loss_type="weighted", times=MINUTES, data=P, prior=None, **strengths):
    return build_penalties(**{"alpha_uniform_strength": None, "beta_uniform_strength": None, "derivative_strength": None,
                              **strengths}, P=data, time_points=times, loss_type=loss_type, alpha_prior_mean=prior,
                           **COUNTS)


def params(alpha, beta):
    return np.concatenate([alpha, beta]).astype(float)


UNIFORM = params([1, 0.5, 0.5, 1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 1, 1 / 3, 1 / 3, 1 / 3])


def test_all_off_is_no_penalty():
    assert build() is None


def test_the_scale_is_one_for_the_relative_weighted_loss_and_the_data_variance_otherwise():
    assert penalty_scale(P, "weighted") == 1.0
    for loss in ("base", "softl1", "cauchy", "arctan"):
        assert penalty_scale(P, loss) == pytest.approx(np.mean(np.var(P, axis=1)))


def test_the_alpha_term_is_zero_at_uniform_weights_and_its_formula_otherwise():
    pen = build(alpha_uniform_strength=2.0, loss_type="base")
    assert float(pen.total(UNIFORM)) == 0.0
    x = UNIFORM.copy()
    x[1:3] = [0.8, 0.2]
    s = np.mean(np.var(P, axis=1))
    assert float(pen.total(x)) == pytest.approx(2.0 * s * 2 * 0.3 ** 2 / 3)
    assert set(pen.terms(x)) == {"alpha_uniform"}


def test_a_prior_value_wins_over_the_uniform_target():
    prior = np.array([np.nan, 0.8, 0.2, np.nan, np.nan, np.nan])
    pen = build(alpha_uniform_strength=1.0, prior=prior)
    x = UNIFORM.copy()
    x[1:3] = [0.8, 0.2]  # the prior's values: the uniform term does not apply to them
    assert float(pen.total(x)) == 0.0


def test_the_beta_term_covers_only_kinases_with_several_series():
    pen = build(beta_uniform_strength=1.0)
    x = UNIFORM.copy()
    x[8] = 5.0  # kinase 1 has one series: its beta is fixed by the constraint, no penalty
    assert float(pen.total(x)) == 0.0
    x = UNIFORM.copy()
    x[6:8] = [0.9, 0.1]
    assert float(pen.total(x)) == pytest.approx(2 * 0.4 ** 2 / 2)  # mean over the two kinases with several series
    assert pen.record()["beta_uniform"]["kinases"] == 2


def test_without_a_kinase_of_several_series_the_beta_term_is_zero_and_shown():
    counts = {**COUNTS, "kinase_beta_starts": np.array([0, 1, 2]), "kinase_beta_counts": np.array([1, 1, 1])}
    pen = build_penalties(None, 1.0, None, P=P, time_points=MINUTES, loss_type="weighted", **counts)
    assert pen.record()["beta_uniform"]["kinases"] == 0
    assert {k: float(v) for k, v in pen.terms(np.ones(9)).items()} == {"beta_uniform": 0.0}


def test_the_derivative_term_by_hand():
    """Times 0, 1, 3 (fractions 0, 1/3, 1): site 1 [1, 2, 2] has slopes 3, 0; site 2 [1, 1, 3] has 0, 3. Both slope
    variances are 2.25. Predicting site 1 flat misses its slopes by 3 and 0: mean square 9/4 over the four slopes."""
    data = np.array([[1.0, 2.0, 2.0], [1.0, 1.0, 3.0]])
    pred = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 3.0]])
    pen = build_penalties(None, None, 2.0, P=data, time_points=np.array([0.0, 1.0, 3.0]), loss_type="weighted",
                          **COUNTS)
    assert pen.record()["derivative"]["slope_variance"] == pytest.approx(2.25)
    assert float(pen.total(np.zeros(12), pred)) == pytest.approx(2.0 * (9 / 4) / 2.25)


def test_the_derivative_term_is_zero_for_a_perfect_prediction():
    pen = build(derivative_strength=1.0)
    assert pen.needs_prediction
    assert float(pen.total(UNIFORM, P)) == 0.0
    assert float(pen.total(UNIFORM, P + 0.1)) == pytest.approx(0.0, abs=1e-12)  # an offset has the same slopes


def test_the_derivative_term_does_not_depend_on_the_time_unit():
    pred = P * 0.9 + 0.1
    a = build(derivative_strength=1.0, times=MINUTES).total(UNIFORM, pred)
    b = build(derivative_strength=1.0, times=MINUTES / 60).total(UNIFORM, pred)
    assert float(a) > 0 and float(a) == pytest.approx(float(b))


@pytest.mark.parametrize("loss", ["base", "weighted"])
def test_the_penalties_scale_with_the_data_as_the_loss_does(loss):
    """Changes 0.1 times as large: the penalties change by 0.01 with the base loss, not at all with the weighted."""
    pred = P * 0.9 + 0.1
    x = UNIFORM.copy()
    x[1:3], x[6:8] = [0.8, 0.2], [0.9, 0.1]
    on = dict(alpha_uniform_strength=1.0, beta_uniform_strength=1.0, derivative_strength=1.0, loss_type=loss)
    big = build(**on).total(x, pred)
    small = build(data=1 + 0.1 * (P - 1), **on).total(x, 1 + 0.1 * (pred - 1))
    assert float(small) == pytest.approx(float(big) * (0.01 if loss == "base" else 1.0))


def test_the_derivative_term_needs_slopes_that_change():
    with pytest.raises(InputError, match="derivative_strength"):
        build(derivative_strength=1.0, data=np.tile([1.0, 2.0, 3.0, 4.0], (3, 1)), times=np.array([0.0, 1, 2, 3]))


@pytest.mark.parametrize("name", ["alpha_uniform_strength", "beta_uniform_strength", "derivative_strength"])
@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), "strong", True])
def test_a_strength_is_a_number_above_zero(name, value):
    config = CONFIG
    with pytest.raises(ValueError, match=name):
        config.replace(**{name: value})


def test_uniform_alpha_cannot_be_combined_with_the_baseline_share():
    config = CONFIG
    with pytest.raises(ValueError, match="alpha_uniform_strength"):
        config.replace(alpha_uniform_strength=1.0, baseline_share=True)
    config.replace(beta_uniform_strength=1.0, derivative_strength=1.0, baseline_share=True)  # these can


def test_without_penalties_the_records_are_those_of_before(tmp_path):
    result = api.run_study(study(tmp_path / "s"), **FIT)
    run = json.loads((result.results_dir / "run_config.json").read_text())
    assert "penalties" not in run["loss"]
    assert not [m for m in sheets(result)["Summary"].iloc[:, 0] if "penalty" in str(m).lower()]


def test_uniform_alpha_pulls_the_shares_together_and_is_recorded(tmp_path):
    result = api.run_study(study(tmp_path / "s"), alpha_uniform_strength=1e4, **FIT)
    a = sheets(result)["Alpha Values"].set_index(["Gene Symbol", "Kinase Symbol"])["Alpha"]
    assert a[("SUB1", "ZK")] == pytest.approx(0.5, abs=0.01) and a[("SUB1", "AK")] == pytest.approx(0.5, abs=0.01)
    assert a[("SUB2", "MK")] == pytest.approx(1.0)  # one kinase: alpha is 1 whatever the penalty
    run = json.loads((result.results_dir / "run_config.json").read_text())
    assert run["config"]["alpha_uniform_strength"] == 1e4
    assert run["loss"]["penalties"]["alpha_uniform"]["strength"] == 1e4 and run["loss"]["penalties"]["scale"] == 1.0
    summary = sheets(result)["Summary"].set_index(sheets(result)["Summary"].columns[0]).iloc[:, 0]
    assert float(summary["Uniform alpha penalty (in the objective)"]) > 0
    assert check_bundle(result.bundle).ok


def test_uniform_beta_settles_weights_the_data_cannot_tell_apart(tmp_path):
    """A protein series and two sites whose mean is the protein's: any beta with equal site weights fits."""
    result = api.run_study(study(tmp_path / "s", sites=("ZK", "AK", "MK")), beta_uniform_strength=1e3, **FIT)
    beta = sheets(result)["Beta Values"]
    for kinase in ("ZK", "AK", "MK"):
        values = beta.loc[beta["Kinase Symbol"] == kinase, "Beta"].to_numpy(float) if "Kinase Symbol" in beta else \
            beta.loc[beta["Gene"] == ACCESSIONS[kinase], "Beta"].to_numpy(float)
        assert values == pytest.approx(np.full(3, 1 / 3), abs=0.01), kinase


def test_the_derivative_term_keeps_an_exact_fit(tmp_path):
    result = api.run_study(study(tmp_path / "s"), derivative_strength=1.0, **FIT)
    a = sheets(result)["Alpha Values"].set_index(["Gene Symbol", "Kinase Symbol"])["Alpha"]
    for (gene, _, _), shares in SHARES.items():
        for kinase, share in shares.items():
            assert a[(gene, kinase)] == pytest.approx(share, abs=0.01), (gene, kinase)
    assert json.loads((result.results_dir / "run_config.json").read_text())["loss"]["penalties"]["derivative"]


def scaled_study(root, factor):
    """The invented study with every change from the reference level multiplied by factor."""
    def row(gene, values, **site):
        return {"protein": ACCESSIONS[gene], "gene": gene, **site, **dict(zip(TIMES, 1 + factor * (np.array(values) - 1)))}
    prot = pd.DataFrame([row("SUB1", [1, 1.1, 1.2, 1.3]), *(row(k, CURVES[k]) for k in CURVES)])
    ptm = [row(g, sum(a * np.array(CURVES[k]) for k, a in shares.items()) + 0.05 * WOBBLE, residue=r, position=p,
               ptm="phospho") for (g, r, p), shares in SHARES.items()]
    return write_study(root, prot=prot, ptm=pd.DataFrame(ptm), mechanism=MECHANISM)


@pytest.mark.parametrize("loss", ["base", "weighted"])
def test_smaller_changes_give_the_same_weights_with_the_penalties_on(tmp_path, loss):
    on = dict(alpha_uniform_strength=0.5, derivative_strength=0.5, loss_type=loss, **FIT)
    big, small = (api.run_study(scaled_study(tmp_path / str(f), f), **on) for f in (1.0, 0.1))
    a_big, a_small = (sheets(r)["Alpha Values"].set_index(["Gene Symbol", "Kinase Symbol"])["Alpha"] for r in (big, small))
    assert a_small.to_numpy(float) == pytest.approx(a_big.loc[a_small.index].to_numpy(float), abs=1e-4)


def test_the_command_line_and_config_toml_set_the_strengths(tmp_path):
    from kinopt.cli import main
    root = study(tmp_path / "s")
    assert main(["run", str(root), "--alpha-uniform-strength", "0.5", "--beta-uniform-strength", "0.25",
                 "--derivative-strength", "2", "--n-starts", "2", "--no-plots", "--no-fit-analysis", "--no-report"]) == 0
    config = json.loads((root / "results_kinopt" / "run_config.json").read_text())["config"]
    assert (config["alpha_uniform_strength"], config["beta_uniform_strength"], config["derivative_strength"]) == (0.5, 0.25, 2.0)
