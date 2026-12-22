"""kinopt.optimality: constraint checks with a tolerance, and outputs named for what they compute."""
import logging

import numpy as np
import pandas as pd
import pytest

from kinopt.optimality import checks

TIME = [str(i) for i in range(14)]


def _workbook(path, alpha_shift=0.0, beta_shift=0.0, alpha_low=0.0):
    alpha = pd.DataFrame({"Gene": ["G1", "G1", "G2"], "Psite": ["S_1", "S_1", "T_2"], "Kinase": ["KA", "KB", "KC"],
                          "Alpha": [0.4 + alpha_shift, 0.6, 1.0]})
    alpha.loc[0, "Alpha"] = alpha.loc[0, "Alpha"] if not alpha_low else alpha_low
    beta = pd.DataFrame({"Kinase": ["KA", "KA", "KB", "KC"], "Psite": [np.nan, "S_5", np.nan, np.nan],
                         "Beta": [1.5 + beta_shift, -0.5, 1.0, 1.0]})
    rng = np.random.default_rng(0)
    obs = pd.DataFrame(rng.uniform(0.2, 1.2, (2, 14)), columns=TIME)
    est = pd.DataFrame(rng.uniform(0.2, 1.2, (2, 14)), columns=TIME)
    keys = pd.DataFrame({"GeneID": ["G1", "G2"], "Psite": ["S_1", "T_2"]})
    with pd.ExcelWriter(path) as w:
        alpha.to_excel(w, sheet_name="Alpha Values", index=False)
        beta.to_excel(w, sheet_name="Beta Values", index=False)
        pd.concat([keys, obs], axis=1).to_excel(w, sheet_name="Observed", index=False)
        pd.concat([keys.rename(columns={"GeneID": "Gene"}), est], axis=1).to_excel(w, sheet_name="Estimated", index=False)
    return path


def test_rounding_error_is_not_a_violation(tmp_path):
    res = checks.process_excel_results(_workbook(tmp_path / "r.xlsx", alpha_shift=1e-15, beta_shift=-1e-15))
    assert res["alpha_constraint_violations"].empty and res["beta_constraint_violations"].empty


def test_real_violations_are_reported(tmp_path):
    res = checks.process_excel_results(_workbook(tmp_path / "r.xlsx", alpha_shift=1e-6, beta_shift=0.3),
                                    beta_bounds=(-4.0, 4.0))
    assert list(res["alpha_constraint_violations"].index) == [("G1", "S_1")]
    assert list(res["beta_constraint_violations"].index) == ["KA"]


def test_bound_violations_are_reported(tmp_path):
    res = checks.process_excel_results(_workbook(tmp_path / "r.xlsx", alpha_low=-0.1), beta_bounds=(-0.2, 4.0))
    kinds = set(res["bound_violations"]["parameter"])
    assert kinds == {"alpha", "beta"}  # α = -0.1 < 0; β = -0.5 < -0.2


def test_outputs_are_named_for_what_they_compute(tmp_path, caplog):
    wb = _workbook(tmp_path / "r.xlsx")
    with caplog.at_level(logging.INFO):
        res = checks.post_optimization_results(file_path=wb, out_dir=tmp_path)
    names = " ".join(list(res) + [p.name for p in tmp_path.iterdir()] + [r.getMessage() for r in caplog.records])
    for word in ("sensitivity", "kkt", "primal", "active constraint"):
        assert word not in names.lower(), word
    assert (tmp_path / "constraint_residuals.png").exists() and (tmp_path / "observed_range.png").exists()
    assert "Constraint check" in caplog.text


def test_high_observed_sites_are_listed_once(tmp_path):
    res = checks.process_excel_results(_workbook(tmp_path / "r.xlsx"))
    sites = res["sites_with_high_observed_values"]
    assert len(sites) == len(set(sites))
