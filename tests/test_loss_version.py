"""Version 2 of the weighted loss (KNOWN_ISSUES.md, KO1): recovers known shares where all sites are equal, nearly equal or
cross at a time point; the stalled solutions of version 1 fail the convergence and KKT checks. Invented data."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from kinopt import api
from kinopt.local.objfn import objective_wrapper
from kinopt.local.objfn.minfn import loss_record, weighted_loss_sums
from kinopt.local.opt import optrun
from kinopt.local.optcon import (build_K_data, build_P_initial, build_constraints, compute_time_weights, convert_to_sparse,
                                 init_parameters, precompute_mappings)
from kinopt.optimality.kkt_diagnostics import constraint_matrix, kkt_verdict

T = np.array([0, 1, 2, 4, 8, 15, 30, 60, 120.0])
SITES = [("K0", "K1"), ("K1", "K2"), ("K2", "K3"), ("K0", "K1", "K2"), ("K1", "K3"), ("K0", "K2", "K3")]
CASES = ["equal", "nearly_equal", "crossing"]


class Problem:
    """Sites that are exact mixtures of four kinases with a protein and a site series each."""

    def __init__(self, case, noise=0.0):
        r = np.random.default_rng(0)
        x = np.array([[1 + r.uniform(-.6, 2) * (1 - np.exp(-T / r.uniform(1, 20))) * np.exp(-T / r.uniform(20, 400))
                       for _ in range(2)] for _ in range(4)])  # fold changes: 1 at time 0 in every series
        if case == "nearly_equal":
            x[:, :, 0] *= 1 + 1e-4 * r.standard_normal((4, 2))
        if case == "crossing":
            x[:, :, 4] = 1.5  # every curve goes through the same value in the middle of the time course
        beta = np.array([[b, 1 - b] for b in r.uniform(.2, .8, 4)])
        activity = np.einsum("kj,kjt->kt", beta, x)
        shares = [r.dirichlet(np.ones(len(s)) * 4) for s in SITES]
        P = np.array([a @ activity[[int(k[1]) for k in s]] for a, s in zip(shares, SITES)])
        P[:, 1:] *= 1 + noise * r.standard_normal(P[:, 1:].shape)
        self.true = np.concatenate([*shares, beta.ravel()])
        cols = [f"{t:g}" for t in T]
        series = pd.DataFrame([[f"K{k}", [None, "S_1"][j], *x[k, j]] for k in range(4) for j in range(2)]
                              + [[f"P{i}", "S_1", *p] for i, p in enumerate(P)], columns=["GeneID", "Psite", *cols])
        sites = pd.DataFrame({"GeneID": [f"P{i}" for i in range(len(SITES))], "Psite": "S_1", "Kinase": [list(s) for s in SITES]})
        P_initial, P = build_P_initial(series, sites)
        K_index, K, _ = build_K_data(series, sites, True)
        _, data, indices, indptr = convert_to_sparse(K)
        kinases, counts, starts, idx, self.n_alpha, beta_counts, beta_starts = precompute_mappings(P_initial, K_index)
        t_max, self.P, self.w = compute_time_weights(P, "weighted")
        self.objective = partial(
            objective_wrapper, P_init_dense=self.P, t_max=t_max, gene_alpha_starts=starts, gene_kinase_counts=counts,
            gene_kinase_idx=idx, total_alpha=self.n_alpha, kinase_beta_starts=beta_starts, kinase_beta_counts=beta_counts,
            K_data=data, K_indices=indices, K_indptr=indptr, time_weights=self.w, loss_type="weighted")
        x0, self.bounds = init_parameters(self.n_alpha, -4.0, 4.0, beta_counts, seed=1)
        self.x0 = np.r_[np.concatenate([np.ones(len(s)) / len(s) for s in SITES]), np.full(8, .5)]
        self.constraints = build_constraints("scipy-slsqp", counts, kinases, self.n_alpha, beta_counts, len(x0))
        total, explained = weighted_loss_sums(self.P, self.w)
        self.ratio = total / explained

    def fit(self, version, method="scipy-slsqp", n_starts=4):
        return optrun.multistart_run_optimization(
            partial(self.objective, loss_version=version), self.x0, method, self.bounds, self.constraints, n_starts=n_starts,
            n_jobs=1, base_seed=0, init_strategy="jitter", jitter_scale=.1, stiff=version == 2,
            legacy_scale=self.ratio if version == 1 else None)

    def verdict(self, x):
        A, b = constraint_matrix(self.constraints, len(x))
        lower, upper = (np.array(v, float) for v in zip(*self.bounds))
        return kkt_verdict(jax.grad(self.objective)(jnp.asarray(x)), x, A, b, lower, upper)

    def error(self, x):
        return np.abs(x - self.true)[:self.n_alpha].max()


@pytest.fixture(scope="module", params=CASES)
def problem(request):
    return Problem(request.param)


def test_known_shares_are_recovered(problem):
    _, x, outcomes = problem.fit(2)
    assert np.abs(x - problem.true).max() < 1e-3
    # The problem is not convex: a start can meet the KKT conditions at a worse solution, and which starts do depends on the
    # computer. Such a start must show it in its loss (here 0.56 or more), unlike the stalled fits of version 1.
    accepted = [o for o in outcomes if o.accepted]
    at_truth = [o for o in accepted if problem.error(o.optimized_params) < 1e-3]
    assert len(at_truth) >= 2 and all(o.fun < 1e-6 for o in at_truth)
    assert all(o.fun > 0.1 for o in accepted if problem.error(o.optimized_params) >= 1e-3)
    assert problem.verdict(x).passed


def test_stalled_solutions_of_version_1_fail_the_checks(problem):
    result, x, outcomes = problem.fit(1)
    assert problem.error(x) > 0.1  # far from the true shares ...
    assert min(o.fun for o in outcomes) < 1e-5  # ... with an objective that looks perfect
    assert all(o.legacy_accepted for o in outcomes)  # which 0.11.0 accepted
    assert not any(o.accepted or o.success or o.kkt_passed for o in outcomes)
    assert not result.success and "stopped early" in result.message
    assert all(o.kkt_stationarity > 1e-3 for o in outcomes)  # the tolerance is 1e-5
    assert not problem.verdict(x).passed
    # Version 2 does not stop there: it goes on to the true shares.
    res, y = optrun.run_optimization(problem.objective, x, "scipy-slsqp", problem.bounds, problem.constraints)
    assert res.nit > 10 and problem.error(y) < 1e-3


def test_version_1_is_the_old_objective(problem):
    x = problem.true + 0.01
    new, old = float(problem.objective(x)), float(problem.objective(x, loss_version=1))
    assert old == pytest.approx(new / problem.ratio, rel=1e-12) and problem.ratio > 1e2
    # A prediction equal to the mean over the sites at every time has loss 1 per time at which the sites differ.
    _, explained = weighted_loss_sums(problem.P, problem.w)
    assert explained == pytest.approx(np.sum(np.var(problem.P, axis=0) > 1e-6), abs=1.0)


@pytest.mark.parametrize("method", ["l-bfgs-b", "unconstrained", "projected-gradient"])
def test_jaxopt_methods_reach_the_slsqp_fit(method):
    p = Problem("equal", noise=0.03)
    _, best, _ = p.fit(2)
    result, x = optrun.run_optimization(p.objective, p.x0, method, p.bounds, p.constraints, stiff=True)
    assert result.constr_violation <= optrun.CONSTRAINT_TOL
    limit = 0.03 if method == "projected-gradient" else 0.005  # projected gradient converges slowly
    assert np.abs(x - best)[:p.n_alpha].max() < limit
    assert float(p.objective(x)) < float(p.objective(best)) * 1.01
    assert result.success or method == "projected-gradient"


def test_jaxopt_convergence_flag_fails_on_a_stalled_version_1_fit():
    p = Problem("equal")
    result, x = optrun.run_optimization(partial(p.objective, loss_version=1), p.x0 + .05, "l-bfgs-b", p.bounds, p.constraints,
                                        legacy_scale=p.ratio)
    assert p.error(x) > 0.1 and result.legacy_success and not result.success


def test_the_penalty_is_raised_until_the_sums_hold(monkeypatch):
    monkeypatch.setattr(optrun, "PENALTY_WEIGHT", 1.0)
    f = lambda x: 100.0 * jnp.sum((x - jnp.array([0.9, 0.8])) ** 2)  # noqa: E731
    cons = [{"type": "eq", "fun": lambda x: jnp.sum(x) - 1}]
    for stiff in (False, True):
        for method in ("l-bfgs-b", "projected-gradient"):
            res, x = optrun.run_optimization(f, np.array([.5, .5]), method, [(0, 1)] * 2, cons, stiff=stiff)
            assert res.success is stiff, (method, stiff, res.message)
    np.testing.assert_allclose(x, [0.55, 0.45], atol=1e-3)


@pytest.mark.parametrize("P", [np.ones((3, 5)), np.arange(5.0)[None, :], np.full((3, 4), .1) * (1 + 1e-16)])
def test_sites_that_never_differ_are_refused(P):
    _, P, w = compute_time_weights(P, "weighted")
    with pytest.raises(ValueError, match="needs sites that differ"):
        weighted_loss_sums(P, w)


def test_versions_in_the_configuration_and_the_bundle(tmp_path):
    from test_api import write_project
    from test_kinase_data_fallback import bundle_manifest
    from kinopt.bundle import check_bundle
    cfg = api.load_config(write_project(tmp_path) / "config.toml", plots=False, fit_analysis=False, report=False, n_jobs=1,
                          n_starts=2)
    assert cfg.loss_version == 2
    with pytest.raises(ValueError, match="loss_version 3"):
        cfg.replace(loss_version=3)
    for version in (2, 1):
        result = api.run(cfg.replace(loss_version=version, results_dir=tmp_path / f"v{version}"), quiet=True)
        assert check_bundle(result.bundle).ok
        manifest = bundle_manifest(result.bundle)
        assert manifest["loss"] == loss_record("weighted", version) and manifest["loss"]["version"] == version
        assert ("loss_version_1" in {w["code"] for w in manifest["warnings"]}) == (version == 1)
        summary = pd.read_excel(result.workbook, sheet_name="Summary").set_index("Metric")["Value"]
        assert int(summary["Loss version"]) == version


def test_old_bundles_have_version_1_and_still_open():
    """A schema 1.0 manifest has no ``loss``; its contract stays supported and unchanged."""
    from kinopt.bundle.contract import SUPPORTED_SCHEMAS, load_contract
    assert "1.0" in SUPPORTED_SCHEMAS and "loss" not in load_contract("1.0")["manifest_schema"]["required"]
    assert "loss" in load_contract("1.1")["manifest_schema"]["required"]


def test_the_comparison_command_reads_old_files(tmp_path, capsys):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("compare", Path(__file__).parents[1] / "tools" / "compare_loss_versions.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    r = np.random.default_rng(2)
    kin = {k: np.r_[1, 1 + r.uniform(-.5, 1.5, 6)] for k in "ABC"}
    rows = [[k, None, *v] for k, v in kin.items()]
    shares = {"P1": {"A": .3, "B": .7}, "P2": {"B": .6, "C": .4}, "P3": {"A": .8, "C": .2}}
    rows += [[p, "S_1", *sum(w * kin[k] for k, w in s.items())] for p, s in shares.items()]
    pd.DataFrame(rows, columns=["GeneID", "Psite", *(f"x{i}" for i in range(1, 8))]).to_csv(tmp_path / "s.csv", index=False)
    pd.DataFrame({"GeneID": list(shares), "Psite": "S_1", "Kinase": ["{" + ",".join(s) + "}" for s in shares.values()]}
                 ).to_csv(tmp_path / "k.csv", index=False)
    out = tmp_path / "out"
    assert tool.main(["--input1", str(tmp_path / "s.csv"), "--input2", str(tmp_path / "k.csv"), "--n-starts", "4",
                      "--n-jobs", "1", "-o", str(out)]) == 0
    w = pd.read_csv(out / "weights.csv")
    a = w[w["weight"] == "alpha"]
    np.testing.assert_allclose(a["new"], [x for s in shares.values() for x in s.values()], atol=1e-3)
    changed = pd.read_csv(out / "weights_changed.csv")
    assert set(changed[changed["weight"] == "alpha"]["of"]) <= {f"{p} S_1" for p in shares} and (changed["change"].abs() > 0.05).all()
    assert len(changed) == (w["change"].abs() > 0.05).sum() > 0
    with pytest.raises(SystemExit):
        tool.main([])  # no built-in data
