"""KinOpt as a library: load a configuration, check the inputs, run the fit, read the results.

The command line (``kinopt run``, ``kinopt-local``) and the GUI (``kinopt-app``) call these same functions::

    from kinopt import api
    config = api.load_config("config.toml", n_starts=8)        # or api.RunConfig(input1=..., input2=..., ...)
    report = api.validate_inputs(config.input1, config.input2)
    result = api.run(config)                                    # writes config.results_dir
    results = api.read_results(config.results_dir)

Nothing is read from config.toml at import, and ``run`` takes every path and setting from the ``RunConfig``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from kinopt import __version__
from kinopt.local.objfn.minfn import PREDICTION_TRANSFORMS
from kinopt.local.utils.timecols import time_columns
from kinopt.local.opt.methods import METHOD_ALIASES, METHODS

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

#: Seeds of the multistart: start i uses BASE_SEED + i.
BASE_SEED = 20260115
TIME_COLUMNS = [f"x{i}" for i in range(1, 15)]

_PATH_FIELDS = ("input1", "input2", "results_dir", "copy_to_ode_data_dir")


@dataclass
class RunConfig:
    """Every setting of a KinOpt run. Defaults are those of the shipped config.toml, except ``time_points``,
    which has no default.

    Attributes:
        input1 (Path): Time series CSV (``GeneID, Psite, x1..x14``).
        input2 (Path): Interactions CSV (``GeneID, Psite, Kinase``).
        results_dir (Path): Output folder of the run.
        method (str): Solver; ``scipy-slsqp`` keeps the constraints exactly, the others are approximate.
        n_starts (int): Number of multistart starts.
        jitter_scale (float): Jitter of the starting values, as a fraction of each bound's span.
        start_seed (int): Seed of the starting values; start i of the multistart uses seed ``base_seed + i``.
        base_seed (int): First seed of the multistart.
        loss_type (str): ``base``, ``weighted``, ``softl1``, ``cauchy`` or ``arctan``.
        lower_bound (float): Lower bound of β.
        upper_bound (float): Upper bound of β.
        estimate_missing_kinases (bool): Keep sites whose kinases have no input1 rows (they stop the run with an
            error); with False such sites are dropped.
        scaling_method (str): Scaling of the time series (``none``, ``min_max``, ``log``, ...).
        split_point (int): Split for ``temporal`` scaling.
        segment_points (list[int]): Segments for ``segmented`` scaling.
        prediction_transform (str): ``none`` (default from 0.11.0), ``clip`` (the default up to 0.10.0) or
            ``softplus``; applied in the objective and in Estimated. Negative predictions are flagged per site.
        time_points (list[float]): Time of input1's columns x1, x2, ... in minutes (plots, reports, bundle).
            Required: it comes from the configuration (``[kinopt] time_points``); there is no default time grid.
        out_file (str): Name of the results workbook.
        n_jobs (int): Parallel workers of the multistart (-1: all cores).
        init_strategy (str): Multistart starting points: ``hybrid``, ``jitter`` or ``uniform``.
        plots (bool): Draw the per-gene and multistart plots.
        fit_analysis (bool): Run the fit analysis (``kinopt.fitanalysis``) after the fit.
        report (bool): Organize the outputs into folders and write ``report.html``.
        copy_to_ode_data_dir (Path | None): Also copy the workbook into this folder.
        bundle (bool): Write the run bundle ``<results_dir>/<results_dir name>.kinopt.zip`` (see ``kinopt.bundle``).
    """

    input1: Path
    input2: Path
    results_dir: Path
    time_points: list
    method: str = "scipy-slsqp"
    n_starts: int = 64
    jitter_scale: float = 0.10
    start_seed: int = 20260115
    base_seed: int = BASE_SEED
    loss_type: str = "weighted"
    lower_bound: float = -4.0
    upper_bound: float = 4.0
    estimate_missing_kinases: bool = True
    scaling_method: str = "none"
    split_point: int = 9
    segment_points: list = field(default_factory=lambda: [0, 3, 6, 9, 14])
    prediction_transform: str = "none"
    out_file: str = "kinopt_results.xlsx"
    n_jobs: int = -1
    init_strategy: str = "hybrid"
    plots: bool = True
    fit_analysis: bool = True
    report: bool = True
    copy_to_ode_data_dir: Path | None = None
    bundle: bool = True

    def __post_init__(self):
        for name in _PATH_FIELDS:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, Path(value))
        if self.method not in METHODS and self.method not in METHOD_ALIASES:
            raise ValueError(f"method {self.method!r} is not supported; choose from {', '.join(METHODS)}")
        if self.prediction_transform not in PREDICTION_TRANSFORMS:
            raise ValueError(f"prediction_transform {self.prediction_transform!r} is not supported; choose from "
                             f"{', '.join(PREDICTION_TRANSFORMS)}")
        if int(self.n_starts) < 1:
            raise ValueError("n_starts must be at least 1")
        self.time_points = [float(t) for t in self.time_points]
        self.segment_points = [int(p) for p in self.segment_points]

    @property
    def workbook(self) -> Path:
        """Path of the results workbook."""
        return self.results_dir / self.out_file

    def to_dict(self) -> dict:
        """Return the configuration as JSON-serializable values (paths as strings)."""
        out = dataclasses.asdict(self)
        for name in _PATH_FIELDS:
            out[name] = None if out[name] is None else str(out[name])
        return out

    def replace(self, **overrides) -> "RunConfig":
        """Return a copy with some settings changed (unknown names raise TypeError)."""
        return dataclasses.replace(self, **overrides)


def load_config(path=None, **overrides) -> RunConfig:
    """Read a RunConfig from a config.toml (``[paths]``, ``[kinopt]`` and ``[kinopt.modes.local]``).

    Relative paths in ``[paths]`` are resolved against the folder of the config file. Without the keys
    ``n_starts`` and ``jitter_scale`` the file gets 10 and 0.20, the values before these keys existed (the shipped
    config.toml sets 64 and 0.10, the defaults of `RunConfig`).

    Args:
        path (str | Path | None): The config.toml. If None, the one ``config_loader`` finds (above the code in a
            clone, else above the working directory).
        **overrides: Settings to change, by `RunConfig` field name.

    Returns:
        RunConfig: The resolved configuration.

    Raises:
        TypeError: An override is not a `RunConfig` field.
        ValueError: A setting has an unsupported value.
    """
    if path is None:
        import config_loader
        path = config_loader._project_root() / "config.toml"
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text())
    root = path.parent
    paths = raw.get("paths", {}) or {}
    kin = dict(raw.get("kinopt", {}) or {})
    kin.update((kin.pop("modes", {}) or {}).get("local", {}) or {})
    data_dir = root / paths.get("data_dir", "data")
    values = {
        "input1": data_dir / kin.get("input1", "input1.csv"),
        "input2": data_dir / kin.get("input2", "input2.csv"),
        "results_dir": root / paths.get("results_dir", "results"),
        "out_file": kin.get("out_file", "kinopt_results.xlsx"),
    }
    simple = {f.name for f in dataclasses.fields(RunConfig)} - set(values) - set(_PATH_FIELDS)
    for key in simple:
        if key in kin:
            values[key] = kin[key]
    # A config.toml without these optional keys keeps the values used before they existed (as kinopt-local did).
    values.setdefault("n_starts", 10)
    values.setdefault("jitter_scale", 0.20)
    unknown = set(overrides) - {f.name for f in dataclasses.fields(RunConfig)}
    if unknown:
        raise TypeError(f"Unknown settings: {', '.join(sorted(unknown))}")
    values.update(overrides)
    if values.get("time_points") is None:
        raise ValueError(f"{path} has no [kinopt] time_points: list the time points of input1's columns x1, x2, ... "
                         "(in minutes)")
    return RunConfig(**values)


# ----------------------------------------------------------------------------------------------- validation

@dataclass
class ValidationReport:
    """Result of `validate_inputs`.

    Attributes:
        checks (DataFrame): One row per check: 'check', 'status' (``ok``, ``warning``, ``error``), 'count',
            'detail'.
        coverage (dict): Counts: sites, kinases, kinases_with_series, sites_with_series, input1_rows,
            input2_rows, edges.
        skipped (DataFrame): Sites that a run would drop (``GeneID``, ``Psite``, ``reason``).
    """

    checks: pd.DataFrame
    coverage: dict
    skipped: pd.DataFrame

    @property
    def errors(self) -> pd.DataFrame:
        """The checks with status ``error``."""
        return self.checks[self.checks["status"] == "error"]

    @property
    def ok(self) -> bool:
        """True if no check failed with an error."""
        return self.errors.empty


def _kinase_list(value) -> list:
    return [k.strip() for k in str(value).strip("{}").split(",") if k.strip()]


def validate_inputs(input1, input2, estimate_missing_kinases=True) -> ValidationReport:
    """Check input1 and input2 before a run: columns, IDs, duplicates, coverage and what a run would skip.

    The checks mirror what ``kinopt.local`` requires: a site of input2 without an input1 row, a duplicated site,
    and (with ``estimate_missing_kinases``) a kinase without any input1 series stop a run with an error.

    Args:
        input1 (str | Path | DataFrame): Time series (``GeneID, Psite, x1..x14``).
        input2 (str | Path | DataFrame): Interactions (``GeneID, Psite, Kinase``).
        estimate_missing_kinases (bool): As the run setting; with False, sites with a kinase without series are
            dropped (warning) instead of stopping the run (error).

    Returns:
        ValidationReport: Checks, coverage and the sites a run would skip.
    """
    rows = []

    def add(check, status, count=0, detail=""):
        rows.append({"check": check, "status": status, "count": int(count), "detail": detail})

    def read(x, name):
        if isinstance(x, pd.DataFrame):
            return x.copy()
        try:
            return pd.read_csv(x)
        except Exception as exc:  # unreadable file
            add(f"{name} readable", "error", 1, str(exc))
            return None

    d1, d2 = read(input1, "input1"), read(input2, "input2")
    coverage = {"input1_rows": 0, "input2_rows": 0, "sites": 0, "kinases": 0, "kinases_with_series": 0,
                "sites_with_series": 0, "edges": 0}
    skipped = pd.DataFrame(columns=["GeneID", "Psite", "reason"])
    if d1 is None or d2 is None:
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)

    try:
        tcols = time_columns(d1.columns)
    except ValueError as exc:
        tcols = TIME_COLUMNS
        time_error = str(exc)
    else:
        time_error = ""
    need1, need2 = ["GeneID", "Psite"], ["GeneID", "Psite", "Kinase"]
    miss1 = [c for c in need1 if c not in d1.columns]
    miss2 = [c for c in need2 if c not in d2.columns]
    if miss1 or miss2 or time_error:
        add("missing columns", "error", len(miss1) + len(miss2) + bool(time_error),
            "; ".join(x for x in (f"input1: {', '.join(miss1)}" if miss1 else "", time_error,
                                  f"input2: {', '.join(miss2)}" if miss2 else "") if x))
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)
    add("missing columns", "ok")

    d1["Psite"] = d1["Psite"].fillna("")
    d2["Psite"] = d2["Psite"].fillna("")
    coverage.update(input1_rows=len(d1), input2_rows=len(d2))

    nonnum = d1[tcols].apply(pd.to_numeric, errors="coerce").isna().any(axis=1)
    add("time series values", "error" if nonnum.any() else "ok", nonnum.sum(),
        f"rows with missing or non-numeric x1..x14: "
        f"{', '.join((d1.loc[nonnum, 'GeneID'] + ' ' + d1.loc[nonnum, 'Psite']).head(10))}" if nonnum.any() else "")

    dup1 = d1.duplicated(["GeneID", "Psite"], keep=False)
    add("duplicated input1 row", "warning" if dup1.any() else "ok", dup1.sum(),
        "the first row of each (GeneID, Psite) is used" if dup1.any() else "")

    dup2 = d2.duplicated(["GeneID", "Psite"], keep=False)
    add("duplicated site", "error" if dup2.any() else "ok", d2[dup2].drop_duplicates(["GeneID", "Psite"]).shape[0],
        ", ".join((d2.loc[dup2, "GeneID"] + " " + d2.loc[dup2, "Psite"]).drop_duplicates().head(10)))

    keys1 = set(zip(d1["GeneID"], d1["Psite"]))
    no_row = [(g, p) for g, p in zip(d2["GeneID"], d2["Psite"]) if (g, p) not in keys1]
    add("site without input1 row", "error" if no_row else "ok", len(no_row),
        ", ".join(f"{g} {p}" for g, p in no_row[:10]))

    kin_lists = d2["Kinase"].map(_kinase_list)
    empty = kin_lists.map(len) == 0
    add("site without kinases", "error" if empty.any() else "ok", empty.sum(),
        ", ".join((d2.loc[empty, "GeneID"] + " " + d2.loc[empty, "Psite"]).head(10)))

    kinases = sorted({k for ks in kin_lists for k in ks})
    genes1 = set(d1["GeneID"])
    without = [k for k in kinases if k not in genes1]
    if without and estimate_missing_kinases:
        add("kinase without series", "error", len(without), ", ".join(without[:20]))
    elif without:
        add("kinase without series", "warning", len(without),
            f"sites with these kinases are skipped: {', '.join(without[:20])}")
        drop = kin_lists.map(lambda ks: any(k in without for k in ks))
        skipped = d2.loc[drop, ["GeneID", "Psite"]].assign(reason="a kinase has no input1 series")
    else:
        add("kinase without series", "ok")

    coverage.update(sites=int(d2.drop_duplicates(["GeneID", "Psite"]).shape[0]), kinases=len(kinases),
                    kinases_with_series=len(kinases) - len(without),
                    sites_with_series=len(d2) - len(no_row), edges=int(kin_lists.map(len).sum()))
    add("coverage", "ok", coverage["sites"],
        f"{coverage['sites']} sites, {coverage['kinases']} kinases ({coverage['kinases_with_series']} with input1 "
        f"series), {coverage['edges']} kinase-site edges")
    return ValidationReport(pd.DataFrame(rows), coverage, skipped.reset_index(drop=True))


# ------------------------------------------------------------------------------------------------------ run

@dataclass
class RunResult:
    """Result of `run`.

    Attributes:
        config (RunConfig): The configuration used.
        results_dir (Path): Output folder.
        workbook (Path): Results workbook.
        best_objective (float): Objective of the selected start.
        selected_start (int): Start id of the selected start.
        multistart (DataFrame): One row per start: start_id, seed, fun, success, constr_violation, runtime_s.
        kkt: KKT diagnostics of the selected start (``kinopt.optimality.kkt_diagnostics.KKTReport``).
        bundle (Path | None): The run bundle (zip), if written.
    """

    config: RunConfig
    results_dir: Path
    workbook: Path
    best_objective: float
    selected_start: int
    multistart: pd.DataFrame
    kkt: object
    bundle: Path | None = None


def _git_info():
    """Commit, branch and dirty flag of the code, if it runs from a git clone (else None values)."""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    try:
        def git(*a):
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        if git("rev-parse", "--show-toplevel") != str(root):
            raise RuntimeError
        return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except Exception:
        return {"commit": None, "branch": None, "dirty": None}


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(config: RunConfig, progress=None, quiet=False) -> RunResult:
    """Run the fit with a RunConfig and write the results to ``config.results_dir``.

    Writes the same outputs as the command line: the workbook (sheets Alpha Values, Beta Values, Summary,
    Observed, Estimated, Residuals, KKT, KKT Multipliers and Prediction Check), the multistart summary and
    parameters, the constraint checks, and, if enabled, the plots, the fit analysis and the HTML report; plus
    ``run_config.json`` (the resolved configuration, seeds, versions and input sha256s). A site whose fitted
    prediction is negative at any time point is flagged in "Prediction Check" and in a warning.

    Args:
        config (RunConfig): The run settings.
        progress (callable | None): Called as ``progress(done, total, outcome)`` each time a start finishes.
        quiet (bool): Show only warnings and errors on the console (and no report tables); the log file in
            ``<results_dir>/logs`` is complete either way.

    Returns:
        RunResult: Summary of the run.
    """
    import jax
    from kinopt.local.config.logconf import setup_logger
    from kinopt.local.exporter.plotout import export_outcomes_to_csv, plot_multistart_summary_runtime_overlay
    from kinopt.local.exporter.sheetutils import export_params_npz, output_results
    from kinopt.local.objfn import objective_wrapper
    from kinopt.local.opt.optrun import multistart_run_optimization
    from kinopt.local.optcon import (build_K_data, build_P_initial, build_constraints, compute_time_weights,
                                     convert_to_sparse, init_parameters, precompute_mappings)
    from kinopt.local.optcon.construct import check_kinases
    from kinopt.local.utils.iodata import (copy_workbook_to_ode_data_dir, create_report, load_and_scale_data,
                                           organize_output_files)
    from kinopt.local.utils.params import compute_metrics, extract_parameters, prediction_check
    from kinopt.optimality.checks import post_optimization_results
    from kinopt.optimality.kkt_diagnostics import constraint_matrix, kkt_diagnostics

    c = config
    out_dir = Path(c.results_dir)
    log_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KINOPT_LOG_DIR"] = str(log_dir)  # worker processes log to the same folder
    os.environ["KINOPT_CONSOLE_LEVEL"] = "WARNING" if quiet else "INFO"  # and show the same on the console
    logger = setup_logger(log_dir=log_dir)
    logger.info('[Local Optimization] Started - Kinase Phosphorylation Time Series')

    check_kinases(c.input1, c.input2)
    seg = c.segment_points if c.scaling_method == "segmented" else None
    full_df, interact_df, _ = load_and_scale_data(c.estimate_missing_kinases, c.scaling_method, c.split_point, seg,
                                                  input1=c.input1, input2=c.input2)
    P_initial, P_array = build_P_initial(full_df, interact_df)
    K_index, K_array, _ = build_K_data(full_df, interact_df, c.estimate_missing_kinases)
    _, K_data, K_indices, K_indptr = convert_to_sparse(K_array)
    (unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
     kinase_beta_counts, kinase_beta_starts) = precompute_mappings(P_initial, K_index)
    params_initial, bounds = init_parameters(total_alpha, c.lower_bound, c.upper_bound, kinase_beta_counts,
                                             seed=c.start_seed)
    logger.info(f"Starting values seeded with start_seed={c.start_seed}")
    t_max, P_init_dense, time_weights = compute_time_weights(P_array, c.loss_type)
    constraints = build_constraints(c.method, gene_kinase_counts, unique_kinases, total_alpha, kinase_beta_counts,
                                    len(params_initial))
    obj_fun = partial(objective_wrapper, P_init_dense=P_init_dense, t_max=t_max, gene_alpha_starts=gene_alpha_starts,
                      gene_kinase_counts=gene_kinase_counts, gene_kinase_idx=gene_kinase_idx,
                      total_alpha=total_alpha, kinase_beta_starts=kinase_beta_starts,
                      kinase_beta_counts=kinase_beta_counts, K_data=K_data, K_indices=K_indices, K_indptr=K_indptr,
                      time_weights=time_weights, loss_type=c.loss_type,
                      prediction_transform=c.prediction_transform)

    result, x, outcomes = multistart_run_optimization(
        obj_fun=obj_fun, params_initial=params_initial, opt_method=c.method, bounds=bounds,
        constraints=constraints, n_starts=c.n_starts, n_jobs=c.n_jobs, base_seed=c.base_seed,
        init_strategy=c.init_strategy, jitter_scale=c.jitter_scale, prefer_feasible=True, logger=logger,
        progress=progress)

    export_outcomes_to_csv(outcomes, out_dir / "multistart_summary.csv")
    export_params_npz(outcomes, out_dir / "multistart_params.npz")
    if c.plots:
        plot_multistart_summary_runtime_overlay(out_dir / "multistart_summary.csv",
                                                out_path=out_dir / "multistart_fun_vs_rank_runtime.png",
                                                figsize=(8, 8))

    alpha_values, beta_values = extract_parameters(P_initial, gene_kinase_counts, total_alpha, unique_kinases,
                                                   K_index, x)
    P_est, residuals, mse, rmse, mae, mape, r2 = compute_metrics(
        x, P_init_dense, t_max, gene_alpha_starts, gene_kinase_counts, gene_kinase_idx, total_alpha,
        kinase_beta_starts, kinase_beta_counts, K_data, K_indices, K_indptr,
        prediction_transform=c.prediction_transform)
    workbook = out_dir / c.out_file
    # Negative predictions: the summed prediction before the transform (the fitted prediction itself with "none").
    from kinopt.local.objfn import estimated_series
    raw = np.asarray(estimated_series(x, t_max, P_init_dense.shape[0], gene_alpha_starts, gene_kinase_counts,
                                      gene_kinase_idx, total_alpha, kinase_beta_starts, kinase_beta_counts, K_data,
                                      K_indices, K_indptr, prediction_transform="none"), dtype=float)
    pred_check = prediction_check(list(P_initial), raw, logger=logger)
    output_results(P_initial, P_init_dense, P_est, residuals, alpha_values, beta_values, result, mse, rmse, mae,
                   mape, r2, loss_type=c.loss_type, out_file=workbook, out_dir=out_dir,
                   time_points=np.asarray(c.time_points), plots=c.plots,
                   summary_extra={"Prediction transform": c.prediction_transform, "Method": c.method,
                                  "Sites with a negative prediction": int(pred_check["negative"].sum())})

    # KKT diagnostics of the selected solution (multipliers from SLSQP when it reports them).
    labels = extract_parameters(P_initial, gene_kinase_counts, total_alpha, unique_kinases, K_index,
                                np.arange(len(x)))
    param_labels = [""] * len(x)
    for (g, p), ks in labels[0].items():
        for k, i in ks.items():
            param_labels[int(i)] = f"alpha {g} {p} {k}"
    for (k, p), i in labels[1].items():
        param_labels[int(i)] = f"beta {k} {'(protein)' if pd.isna(p) else p}"
    eq_labels = [f"sum alpha {g} {p}" for g, p in P_initial] + [f"sum beta {k}" for k in unique_kinases]
    A, b = constraint_matrix(constraints, len(x))
    grad = np.asarray(jax.grad(obj_fun)(jax.numpy.asarray(x)))
    lower = np.array([lo for lo, _ in bounds], dtype=float)
    upper = np.array([hi for _, hi in bounds], dtype=float)
    kkt = kkt_diagnostics(grad, x, A, b, lower, upper, solver_multipliers=getattr(result, "multipliers", None),
                          eq_labels=eq_labels[:A.shape[0]], param_labels=param_labels)
    # Cross-check with multipliers estimated by least squares from the same gradient (run_config.json and log).
    kkt_est = kkt_diagnostics(grad, x, A, b, lower, upper, solver_multipliers=None,
                              eq_labels=eq_labels[:A.shape[0]], param_labels=param_labels)
    with pd.ExcelWriter(workbook, engine="openpyxl", mode="a") as writer:
        kkt.conditions.assign(source=kkt.source).to_excel(writer, sheet_name="KKT", index=False)
        kkt.multipliers.to_excel(writer, sheet_name="KKT Multipliers", index=False)
        pred_check.to_excel(writer, sheet_name="Prediction Check", index=False)
    for report in (kkt, kkt_est):
        logger.info("KKT diagnostics (" + report.source + " multipliers): " + "; ".join(
            f"{r.condition} {r.residual:.3g} ({'pass' if r.passed else 'fail'})"
            for r in report.conditions.itertuples()))

    if c.copy_to_ode_data_dir is not None:
        copied = copy_workbook_to_ode_data_dir(workbook, c.copy_to_ode_data_dir, True)
        logger.info(f"Copied results workbook to {copied}")

    post_optimization_results(file_path=workbook, out_dir=out_dir, beta_bounds=(c.lower_bound, c.upper_bound))
    if c.fit_analysis:
        from kinopt.fitanalysis.performance import optimization_performance
        optimization_performance(file_path=workbook, out_dir=out_dir)

    best = min((o for o in outcomes if np.array_equal(o.optimized_params, x)), key=lambda o: o.start_id)
    provenance = {
        "kinopt_version": __version__,
        "git": _git_info(),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "config": c.to_dict(),
        "seeds": [int(o.seed) for o in outcomes],
        "selected_start": int(best.start_id),
        "inputs": [{"name": n, "path": str(p), "sha256": _sha256(p), "bytes": Path(p).stat().st_size}
                   for n, p in (("input1", c.input1), ("input2", c.input2))],
        "negative_predictions": {"sites": int(pred_check["negative"].sum()),
                                 "time_points": int(pred_check["negative_points"].sum())},
        "kkt": {"source": kkt.source, "passed": kkt.passed,
                "conditions": kkt.conditions.to_dict(orient="records"),
                "gradient_inf_norm": float(np.max(np.abs(grad))),
                "estimated_multipliers": {"source": kkt_est.source, "passed": kkt_est.passed,
                                          "conditions": kkt_est.conditions.to_dict(orient="records")}},
    }
    (out_dir / "run_config.json").write_text(json.dumps(provenance, indent=2, default=str))

    if c.report:
        organize_output_files(out_dir, genes={gene for gene, _ in P_initial},
                              keep={workbook.name, "run_config.json"})
        create_report(out_dir)
    bundle_path = None
    if c.bundle:
        import shutil
        from kinopt.bundle import make_bundle
        folder = out_dir / f"{out_dir.name}.kinopt"
        bundle_path = make_bundle(out_dir, out_dir=folder, zip=True)
        shutil.rmtree(folder)
        logger.info(f"Run bundle: {bundle_path}")
    logger.info(f"Results in {out_dir}")

    summary = pd.DataFrame([{"start_id": o.start_id, "seed": o.seed, "fun": o.fun, "success": o.success,
                             "constr_violation": o.constr_violation, "runtime_s": o.runtime_s} for o in outcomes])
    return RunResult(config=c, results_dir=out_dir, workbook=workbook, best_objective=float(best.fun),
                     selected_start=int(best.start_id), multistart=summary, kkt=kkt, bundle=bundle_path)


# ----------------------------------------------------------------------------------------------- results

@dataclass
class Results:
    """A results folder read back by `read_results`.

    Attributes:
        results_dir (Path): The folder.
        workbook (Path): The results workbook.
        sheets (dict[str, DataFrame]): Every sheet of the workbook.
        multistart (DataFrame): The multistart summary (one row per start).
        run_config (dict | None): ``run_config.json`` if present.
        best_objective (float): The smallest objective over the starts.
    """

    results_dir: Path
    workbook: Path
    sheets: dict
    multistart: pd.DataFrame
    run_config: dict | None
    best_objective: float


def _find(results_dir: Path, name: str) -> Path:
    for candidate in (results_dir / name, results_dir / "General" / name):
        if candidate.exists():
            return candidate
    hits = sorted(results_dir.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found in {results_dir}")
    return hits[0]


def read_results(results_dir, out_file="kinopt_results.xlsx") -> Results:
    """Read a results folder written by `run` (or by the command line).

    Args:
        results_dir (str | Path): The results folder.
        out_file (str): Name of the workbook.

    Returns:
        Results: Workbook sheets, multistart summary and provenance.
    """
    results_dir = Path(results_dir)
    workbook = _find(results_dir, out_file)
    sheets = pd.read_excel(workbook, sheet_name=None)
    multistart = pd.read_csv(_find(results_dir, "multistart_summary.csv"))
    rc = results_dir / "run_config.json"
    run_config = json.loads(rc.read_text()) if rc.exists() else None
    return Results(results_dir, workbook, sheets, multistart, run_config, float(multistart["fun"].min()))
