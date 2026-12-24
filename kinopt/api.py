"""KinOpt as a library: load a configuration, check the inputs, run the fit, read the results.

The command line (``kinopt run``, ``kinopt-local``) and the GUI (``kinopt-app``) call these same functions::

    from kinopt import api
    config = api.load_config("config.toml", n_starts=8)        # or api.RunConfig(input1=..., network=..., ...)
    report = api.validate_config(config)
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
from kinopt.local.objfn.minfn import LOSS_VERSION, LOSS_VERSIONS, PREDICTION_TRANSFORMS, loss_record
from kinopt.local.objfn.penalties import PENALTY_SETTINGS, check_strength
from kinopt.inputs import InputError, prepare_inputs, resolve_kinase_data_fallback, value_type_name
from kinopt.local.utils.timecols import unit_factor
from kinopt.local.opt.methods import METHOD_ALIASES, METHODS

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

#: Seeds of the multistart: start i uses BASE_SEED + i.
BASE_SEED = 20260115

_PATH_FIELDS = ("input1", "network", "ids", "results_dir", "copy_to_ode_data_dir", "alpha_prior")


@dataclass
class RunConfig:
    """Every setting of a KinOpt run. Defaults are those of the shipped config.toml. The files, ``time_unit`` and
    ``value_type`` have no default: they describe the data, and KinOpt assumes nothing about it.

    Attributes:
        input1 (Path): Time series CSV: the key column of ``ids`` and one column per time, named by the time.
        network (Path): A ptmweave network folder (``ptmweave-network/1``).
        ids (Path): The canonical ids of input1's rows, from ``ptmweave map --key``.
        results_dir (Path): Output folder of the run.
        time_unit (str): Unit of input1's time headers: ``min``, ``h`` or ``s``.
        value_type (str): What input1's values are: ``linear_fc``, ``log2_fc``, ``intensity`` or
            ``log2_intensity``. KinOpt fits linear fold changes.
        baseline (float | str | None): Reference time of intensities, in ``time_unit``, or ``"first"``.
        method (str): Solver; ``scipy-slsqp`` keeps the constraints exactly, the others are approximate.
        n_starts (int): Number of multistart starts.
        jitter_scale (float): Jitter of the starting values, as a fraction of each bound's span.
        start_seed (int): Seed of the starting values; start i of the multistart uses seed ``base_seed + i``.
        base_seed (int): First seed of the multistart.
        loss_type (str): ``base``, ``weighted``, ``softl1``, ``cauchy`` or ``arctan``.
        loss_version (int): Scaling of the ``weighted`` loss: 2, or 1 only to reproduce a run of KinOpt 0.10.0 or 0.11.0
            (it stops too early on fold changes; KNOWN_ISSUES.md, KO1).
        lower_bound (float): Lower bound of β.
        upper_bound (float): Upper bound of β.
        estimate_missing_kinases (bool | None): Deprecated name of ``kinase_data_fallback``: True is ``error``, False is
            ``drop_sites``. Always None after construction.
        scaling_method (str): Scaling of the time series (``none``, ``min_max``, ``log``, ...).
        split_point (int): Split for ``temporal`` scaling.
        segment_points (list[int]): Segments for ``segmented`` scaling.
        prediction_transform (str): ``none`` (default from 0.11.0), ``clip`` (the default up to 0.10.0) or
            ``softplus``; applied in the objective and in Estimated. Negative predictions are flagged per site.
        time_points (list[float] | None): Optional check: the times input1 must have, in minutes. The times
            themselves come from input1's headers; there is no default time grid.
        out_file (str): Name of the results workbook.
        n_jobs (int): Parallel workers of the multistart (-1: all cores).
        init_strategy (str): Multistart starting points: ``hybrid``, ``jitter`` or ``uniform``.
        plots (bool): Draw the per-gene and multistart plots.
        fit_analysis (bool): Run the fit analysis (``kinopt.fitanalysis``) after the fit.
        report (bool): Organize the outputs into folders and write ``report.html``.
        copy_to_ode_data_dir (Path | None): Also copy the workbook into this folder.
        bundle (bool): Write the run bundle ``<results_dir>/<results_dir name>.kinopt.zip`` (see ``kinopt.bundle``).
        alpha_prior (Path | None): Opt-in prior on α: a ptmlink bundle with calibrated probabilities (CC BY-NC-SA
            data; the licence is recorded in the results). None: no prior.
        control_protein (str | None): Protein of the table ``control_dag`` (its sites and their kinases), as an accession or
            a gene symbol of a fitted site. None: the table is empty.
        alpha_prior_strength (float | None): Weight of the prior's penalty; required with ``alpha_prior``.
        kinase_data_fallback (str): A kinase with neither a protein nor a site series: ``drop`` (default: only that
            kinase; the site keeps its others, and their α are flagged as conditional), ``error`` (the run stops) or
            ``drop_sites`` (every site of the kinase is dropped).
        baseline_share (bool): Also fit a constant share b per site, ``b + sum(alpha) = 1`` (default False). The α reported
            are the kinases' shares of the rest. Not with ``scaling_method`` or ``alpha_prior``.
        alpha_uniform_strength (float | None): Optional penalty towards uniform α, 1/|N(i)| (issue #22); None (default):
            off. A ptmlink prior's value wins where it has one. Not with ``baseline_share``.
        beta_uniform_strength (float | None): Optional penalty towards uniform β, 1/|S(k)|, for the kinases with several
            series; None (default): off.
        derivative_strength (float | None): Optional penalty on the difference between observed and predicted slopes over
            time; None (default): off. See ``kinopt.local.objfn.penalties``.
    """

    input1: Path
    network: Path
    ids: Path
    results_dir: Path
    time_unit: str
    value_type: str
    baseline: float | str | None = None
    time_points: list | None = None
    method: str = "scipy-slsqp"
    n_starts: int = 64
    jitter_scale: float = 0.10
    start_seed: int = 20260115
    base_seed: int = BASE_SEED
    loss_type: str = "weighted"
    loss_version: int = LOSS_VERSION
    lower_bound: float = -4.0
    upper_bound: float = 4.0
    estimate_missing_kinases: bool | None = None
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
    alpha_prior: Path | None = None
    alpha_prior_strength: float | None = None
    kinase_data_fallback: str = "drop"
    control_protein: str | None = None
    baseline_share: bool = False
    alpha_uniform_strength: float | None = None
    beta_uniform_strength: float | None = None
    derivative_strength: float | None = None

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
        if self.loss_version not in LOSS_VERSIONS:
            raise ValueError(f"loss_version {self.loss_version!r} is not supported; choose from "
                             f"{', '.join(map(str, LOSS_VERSIONS))}")
        if int(self.n_starts) < 1:
            raise ValueError("n_starts must be at least 1")
        # The default cannot be told from a given "drop" here; load_config and replace see which name was given.
        given = None if self.estimate_missing_kinases is not None and self.kinase_data_fallback == "drop" \
            else self.kinase_data_fallback
        self.kinase_data_fallback = resolve_kinase_data_fallback(given, self.estimate_missing_kinases)
        self.estimate_missing_kinases = None
        unit_factor(self.time_unit)
        self.value_type = value_type_name(self.value_type)
        if self.baseline == "":
            self.baseline = None
        self.control_protein = str(self.control_protein or "").strip() or None
        self.time_points = None if not self.time_points else [float(t) for t in self.time_points]
        if (self.alpha_prior is None) != (self.alpha_prior_strength is None):
            raise ValueError("alpha_prior and alpha_prior_strength are set together")
        if not isinstance(self.baseline_share, bool):
            raise ValueError(f"baseline_share must be true or false, got {self.baseline_share!r}")
        if self.baseline_share and self.scaling_method != "none":
            raise ValueError("baseline_share needs scaling_method = \"none\": the baseline is the level 1 of a fold change")
        if self.baseline_share and self.alpha_prior is not None:
            raise ValueError("baseline_share and alpha_prior cannot be combined: the prior is on shares without a baseline")
        for name in PENALTY_SETTINGS:
            setattr(self, name, check_strength(name, getattr(self, name)))
        if self.baseline_share and self.alpha_uniform_strength is not None:
            raise ValueError("baseline_share and alpha_uniform_strength cannot be combined: uniform α are shares without "
                             "a baseline")
        self.segment_points = [int(p) for p in self.segment_points]

    @property
    def workbook(self) -> Path:
        """Path of the results workbook."""
        return self.results_dir / self.out_file

    def to_dict(self) -> dict:
        """Return the configuration as JSON-serializable values (paths as strings)."""
        out = dataclasses.asdict(self)
        out.pop("estimate_missing_kinases")  # its value is in kinase_data_fallback
        for name in _PATH_FIELDS:
            out[name] = None if out[name] is None else str(out[name])
        return out

    def replace(self, **overrides) -> "RunConfig":
        """Return a copy with some settings changed (unknown names raise TypeError)."""
        return dataclasses.replace(self, **_fallback_settings(overrides))


def _control_protein(name, fitted, genes) -> str | None:
    """The accession of ``control_protein`` among the proteins with a fitted site; None if none is configured.

    Raises:
        InputError: No protein with a fitted site has this accession or symbol, or several have the symbol.
    """
    if name is None:
        return None
    hits = [name] if name in fitted else sorted(a for a in fitted if genes.get(a) == name)
    if len(hits) != 1:
        what = f"is the symbol of several: {', '.join(hits)}; give the accession" if hits else "has no fitted site"
        raise InputError(f"control_protein {name!r} {what}")
    return hits[0]


def _fallback_settings(settings: dict) -> dict:
    """Settings of one source with the deprecated ``estimate_missing_kinases`` replaced by ``kinase_data_fallback``."""
    out = dict(settings)
    old = out.pop("estimate_missing_kinases", None)
    if old is not None:
        out["kinase_data_fallback"] = resolve_kinase_data_fallback(out.get("kinase_data_fallback"), old)
    return out


class UndeclaredInputError(ValueError):
    """The configuration does not say what input1 holds.

    Attributes:
        names (list): The missing settings, of ``time_unit`` and ``value_type``.
    """

    def __init__(self, path, names):
        self.names = list(names)
        super().__init__(f"{path} does not declare [kinopt] {' and '.join(names)}: time_unit is min, h or s; value_type is "
                         "linear_fc, log2_fc, intensity or log2_intensity")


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
        "network": data_dir / kin.get("network", "network"),
        "ids": data_dir / kin.get("ids", "ids.csv"),
        "results_dir": root / paths.get("results_dir", "results"),
        "out_file": kin.get("out_file", "kinopt_results.xlsx"),
    }
    if kin.get("alpha_prior"):
        values["alpha_prior"] = data_dir / kin["alpha_prior"]
    if "input2" in kin and "network" not in kin:
        raise ValueError(f"{path}: input2 is no longer read. Set [kinopt] network to a ptmweave network folder and ids to "
                         "the output of `ptmweave map --key`; `kinopt convert-input2` makes a network from input2.csv")
    simple = {f.name for f in dataclasses.fields(RunConfig)} - set(values) - set(_PATH_FIELDS)
    if {"estimate_missing_kinases", "kinase_data_fallback"} & set(overrides):  # an override replaces either name
        kin = {k: v for k, v in kin.items() if k not in ("estimate_missing_kinases", "kinase_data_fallback")}
    kin = _fallback_settings(kin)
    for key in simple:
        if key in kin:
            values[key] = kin[key]
    # A config.toml without these optional keys keeps the values used before they existed (as kinopt-local did).
    values.setdefault("n_starts", 10)
    values.setdefault("jitter_scale", 0.20)
    unknown = set(overrides) - {f.name for f in dataclasses.fields(RunConfig)}
    if unknown:
        raise TypeError(f"Unknown settings: {', '.join(sorted(unknown))}")
    values.update(_fallback_settings(overrides))
    absent = [k for k in ("time_unit", "value_type") if not values.get(k)]
    if absent:
        raise UndeclaredInputError(path, absent)
    return RunConfig(**values)


# ----------------------------------------------------------------------------------------------- validation

@dataclass
class ValidationReport:
    """Result of `validate_inputs`.

    Attributes:
        checks (DataFrame): One row per check: 'check', 'status' (``ok``, ``warning``, ``error``), 'count',
            'detail'.
        coverage (dict): Counts: sites, kinases, kinases_with_series, input1_rows, unresolved, edges (kinase-site
            pairs) and network_edges.
        skipped (DataFrame): Sites that a run drops (``GeneID``, ``Psite``, ``reason``).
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


def validate_inputs(input1, network, ids, time_unit, value_type, baseline=None, time_points=None,
                    estimate_missing_kinases=None, kinase_data_fallback=None, kinase_drive=None) -> ValidationReport:
    """Check the inputs before a run, with the code the run itself uses, and count what it would leave out.

    Args:
        input1 (str | Path | DataFrame): Time series: the key column of ``ids`` and one column per time.
        network (str | Path): A ``ptmweave-network/1`` folder.
        ids (str | Path | DataFrame): Output of ``ptmweave map --key``.
        time_unit (str): Unit of the time headers.
        value_type (str): What the values are.
        baseline (float | str | None): Reference time of intensities, or ``"first"``.
        time_points (list | None): Optional check: the expected times in minutes.
        estimate_missing_kinases (bool | None): Deprecated name of ``kinase_data_fallback``.
        kinase_data_fallback (str | None): As the run setting; ``error`` reports an error, the others a warning.
        kinase_drive (dict | None): The study's declared drive (set by `validate_study`).

    Returns:
        ValidationReport: Checks, coverage and the sites a run would skip.
    """
    fallback = resolve_kinase_data_fallback(kinase_data_fallback, estimate_missing_kinases)
    rows = []

    def add(check, status, count=0, detail=""):
        rows.append({"check": check, "status": status, "count": int(count), "detail": detail})

    skipped = pd.DataFrame(columns=["GeneID", "Psite", "reason"])
    try:
        p = prepare_inputs(input1, network, ids, time_unit, value_type, baseline, time_points,
                           kinase_data_fallback=fallback, kinase_drive=kinase_drive)
    except ValueError as exc:  # InputError, and undeclared units
        add("inputs readable", "error", 1, str(exc))
        return ValidationReport(pd.DataFrame(rows), {}, skipped)
    prov, ident, values = (p.record[k] for k in ("network_provenance", "identifiers", "values"))
    add("inputs readable", "ok")
    add("times", "ok", len(p.time_points), f"{', '.join(f'{t:g}' for t in p.time_points)} min")
    add("values", "ok", detail=f"{values['value_type']}, fitted as linear fold changes")
    lost = values["series_without_baseline"]
    add("series without a baseline value", "warning" if lost else "ok", len(lost), ", ".join(lost[:10]))
    un = ident["unresolved"]
    add("unresolved input1 rows", "warning" if un else "ok", len(un),
        "not fitted: " + "; ".join(f"{u['input']} ({u['status']})" for u in un[:10]) if un else "")
    add("unmapped network entities", "warning" if prov["unmapped"] else "ok", len(prov["unmapped"]),
        ", ".join(u["entity"] for u in prov["unmapped"][:10]))
    left = prov["edges_left_out"]
    n = left.get("phosphatase", 0)
    add("phosphatase edges", "warning" if n else "ok", n, "sign -1: reported, not fitted" if n else "")
    others = {k: v for k, v in left.items() if k != "phosphatase"}
    add("other network edges not fitted", "ok", sum(others.values()), ", ".join(f"{k} {v}" for k, v in others.items()))
    kinds = ", ".join(f"{db} {e['score_kind']}" for db, e in prov["sources"].items() if e["edges_used"])
    add("scores", "ok", detail=f"{kinds}: recorded, not used as weights" if kinds else "")
    lic = prov["licences"]
    limits = [t for t, on in (("non-commercial", lic["non_commercial"]), ("no redistribution", lic["no_redistribution"])) if on]
    add("network licence", "warning" if limits else "ok", detail=", ".join([*lic["licences"], *limits]))
    kinases = sorted({k for ks in p.interactions["Kinase"] for k in ks})
    if p.missing_kinases:
        names = ", ".join(f"{k} ({p.genes[k]})" if k in p.genes else k for k in p.missing_kinases[:20])
        if fallback == "error":
            add("kinase without series", "error", len(p.missing_kinases),
                f"{names}; add their series, or set kinase_data_fallback to drop or drop_sites")
        else:
            what = "dropped" if fallback == "drop" else "dropped with their sites"
            add("kinase without series", "warning", len(p.missing_kinases),
                f"{what}: {names}; {len(p.dropped_edges)} edges lost, {len(p.skipped)} sites not fitted")
        skipped = p.skipped
        cond = p.record["kinase_data"]["conditional_sites"]
        if cond:
            add("sites that lost a kinase", "warning", len(cond), "their weights are conditional on the drop: "
                + ", ".join(s["site_id"] for s in cond[:10]))
    else:
        add("kinase without series", "ok")
    data = p.record["kinase_data"]
    if data["declared_drives"]:
        add("declared kinase drives", "ok", len(data["declared_drives"]), "no data; the drive is the series: "
            + ", ".join(d["kinase"] for d in data["declared_drives"][:10]))
    if data["drives_not_used"]:
        add("declared drives not used", "warning", len(data["drives_not_used"]), "measured, so the data are used here, but "
            "PhosKinTime uses the drive: " + ", ".join(data["drives_not_used"][:10]))
    if data["own_site_edges"]:
        add("kinases acting on their own fitted site", "warning", len(data["own_site_edges"]), "such a kinase can explain its "
            "site with the site's own series: " + ", ".join(e["target_id"] for e in data["own_site_edges"][:10]))
    if p.interactions.empty:
        add("fitted sites", "error", 1, "no site of input1 has a phosphorylation edge in the network")
    with_series = len(set(kinases) - set(p.missing_kinases))
    coverage = {"input1_rows": ident["resolved"] + len(un), "unresolved": len(un), "sites": len(p.interactions),
                "kinases": len(kinases), "kinases_with_series": with_series,
                "edges": int(p.interactions["Kinase"].map(len).sum()), "network_edges": len(p.network.edges)}
    add("coverage", "ok", coverage["sites"], f"{coverage['sites']} sites, {coverage['kinases']} kinases ({with_series} with "
        f"input1 series), {coverage['edges']} kinase-site edges")
    return ValidationReport(pd.DataFrame(rows), coverage, skipped.reset_index(drop=True))


def validate_config(config: RunConfig) -> ValidationReport:
    """`validate_inputs` with the files and declarations of a RunConfig."""
    c = config
    return validate_inputs(c.input1, c.network, c.ids, c.time_unit, c.value_type, c.baseline, c.time_points,
                           kinase_data_fallback=c.kinase_data_fallback)


# ------------------------------------------------------------------------------------------------------ run

@dataclass
class RunResult:
    """Result of `run`.

    Attributes:
        config (RunConfig): The configuration used.
        results_dir (Path): Output folder.
        workbook (Path): Results workbook.
        best_objective (float): Objective of the selected start (with a prior: loss plus penalty).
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


#: File in the results folder with the series the model used (accessions, times in minutes, scaled as configured).
FITTED_SERIES = "fitted_series.csv"
#: What the baseline share is; copied into every result that has one.
BASELINE_MEANING = ("prediction = b + (1 - b) * sum(alpha * activity), 0 <= b <= 1: b is the part of the site that stays at its "
                    "reference level; alpha are the kinases' shares of the rest and sum to 1")
#: What the signs of the weights mean; copied into every result.
WEIGHT_SIGNS = {
    "alpha": "share of a site's signal assigned to a kinase: 0 <= alpha <= 1, sum 1 per site; never negative",
    "beta": "weight of a kinase's own series (protein or site) in its activity: between the configured bounds, sum 1 per "
            "kinase. A negative beta is kept: it means the component counts against the kinase's activity (it falls when "
            "the activity rises). It is a fitted coefficient, not evidence of inhibition, and is never clipped",
}


def _input_files(c: RunConfig) -> list:
    """Name, path, sha256 and size of every input file."""
    from kinopt.inputs import read_network
    files = {"input1": c.input1, "ids": c.ids}
    files.update({f"network_{k}": p for k, p in read_network(c.network).files.items()})
    if c.alpha_prior is not None:
        files.update(alpha_prior_manifest=c.alpha_prior / "manifest.json", alpha_prior_edges=c.alpha_prior / "edges.parquet")
    missing = [f"{n} ({p})" for n, p in files.items() if not Path(p).is_file()]
    if missing:
        raise InputError(f"input files not found: {', '.join(missing)}")
    return [{"name": n, "path": str(p), "sha256": _sha256(p), "bytes": Path(p).stat().st_size} for n, p in files.items()]


def _log_inputs(prepared, logger) -> None:
    """Log what the inputs are and everything that is not fitted."""
    rec = prepared.record
    prov, lic = rec["network_provenance"], rec["network_provenance"]["licences"]
    logger.info(f"Times (min): {', '.join(f'{t:g}' for t in prepared.time_points)}; values: {rec['values']['value_type']}")
    logger.info(f"Network {prov['format']}: {prov['edges_used']} edges fitted ({prov['kinase_site_pairs']} kinase-site "
                f"pairs), not fitted: {prov['edges_left_out'] or 'none'}; scores are not used as weights")
    logger.info(f"Network licences: {', '.join(lic['licences'])}; non-commercial: {lic['non_commercial']}; "
                f"no redistribution: {lic['no_redistribution']}")
    for u in rec["identifiers"]["unresolved"]:
        logger.warning(f"input1 row {u['input']!r} has no canonical id ({u['status']}: {u['reason']}); not fitted")
    for k in rec["values"]["series_without_baseline"]:
        logger.warning(f"input1 row {k!r} has no value at the baseline; not fitted")
    data = rec["kinase_data"]
    for d in data["declared_drives"]:
        logger.info(f"Kinase {d['kinase']} ({d['gene']}) has no data; its series is the declared drive ({d['kind']}, source "
                    f"{d['source'] or 'not given'}), multiplied by {d['scale_factor']:g} to be 1 at {d['reference_min']:g} min")
    if data["drives_not_used"]:
        logger.warning(f"Declared drives not used, because the kinases have data: {', '.join(data['drives_not_used'])}. "
                       "PhosKinTime uses the drive")
    for e in data["own_site_edges"]:
        logger.warning(f"Kinase {e['source_id']} acts on its own site {e['target_id']}, whose series is also part of the "
                       "kinase's activity: a high weight there can be the site explaining itself")
    for k in data["kinases_without_data"]:
        logger.warning(f"Kinase {k['kinase']} ({k['gene']}) has no data; kinase_data_fallback = {data['fallback']!r} "
                       f"removes it from {len(k['lost_sites'])} site(s): {', '.join(k['lost_sites'])}")
    for s in data["conditional_sites"]:
        logger.warning(f"Site {s['site_id']} lost {', '.join(s['lost_kinases'])}; the weights of its remaining kinases "
                       f"({', '.join(s['remaining_kinases'])}) are conditional on the drop")
    for r in prepared.skipped.itertuples():
        logger.warning(f"Site {r.GeneID} {r.Psite} dropped: {r.reason}")


def _dropped_sheet(prepared) -> pd.DataFrame:
    """The workbook's sheet of every kinase-site pair that ``kinase_data_fallback`` removed."""
    from kinopt.inputs import site_id
    d, genes = prepared.dropped_edges, prepared.genes
    return pd.DataFrame({"Kinase": d["kinase"], "Gene": d["protein"], "Psite": d["psite"],
                         "Kinase Has Data": d["kinase_has_data"], "Site Fitted": d["site_fitted"],
                         "Remaining Kinases": d["remaining_kinases"],
                         "Site ID": [site_id(g, p) for g, p in zip(d["protein"], d["psite"])],
                         "Gene Symbol": d["protein"].map(genes.get), "Kinase Symbol": d["kinase"].map(genes.get)})


def _metadata_sheet(prepared, prior, baseline_share=False) -> pd.DataFrame:
    """The workbook's Metadata sheet: what the numbers are, where the network came from and under which licences."""
    rec, prov = prepared.record, prepared.record["network_provenance"]
    lic = prov["licences"]
    rows = {
        "kinopt_version": __version__, "identifiers": "ptmweave canonical ids (UniProt accession, ACC-RES-POS-PTM)",
        "time_unit": "min", "input_time_unit": rec["time"]["time_unit"], "value_type": "linear_fc",
        "input_value_type": rec["values"]["value_type"], "baseline": rec["values"]["baseline"],
        "network_format": prov["format"], "network_input_sha256": prov["input_sha256"],
        "network_edges_sha256": prov["edges_sha256"], "network_edges_file": prov["edges_file"], "network_licences": "; ".join(lic["licences"]),
        "network_non_commercial": lic["non_commercial"], "network_no_redistribution": lic["no_redistribution"],
        "kinase_data_fallback": rec["kinase_data"]["fallback"],
        "kinases_without_data": "; ".join(k["kinase"] for k in rec["kinase_data"]["kinases_without_data"]) or "none",
        "declared_drives": "; ".join(sorted(prepared.driven_kinases)) or "none",
        "sites_that_lost_a_kinase": len(rec["kinase_data"]["conditional_sites"]),
        "conditional_weights": rec["kinase_data"]["conditional_weights"],
        "score_used_as_weight": False, "alpha_sign": WEIGHT_SIGNS["alpha"], "beta_sign": WEIGHT_SIGNS["beta"],
        "baseline_share": BASELINE_MEANING if baseline_share else "not fitted",
        "alpha_prior": "none" if prior is None else f"ptmlink probability, strength {prior.strength:g}",
    }
    if prior is not None:
        rows["alpha_prior_licences"] = "; ".join(prior.record["licences"]["licences"])
    return pd.DataFrame({"key": list(rows), "value": list(rows.values())})


_STUDY_DECIDES = ("input1", "input2", "ids", "network", "time_unit", "value_type", "baseline")


def _study_settings(folder, config, settings: dict) -> tuple[dict, Path | None]:
    """The fit settings of a study run and the file they were read from.

    ``config`` if given, else the study's own ``kinopt.toml`` if there is one, else no file; then ``settings``. Both
    files hold a ``[kinopt]`` table. The study's ``config.toml`` is PhosKinTime's and is never used.
    """
    import tomllib
    from kinopt.inputs.study import SETTINGS_FILE
    fixed = sorted(set(_STUDY_DECIDES) & set(settings))
    if fixed:
        raise TypeError(f"the study folder decides {', '.join(fixed)}")
    if config is None:
        root = Path(folder).expanduser().resolve()
        config = (root.parent if root.is_file() else root) / SETTINGS_FILE
        if not config.is_file():
            return settings, None
        try:
            raw = tomllib.loads(config.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise InputError(f"study: cannot read {config}: {exc}") from None
        table = raw.get("kinopt")
        if set(raw) != {"kinopt"} or not isinstance(table, dict):
            raise InputError(f"study: {config} holds one table, [kinopt], with fit settings; found "
                             f"{', '.join(sorted(raw)) or 'nothing'}")
        known = {f.name for f in dataclasses.fields(RunConfig)} - {*_STUDY_DECIDES, "results_dir"}
        wrong = sorted(set(table) - known)
        if wrong:
            raise InputError(f"study: {config}: {', '.join(wrong)} cannot be set here (the study folder decides the inputs; "
                             "other names are not KinOpt settings)")
    # The inputs named here are replaced by the study's; only the other settings are kept.
    c = load_config(config, time_unit="min", value_type="linear_fc", baseline=None)
    keep = {f.name: getattr(c, f.name) for f in dataclasses.fields(RunConfig) if f.name not in (*_STUDY_DECIDES, "results_dir")}
    # load_config keeps the values of old configs without these keys; a study has no old behaviour to keep.
    named = tomllib.loads(Path(config).read_text(encoding="utf-8")).get("kinopt") or {}
    named = {**named, **(named.get("modes") or {}).get("local", {})}
    for f in dataclasses.fields(RunConfig):
        if f.name in ("n_starts", "jitter_scale") and f.name not in named:
            keep[f.name] = f.default
    return {**keep, **_fallback_settings(settings)}, Path(config).resolve()


def run_study(folder, condition=None, results_dir=None, config=None, progress=None, quiet=False, **settings) -> RunResult:
    """Run the fit on a PhosKinTime study folder (see `kinopt.inputs.read_study`).

    The study's own files are only read. The tables made from them are written to ``<results_dir>/study/`` and fitted
    by `run`, so the results and the bundle are those of any other run; ``run_config.json`` also has ``study``.

    Args:
        folder (str | Path): The study folder.
        condition (str | None): The condition to fit; needed when the data have several.
        results_dir (str | Path | None): Output folder (default ``<study>/results_kinopt``).
        config (str | Path | None): A KinOpt config.toml for the fit settings; its inputs and results folder are not
            used. None: the study's ``kinopt.toml`` if it has one, else the defaults of `RunConfig`.
        progress, quiet: As for `run`.
        **settings: Fit settings, by `RunConfig` field name.

    Returns:
        RunResult: Summary of the run.

    Raises:
        InputError: The study cannot be read, or its data cannot be fitted.
        TypeError: A setting that the study decides, or an unknown one.
    """
    from kinopt.inputs.study import RESULTS_FOLDER, read_study, write_study_inputs
    settings, source = _study_settings(folder, config, settings)
    study = read_study(folder, condition)
    study.record["settings_file"] = None if source is None else str(source)
    out = Path(results_dir) if results_dir is not None else study.folder / RESULTS_FOLDER
    return run(RunConfig(results_dir=out, **write_study_inputs(study, out / "study"), **settings), progress, quiet,
               study=study.record)


def validate_study(folder, condition=None, config=None) -> ValidationReport:
    """`validate_config` for a study folder; nothing is written.

    Args:
        folder (str | Path): The study folder.
        condition (str | None): The condition to fit.
        config (str | Path | None): As for `run_study`.

    Returns:
        ValidationReport: Checks, coverage and the sites a run would skip.
    """
    from kinopt.inputs import read_study
    try:
        settings, _ = _study_settings(folder, config, {})
        study = read_study(folder, condition)
    except InputError as exc:
        rows = [{"check": "study readable", "status": "error", "count": 1, "detail": str(exc)}]
        return ValidationReport(pd.DataFrame(rows), {}, pd.DataFrame(columns=["GeneID", "Psite", "reason"]))
    report = validate_inputs(study.input1, study.network, study.ids, "min", "linear_fc", None, settings.get("time_points"),
                             kinase_data_fallback=settings.get("kinase_data_fallback"),
                             kinase_drive=study.record["kinase_drive"])
    lost = [s for v in study.record["layers"].values() for s in v["series_without_baseline"]]
    rows = [{"check": "study readable", "status": "ok", "count": 0, "detail": f"condition {study.record['condition']}"},
            {"check": "study series without a baseline value", "status": "warning" if lost else "ok", "count": len(lost),
             "detail": ", ".join(lost[:10])}]
    report.checks = pd.concat([pd.DataFrame(rows), report.checks], ignore_index=True)
    return report


def run(config: RunConfig, progress=None, quiet=False, study=None) -> RunResult:
    """Run the fit with a RunConfig and write the results to ``config.results_dir``.

    Writes the same outputs as the command line: the workbook (sheets Alpha Values, Beta Values, Summary,
    Observed, Estimated, Residuals, KKT, KKT Multipliers, Prediction Check,
    Dropped Kinase Edges and Metadata), the multistart summary and
    parameters, the constraint checks, and, if enabled, the plots, the fit analysis and the HTML report; plus
    ``run_config.json`` (the resolved configuration, seeds, versions and input sha256s). A site whose fitted
    prediction is negative at any time point is flagged in "Prediction Check" and in a warning.

    Args:
        config (RunConfig): The run settings.
        progress (callable | None): Called as ``progress(done, total, outcome)`` each time a start finishes.
        quiet (bool): Show only warnings and errors on the console (and no report tables); the log file in
            ``<results_dir>/logs`` is complete either way.
        study (dict | None): The record of the study folder the inputs were made from (set by `run_study`).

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
    from kinopt.inputs import read_alpha_prior, site_id
    from kinopt.local.objfn.minfn import alpha_prior_penalty, weighted_loss_sums
    from kinopt.local.objfn.penalties import SUMMARY_LABELS, build_penalties
    from kinopt.local.optcon.baseline import BASELINE, HIGH_BASELINE, add_baseline, split_baseline
    from kinopt.local.optcon.construct import check_kinases
    from kinopt.local.utils.iodata import (copy_workbook_to_ode_data_dir, create_report, load_and_scale_data,
                                           organize_output_files)
    from kinopt.local.utils.params import compute_metrics, extract_parameters, prediction_check
    from kinopt.optimality.checks import post_optimization_results
    from kinopt.optimality.kkt_diagnostics import constraint_matrix, kkt_diagnostics, kkt_verdict

    c = config
    out_dir = Path(c.results_dir)
    log_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KINOPT_LOG_DIR"] = str(log_dir)  # worker processes log to the same folder
    os.environ["KINOPT_CONSOLE_LEVEL"] = "WARNING" if quiet else "INFO"  # and show the same on the console
    logger = setup_logger(log_dir=log_dir)
    logger.info('[Local Optimization] Started - Kinase Phosphorylation Time Series')

    inputs_used = _input_files(c)  # hashed before reading: the record names the bytes the run started from
    prepared = prepare_inputs(c.input1, c.network, c.ids, c.time_unit, c.value_type, c.baseline, c.time_points,
                              kinase_data_fallback=c.kinase_data_fallback, kinase_drive=(study or {}).get("kinase_drive"))
    if prepared.interactions.empty:
        gone = f" of a kinase with data; without data: {', '.join(prepared.missing_kinases)}" if prepared.missing_kinases else ""
        raise InputError(f"no site of input1 has a phosphorylation edge in the network{gone}")
    if prepared.missing_kinases and c.kinase_data_fallback == "error":
        raise InputError(f"kinases without any input1 series: {', '.join(prepared.missing_kinases)}; add their series, or "
                         "set kinase_data_fallback to drop (only these kinases) or drop_sites (their sites)")
    c = c.replace(time_points=prepared.time_points)  # the resolved configuration has the times, in minutes
    genes = prepared.genes
    _log_inputs(prepared, logger)
    for layer in (study or {}).get("layers", {}).values():
        for s in layer["series_without_baseline"]:
            logger.warning(f"Study sheet {layer['sheet']!r}: {s} has no value at the baseline; left out")
    check_kinases(prepared.series, prepared.interactions)
    seg = c.segment_points if c.scaling_method == "segmented" else None
    full_df, interact_df, _ = load_and_scale_data(c.scaling_method, c.split_point, seg, prepared)
    # The series the model used: the readouts and the bundle are computed from this file.
    full_df.to_csv(out_dir / FITTED_SERIES, index=False)
    prepared.excluded_edges.to_csv(out_dir / "network_edges_not_fitted.csv", index=False)
    if c.baseline_share:
        full_df, interact_df = add_baseline(full_df, interact_df)
    P_initial, P_array = build_P_initial(full_df, interact_df)
    control_protein = _control_protein(c.control_protein, {g for g, _ in P_initial}, genes)
    K_index, K_array, _ = build_K_data(full_df, interact_df, c.kinase_data_fallback == "error")
    _, K_data, K_indices, K_indptr = convert_to_sparse(K_array)
    (unique_kinases, gene_kinase_counts, gene_alpha_starts, gene_kinase_idx, total_alpha,
     kinase_beta_counts, kinase_beta_starts) = precompute_mappings(P_initial, K_index)
    params_initial, bounds = init_parameters(total_alpha, c.lower_bound, c.upper_bound, kinase_beta_counts,
                                             seed=c.start_seed)
    logger.info(f"Starting values seeded with start_seed={c.start_seed}")
    t_max, P_init_dense, time_weights = compute_time_weights(P_array, c.loss_type)
    scale = 1.0  # from the loss as fitted to its version 2
    if c.loss_type == "weighted":
        try:
            total, explained = weighted_loss_sums(P_init_dense, time_weights)
        except ValueError as exc:
            raise InputError(str(exc)) from None
        scale = total / explained if c.loss_version == 1 else 1.0
    if c.loss_version == 1:
        logger.warning("loss_version = 1: the loss of KinOpt 0.10.0 and 0.11.0, only to reproduce an old run; it can stop "
                       "far from the best fit (KNOWN_ISSUES.md, KO1)")
    constraints = build_constraints(c.method, gene_kinase_counts, unique_kinases, total_alpha, kinase_beta_counts,
                                    len(params_initial))
    prior = None
    if c.alpha_prior is not None:
        prior = read_alpha_prior(c.alpha_prior, c.alpha_prior_strength, {k: v["Kinases"] for k, v in P_initial.items()})
        logger.info(f"Prior on alpha from ptmlink: {prior.record['sites_with_prior']} of {prior.record['sites']} sites, "
                    f"strength {prior.strength:g}; licence {', '.join(prior.record['licences']['licences'])}")
    prior_args = {} if prior is None else {"alpha_prior": prior.mean, "alpha_prior_strength": prior.strength}
    penalties = build_penalties(c.alpha_uniform_strength, c.beta_uniform_strength, c.derivative_strength,
                                P=P_init_dense, time_points=np.asarray(c.time_points, dtype=float), loss_type=c.loss_type,
                                gene_alpha_starts=gene_alpha_starts, gene_kinase_counts=gene_kinase_counts,
                                kinase_beta_starts=kinase_beta_starts, kinase_beta_counts=kinase_beta_counts,
                                total_alpha=total_alpha, alpha_prior_mean=None if prior is None else prior.mean)
    if penalties is not None:  # passed only when on: without them the objective is called exactly as before
        prior_args["penalties"] = penalties
        on = {k: v for k, v in penalties.record().items() if isinstance(v, dict)}
        logger.info("Penalties: " + "; ".join(f"{k} strength {v['strength']:g}" for k, v in on.items())
                    + f"; scale {penalties.scale:.6g}")
        if penalties.beta_strength is not None and not penalties.n_kinases:
            logger.warning("beta_uniform_strength has no effect: no kinase has several series (with one series β is 1)")
    obj_fun = partial(objective_wrapper, P_init_dense=P_init_dense, t_max=t_max, gene_alpha_starts=gene_alpha_starts,
                      gene_kinase_counts=gene_kinase_counts, gene_kinase_idx=gene_kinase_idx,
                      total_alpha=total_alpha, kinase_beta_starts=kinase_beta_starts,
                      kinase_beta_counts=kinase_beta_counts, K_data=K_data, K_indices=K_indices, K_indptr=K_indptr,
                      time_weights=time_weights, loss_type=c.loss_type,
                      prediction_transform=c.prediction_transform, loss_version=c.loss_version, **prior_args)

    result, x, outcomes = multistart_run_optimization(
        obj_fun=obj_fun, params_initial=params_initial, opt_method=c.method, bounds=bounds,
        constraints=constraints, n_starts=c.n_starts, n_jobs=c.n_jobs, base_seed=c.base_seed,
        init_strategy=c.init_strategy, jitter_scale=c.jitter_scale, prefer_feasible=True, logger=logger,
        progress=progress, stiff=c.loss_type == "weighted" and c.loss_version == 2,
        legacy_scale=scale if c.loss_version == 1 else None)

    export_outcomes_to_csv(outcomes, out_dir / "multistart_summary.csv")
    # What is reported: the fitted parameters; with a baseline, the kinases' shares of the rest, and b on its own.
    sites, kinases, alpha_counts, n_alpha, x_out, baseline = P_initial, unique_kinases, gene_kinase_counts, total_alpha, x, None
    if c.baseline_share:
        def split(p):
            return split_baseline(p, gene_kinase_counts, total_alpha, unique_kinases, kinase_beta_starts)
        all_params, all_shares = split(np.stack([o.optimized_params for o in outcomes]))
        export_params_npz(outcomes, out_dir / "multistart_params.npz", all_params, all_shares)
        (x_out,), (b_sites,) = split(x)
        baseline = dict(zip(P_initial, map(float, b_sites)))
        sites = {key: {**v, "Kinases": v["Kinases"][:-1]} for key, v in P_initial.items()}
        kinases = [k for k in unique_kinases if k != BASELINE]
        alpha_counts, n_alpha = gene_kinase_counts - 1, total_alpha - len(P_initial)
    else:
        export_params_npz(outcomes, out_dir / "multistart_params.npz")
    if c.plots:
        plot_multistart_summary_runtime_overlay(out_dir / "multistart_summary.csv",
                                                out_path=out_dir / "multistart_fun_vs_rank_runtime.png",
                                                figsize=(8, 8))

    alpha_values, beta_values = extract_parameters(sites, alpha_counts, n_alpha, kinases, K_index, x_out)
    # How each beta came about: a kinase with one series has beta = 1 by the constraint, not from the data.
    driven = prepared.driven_kinases
    beta_status = {k: "declared_drive" if k in driven else "fixed_single_series" if len(K_index[k]) == 1 else "fitted"
                   for k in kinases}
    high_sites = [key for key, b in (baseline or {}).items() if b > HIGH_BASELINE]
    for g, p in high_sites:
        logger.warning(f"Site {g} {p}: the baseline share is {baseline[(g, p)]:.3f}; the site hardly follows its kinases, so "
                       "their shares mean little")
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
                   time_points=np.asarray(c.time_points), plots=c.plots, genes=genes,
                   conditional=prepared.conditional_sites, beta_status=beta_status,
                   baseline=baseline, high_baseline=set(high_sites),
                   summary_extra={"Prediction transform": c.prediction_transform, "Method": c.method,
                                  "Loss version": c.loss_version,
                                  "Sites with a negative prediction": int(pred_check["negative"].sum()),
                                  **({} if prior is None else {"Alpha prior penalty (in the objective)": float(
                                      alpha_prior_penalty(x, prior.mean, prior.strength, len(P_initial)))}),
                                  **({} if penalties is None else {SUMMARY_LABELS[k]: float(v) for k, v in penalties.terms(
                                      x, np.asarray(P_est, dtype=float) if penalties.needs_prediction else None).items()})})

    # KKT diagnostics of the selected solution (multipliers from SLSQP when it reports them).
    labels = extract_parameters(P_initial, gene_kinase_counts, total_alpha, unique_kinases, K_index,
                                np.arange(len(x)))
    param_labels = [""] * len(x)
    for (g, p), ks in labels[0].items():
        for k, i in ks.items():
            param_labels[int(i)] = f"baseline {g} {p}" if k == BASELINE else f"alpha {g} {p} {k}"
    for (k, p), i in labels[1].items():
        param_labels[int(i)] = "constant series" if k == BASELINE else f"beta {k} {'(protein)' if pd.isna(p) else p}"
    eq_labels = [f"sum alpha {g} {p}" for g, p in P_initial] + [f"sum beta {k}" for k in unique_kinases]
    A, b = constraint_matrix(constraints, len(x))
    grad = np.asarray(jax.grad(obj_fun)(jax.numpy.asarray(x)))
    lower = np.array([lo for lo, _ in bounds], dtype=float)
    upper = np.array([hi for _, hi in bounds], dtype=float)
    kkt = kkt_verdict(grad, x, A, b, lower, upper, getattr(result, "multipliers", None), scale,
                      eq_labels=eq_labels[:A.shape[0]], param_labels=param_labels)
    # Cross-check with multipliers estimated by least squares from the same gradient (run_config.json and log).
    kkt_est = kkt_diagnostics(grad * scale, x, A, b, lower, upper, solver_multipliers=None,
                              eq_labels=eq_labels[:A.shape[0]], param_labels=param_labels)
    with pd.ExcelWriter(workbook, engine="openpyxl", mode="a") as writer:
        kkt.conditions.assign(source=kkt.source).to_excel(writer, sheet_name="KKT", index=False)
        kkt.multipliers.to_excel(writer, sheet_name="KKT Multipliers", index=False)
        pred_check["Site ID"] = [site_id(g, p) for g, p in P_initial]
        pred_check["Gene Symbol"] = [genes.get(g) for g, _ in P_initial]
        pred_check.to_excel(writer, sheet_name="Prediction Check", index=False)
        _dropped_sheet(prepared).to_excel(writer, sheet_name="Dropped Kinase Edges", index=False)
        _metadata_sheet(prepared, prior, c.baseline_share).to_excel(writer, sheet_name="Metadata", index=False)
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
        "inputs": inputs_used,
        **prepared.record,
        **({} if study is None else {"study": study}),
        "genes": {a: genes[a] for a in sorted({*prepared.series["GeneID"], *prepared.dropped_edges["kinase"]}) if a in genes},
        "loss": {**loss_record(c.loss_type, c.loss_version),
                 **({} if penalties is None else {"penalties": penalties.record(), "comparable": "objective values only "
                                                  "with the same type, version and penalties"})},
        "baseline_share": {"fitted": False} if baseline is None else {
            "fitted": True, "meaning": BASELINE_MEANING, "high_above": HIGH_BASELINE,
            "high_sites": [site_id(g, p) for g, p in high_sites]},
        "control_protein": control_protein,
        "weight_signs": WEIGHT_SIGNS,
        "alpha_prior": None if prior is None else {**prior.record, "means": [None if m != m else m for m in prior.mean.tolist()]},
        "negative_predictions": {"sites": int(pred_check["negative"].sum()),
                                 "time_points": int(pred_check["negative_points"].sum())},
        "kkt": {"source": kkt.source, "passed": kkt.passed,
                "conditions": kkt.conditions.to_dict(orient="records"),
                "gradient_inf_norm": float(np.max(np.abs(grad))) * scale,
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
