"""Network readout of a finished run: every ``kinopt.analysis`` table from a results folder.

This replaces KinOpt 0.10's scripts ``kinopt_network_readout.py`` and ``curve_similarity.py`` (removed in 0.11.0),
without hard-coded paths: the inputs, time grid, scaling, bounds and prediction transform come from the run's
``run_config.json``. The same tables go into the run bundle; ``kinopt readout`` and ``kinopt similarity`` write
them as CSV.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TIME_COLUMNS = [f"x{i}" for i in range(1, 15)]


@dataclass
class RunData:
    """What the analyses need from a results folder.

    Attributes:
        alpha (DataFrame): Alpha Values sheet.
        beta (DataFrame): Beta Values sheet.
        series (DataFrame | None): input1 scaled as in the run (None if input1 is no longer available).
        observed (DataFrame): Observed sheet.
        estimated (DataFrame): Estimated sheet.
        time_points (list[float]): Time grid (min).
        transform (str): The run's prediction_transform.
        bounds (tuple[float, float]): β bounds.
        run_config (dict): ``run_config.json``.
        workbook (Path): The results workbook.
    """

    alpha: pd.DataFrame
    beta: pd.DataFrame
    series: pd.DataFrame | None
    observed: pd.DataFrame
    estimated: pd.DataFrame
    time_points: list
    transform: str
    bounds: tuple
    run_config: dict
    workbook: Path


def _find(results_dir: Path, name: str) -> Path | None:
    for candidate in (results_dir / name, results_dir / "General" / name):
        if candidate.exists():
            return candidate
    hits = sorted(p for p in results_dir.rglob(name) if ".kinopt" not in p.as_posix())
    return hits[0] if hits else None


def load_run(results_dir, input1=None) -> RunData:
    """Read the workbook, ``run_config.json`` and the scaled input1 of a results folder.

    Args:
        results_dir (str | Path): A results folder written by kinopt 0.11 or later.
        input1 (str | Path | None): input1 to use instead of the path recorded in ``run_config.json``.

    Returns:
        RunData: The run's tables and settings.
    """
    from kinopt.local.utils.iodata import apply_scaling
    from kinopt.local.utils.timecols import time_columns

    results_dir = Path(results_dir)
    rc_path = results_dir / "run_config.json"
    if not rc_path.exists():
        raise FileNotFoundError(f"{rc_path} is missing: needs a run written by kinopt 0.11 or later")
    rc = json.loads(rc_path.read_text())
    cfg = rc["config"]
    workbook = _find(results_dir, cfg.get("out_file", "kinopt_results.xlsx"))
    if workbook is None:
        raise FileNotFoundError(f"no results workbook in {results_dir}")
    sheets = pd.read_excel(workbook, sheet_name=None)
    path1 = Path(input1) if input1 is not None else Path(rc["inputs"][0]["path"])
    series = None
    if path1.exists():
        raw = pd.read_csv(path1)
        series = apply_scaling(raw, time_columns(raw.columns, warn=False), cfg["scaling_method"], cfg["split_point"],
                               cfg["segment_points"])
    return RunData(sheets["Alpha Values"], sheets["Beta Values"], series, sheets["Observed"], sheets["Estimated"],
                   [float(t) for t in cfg["time_points"]], cfg["prediction_transform"],
                   (float(cfg["lower_bound"]), float(cfg["upper_bound"])), rc, workbook)


def analysis_tables(run: RunData) -> dict:
    """Every analysis table of a run (the data of the former app figures and script outputs).

    Args:
        run (RunData): From `load_run`; ``run.series`` must not be None.

    Returns:
        dict[str, DataFrame]: Table name to table, as in the run bundle's ``tables/``.
    """
    from kinopt import analysis as an
    if run.series is None:
        raise FileNotFoundError("input1 is not available; pass input1= to load_run")
    a, b, s, tp, bb = run.alpha, run.beta, run.series, run.time_points, run.bounds
    ko = an.knockouts(a, b, s, tp, renormalize=True, transform="none")
    frag = an.target_fragility(a, b, s, tp, observed=run.observed, transform="none")
    edges = an.network_edges(a, ko, frag)
    return {
        "kinase_activity": an.kinase_activity(b, s, tp),
        "kinase_activity_summary": an.kinase_activity_summary(b, s, tp, beta_bound=bb),
        "kinase_site_detail": an.kinase_site_detail(b, s, tp, beta_bound=bb),
        "contributions": an.contributions(a, b, s, tp),
        "knockouts": ko,
        "knockout_matrix": an.knockout_matrix(ko),
        "target_dominance": an.target_dominance(a, b, s, tp),
        "target_fragility": frag,
        "observed_vs_reconstructed": an.observed_vs_reconstructed(frag),
        "edge_load": an.edge_load(a, b, s, tp),
        "kinase_load": an.kinase_load(a, b, s, tp, beta_bound=bb),
        "bound_pressure": an.bound_pressure(b, beta_bound=bb),
        "network_edges": edges,
        "network_nodes": an.network_nodes(edges),
        "control_dag": an.control_dag(ko),
        "curve_similarity": an.curve_similarity(run.observed, run.estimated, tp),
    }


def network_readout(results_dir, input1=None) -> dict:
    """Every analysis table of a results folder (`load_run` then `analysis_tables`).

    Args:
        results_dir (str | Path): A results folder written by kinopt 0.11 or later.
        input1 (str | Path | None): input1 to use instead of the recorded path.

    Returns:
        dict[str, DataFrame]: Table name to table.
    """
    return analysis_tables(load_run(results_dir, input1=input1))
