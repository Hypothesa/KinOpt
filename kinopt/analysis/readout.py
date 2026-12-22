"""Network readout of a finished run: every ``kinopt.analysis`` table from a results folder.

This replaces KinOpt 0.10's scripts ``kinopt_network_readout.py`` and ``curve_similarity.py`` (removed in 0.11.0),
without hard-coded paths: the series the model used come from ``fitted_series.csv``, the times, bounds and
prediction transform from the run's ``run_config.json``. The same tables go into the run bundle; ``kinopt readout`` and ``kinopt similarity`` write
them as CSV.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class RunData:
    """What the analyses need from a results folder.

    Attributes:
        alpha (DataFrame): Alpha Values sheet.
        beta (DataFrame): Beta Values sheet.
        series (DataFrame): The series the model used (``fitted_series.csv``: accessions, minutes, scaled).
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
    series: pd.DataFrame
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


def read_fitted_series(results_dir) -> pd.DataFrame:
    """The series the model used, as the run wrote them (every digit kept).

    Raises:
        FileNotFoundError: The folder has none: it is not from this KinOpt version.
    """
    path = _find(Path(results_dir), "fitted_series.csv")
    if path is None:
        raise FileNotFoundError(f"{results_dir} has no fitted_series.csv: it was written by KinOpt 0.11 or earlier; use "
                                "that version for its readouts and bundle")
    return pd.read_csv(path, float_precision="round_trip")


def load_run(results_dir) -> RunData:
    """Read the workbook, ``run_config.json`` and the fitted series of a results folder.

    Args:
        results_dir (str | Path): A results folder of this KinOpt version (0.11 runs: read them with 0.11).

    Returns:
        RunData: The run's tables and settings.
    """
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
    series = read_fitted_series(results_dir)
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
    a, b, s, tp, bb = run.alpha, run.beta, run.series, run.time_points, run.bounds
    ko = an.knockouts(a, b, s, tp, renormalize=True, transform="none")
    frag = an.target_fragility(a, b, s, tp, observed=run.observed, transform="none")
    edges = an.network_edges(a, ko, frag)
    # The control DAG's default root is EGFR; the tables hold accessions.
    root = next((acc for acc, g in (run.run_config.get("genes") or {}).items() if g == "EGFR"), "EGFR")
    tables = {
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
        "control_dag": an.control_dag(ko, protein=root),
        "curve_similarity": an.curve_similarity(run.observed, run.estimated, tp),
    }
    genes = run.run_config.get("genes") or {}
    return {name: add_ids(table, genes) for name, table in tables.items()}


def add_ids(table: pd.DataFrame, genes: dict) -> pd.DataFrame:
    """Append canonical ids and gene symbols to a table keyed by accession and ``S_15`` labels.

    A target (``protein, psite`` or ``entity, site``) gets ``site_id`` (null for a protein row) and ``gene``; a
    ``kinase`` gets ``kinase_id`` and ``kinase_gene``; a kinase's own component (``component``, or ``psite`` in a table
    without a target protein) gets ``site_id`` too: no row has both. Symbols are for display only.

    Args:
        table (DataFrame): A readout or bundle table.
        genes (dict): Gene symbol per accession.

    Returns:
        DataFrame: A copy with the extra columns at the end.
    """
    from kinopt.inputs import site_id
    out, cols = table.copy(), set(table.columns)
    if "node" in cols:  # network nodes: the kinase's accession, or the target site
        out["node_id"] = [n if k == "kinase" else site_id(a, p) or a
                          for n, k, a, p in zip(out["node"], out["kind"], out["protein"], out["psite"])]
        return out
    target = next((t for t in (("protein", "psite"), ("entity", "site")) if set(t) <= cols), None)
    if target:
        out["site_id"] = [site_id(a, p) for a, p in zip(out[target[0]], out[target[1]])]
        out["gene"] = [genes.get(a) for a in out[target[0]]]
    if "kinase" in cols:
        out["kinase_id"] = out["kinase"]
        out["kinase_gene"] = [genes.get(k) for k in out["kinase"]]
        component = "component" if "component" in cols else "psite" if "psite" in cols and "protein" not in cols else None
        if component and "source" not in cols:  # control_dag's psite is the target's, not the kinase's
            own = [site_id(k, p) for k, p in zip(out["kinase"], out[component])]
            out["site_id"] = own if not target else [a or b for a, b in zip(out["site_id"], own)]
    return out


def network_readout(results_dir) -> dict:
    """Every analysis table of a results folder (`load_run` then `analysis_tables`).

    Args:
        results_dir (str | Path): A results folder of this KinOpt version.

    Returns:
        dict[str, DataFrame]: Table name to table.
    """
    return analysis_tables(load_run(results_dir))
