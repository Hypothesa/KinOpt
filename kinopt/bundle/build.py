"""Build a KinOpt run bundle from a results folder.

A run bundle is the single input of kinopt-vis. It follows phoskintime-vis's bundle conventions: a folder
``<run>.kinopt/`` (optionally zipped to ``<run>.kinopt.zip``) with ``manifest.json`` at the root and the files under
``provenance/``, ``tables/`` (Parquet), ``arrays/`` (``.npy``) and ``resim/``. The tables and their columns are defined
by the contract ``contracts/kinopt/1.2/tables.json``; every table is written with the contract's dtypes, and null
means missing (never 0).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from kinopt import __version__
from kinopt.bundle.contract import BUNDLE_SCHEMA, load_contract
from kinopt.local.utils.timecols import time_columns

#: KinOpt's Zenodo concept DOI (all versions).
KINOPT_DOI = "10.5281/zenodo.24676890"
#: Inputs larger than this are referenced by sha256 instead of copied (bytes).
DEFAULT_MAX_INPUT_BYTES = 50 * 1024 * 1024
_PA_TYPES = {"string": pa.string(), "int64": pa.int64(), "float64": pa.float64(), "bool": pa.bool_()}


@contextlib.contextmanager
def _quiet():
    """Suppress logging and stdout while the bundle re-runs checks on a finished run."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        logging.disable(previous)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find(results_dir: Path, name: str) -> Path | None:
    for candidate in (results_dir / name, results_dir / "General" / name):
        if candidate.exists():
            return candidate
    hits = sorted(results_dir.rglob(name))
    return hits[0] if hits else None


def _site(value):
    """Phosphosite label, or None for a protein row (empty or NaN Psite)."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return None
    return str(value)


# --------------------------------------------------------------------------------------------- tables

def _tidy_series(sheet: pd.DataFrame, time_points) -> pd.DataFrame:
    cols = time_columns(sheet.columns, what="the series sheet")
    out = sheet.rename(columns={sheet.columns[0]: "entity", sheet.columns[1]: "site"})
    out = out.melt(id_vars=["entity", "site"], value_vars=cols, var_name="col", value_name="value")
    out["time"] = out["col"].map({c: float(time_points[i]) for i, c in enumerate(cols)})
    out["site"] = out["site"].map(_site)
    return out[["entity", "site", "time", "value"]]


def build_tables(results_dir) -> tuple[dict, dict]:
    """Assemble every bundle table from a results folder.

    Args:
        results_dir (str | Path): A results folder written by ``kinopt.api.run`` (or the command line).

    Returns:
        tuple: ``(tables, context)``: ``tables`` maps table name to DataFrame; ``context`` holds the provenance,
        the parameter matrix of the multistart and the series used for re-simulation.
    """
    from kinopt.analysis import reconstruction
    from kinopt.analysis.readout import RunData, add_ids, analysis_tables, read_fitted_series
    from kinopt.optimality.checks import process_excel_results

    results_dir = Path(results_dir)
    rc_path = results_dir / "run_config.json"
    run_config = json.loads(rc_path.read_text()) if rc_path.exists() else None
    if run_config is None:
        raise FileNotFoundError(f"{rc_path} is missing: bundles need a run written by kinopt 0.11 or later")
    if "network_provenance" not in run_config:
        raise ValueError(f"{results_dir} was written by KinOpt {run_config.get('kinopt_version')} without network "
                         "provenance; write its bundle with that version (contract 1.0)")
    if "kinase_data" not in run_config:
        raise ValueError(f"{results_dir} has no record of its kinases without data; run the fit again")
    if "loss" not in run_config:
        raise ValueError(f"{results_dir} has no record of its loss version; run the fit again")
    if "baseline_share" not in run_config:
        raise ValueError(f"{results_dir} was written by KinOpt {run_config.get('kinopt_version')}; write its bundle with that "
                         "version (contract 1.1), or run the fit again")
    cfg = run_config["config"]
    genes = run_config.get("genes") or {}
    workbook = _find(results_dir, cfg.get("out_file", "kinopt_results.xlsx"))
    sheets = pd.read_excel(workbook, sheet_name=None)
    tp = [float(t) for t in cfg["time_points"]]
    transform = cfg["prediction_transform"]
    lower, upper = float(cfg["lower_bound"]), float(cfg["upper_bound"])

    alpha = sheets["Alpha Values"].copy()
    beta = sheets["Beta Values"].copy()
    observed, estimated = sheets["Observed"], sheets["Estimated"]

    t = {}
    t["edge_weights"] = pd.DataFrame({"protein": alpha["Gene"], "psite": alpha["Psite"].map(_site),
                                      "kinase": alpha["Kinase"], "alpha": alpha["Alpha"],
                                      "conditional": alpha["Conditional"].astype(bool)})
    has_baseline = bool(run_config["baseline_share"]["fitted"])
    t["edge_weights"]["baseline_share"] = alpha["Baseline Share"].astype(float) if has_baseline else np.nan
    t["edge_weights"]["baseline_high"] = alpha["Baseline High"].astype(bool) if has_baseline else None
    if run_config.get("alpha_prior"):
        t["edge_weights"]["alpha_prior"] = pd.Series(run_config["alpha_prior"]["means"], dtype="float64")
    t["regulator_weights"] = pd.DataFrame({"kinase": beta["Kinase"], "component": beta["Psite"].map(_site),
                                           "beta": beta["Beta"], "lower": lower, "upper": upper,
                                           "beta_status": beta["Status"]})

    summ_path = _find(results_dir, "multistart_summary.csv")
    npz_path = _find(results_dir, "multistart_params.npz")
    ms = pd.read_csv(summ_path)
    npz = np.load(npz_path)
    order = np.argsort(npz["start_id"])
    params = npz["params"][order]
    start_ids = npz["start_id"][order]
    seeds = npz["seed"][order]
    funs = npz["fun"][order]
    n_alpha = len(alpha)
    # residual per start: largest |sum - 1| over the sum-to-one groups and the bound violations
    groups_a = alpha.groupby(["Gene", "Psite"], sort=False, dropna=False).indices
    groups_b = beta.groupby(["Kinase"], sort=False).indices
    lo = np.r_[np.zeros(n_alpha), np.full(len(beta), lower)]
    hi = np.r_[np.ones(n_alpha), np.full(len(beta), upper)]
    residual = []
    for x in params:
        r = [abs(x[idx].sum() - 1.0) for idx in groups_a.values()] + [abs(x[n_alpha + idx].sum() - 1.0)
                                                                       for idx in groups_b.values()]
        r.append(float(np.max(np.maximum(np.maximum(lo - x, x - hi), 0.0), initial=0.0)))
        residual.append(max(r))
    residual = np.array(residual)
    if has_baseline:  # the reported α are scaled to sum 1: the fit's own violation (a sum of squares) counts
        residual = np.maximum(residual, np.sqrt(ms.set_index("start_id").loc[start_ids, "constr_violation"].to_numpy(float)))
    succ = ms.set_index("start_id").loc[start_ids, "success"].astype(bool).to_numpy()
    selected = int(run_config.get("selected_start", int(start_ids[np.argmin(funs)])))
    by_start = ms.set_index("start_id").loc[start_ids]
    if "kkt_passed" in by_start:
        kkt_passed = by_start["kkt_passed"].astype(bool).to_numpy()
        kkt_stat = by_start["kkt_stationarity"].astype(float).to_numpy()
    else:  # a run without per-start KKT verdicts
        kkt_passed, kkt_stat = np.zeros(len(start_ids), dtype=bool), np.full(len(start_ids), np.nan)
    t["multistart"] = pd.DataFrame({"start": start_ids.astype(np.int64), "seed": seeds.astype(np.int64),
                                    "objective": funs, "success": succ, "residual": residual,
                                    "kkt_stationarity": kkt_stat, "kkt_passed": kkt_passed,
                                    "accepted": succ & (residual <= 1e-10) & kkt_passed,
                                    "selected": start_ids == selected})
    conv = ms.rename(columns={"start_id": "start"}).set_index("start").loc[start_ids].reset_index()
    t["convergence"] = pd.DataFrame({"start": conv["start"].astype(np.int64), "rank": conv["rank"].astype(np.int64),
                                     "objective": conv["fun"], "delta_from_best": conv["delta_from_best"],
                                     "success": conv["success"].astype(bool),
                                     "constr_violation": conv["constr_violation"],
                                     "runtime_s": conv["runtime_s"], "param_l2_norm": conv["param_l2_norm"]})
    labels = ([("alpha", g, _site(p), k, None)
               for g, p, k in alpha[["Gene", "Psite", "Kinase"]].itertuples(index=False)]
              + [("beta", None, None, k, _site(p)) for k, p in beta[["Kinase", "Psite"]].itertuples(index=False)])
    flags = [*t["edge_weights"]["conditional"].tolist(), *[None] * len(beta)]
    rows = []
    for sid, x in zip(start_ids, params):
        for (kind, g, p, k, comp), v, flag in zip(labels, x, flags):
            rows.append((int(sid), kind, g, p, k, comp, float(v), flag))
    t["multistart_parameters"] = pd.DataFrame(rows, columns=["start", "parameter", "protein", "psite", "kinase",
                                                             "component", "value", "conditional"])
    lost = sheets["Dropped Kinase Edges"]
    t["dropped_kinase_edges"] = pd.DataFrame({
        "kinase": lost["Kinase"], "protein": lost["Gene"], "psite": lost["Psite"].map(_site),
        "kinase_has_data": lost["Kinase Has Data"].astype(bool), "site_fitted": lost["Site Fitted"].astype(bool),
        "remaining_kinases": lost["Remaining Kinases"]})

    t["observed"] = _tidy_series(observed, tp)
    t["estimated"] = _tidy_series(estimated, tp)

    summary = sheets["Summary"]
    num = pd.to_numeric(summary["Value"], errors="coerce")
    t["metrics"] = pd.DataFrame({"metric": summary["Metric"].astype(str), "value": num,
                                 "text": [None if pd.notna(n) else (None if pd.isna(v) else str(v))
                                          for n, v in zip(num, summary["Value"])]})

    # The check logs and prints its tables; a bundle must not write into the results folder's log.
    with _quiet():
        chk = process_excel_results(workbook, beta_bounds=(lower, upper))
    tol = chk["tolerance"]
    rows = [("alpha_sum", f"{g} {p}" if p == p else str(g), float(r), tol, bool(r <= tol))
            for (g, p), r in chk["alpha_sum_residuals"].items()]
    rows += [("beta_sum", str(k), float(r), tol, bool(r <= tol)) for k, r in chk["beta_sum_residuals"].items()]
    rows += [(f"{r.parameter}_bound", r.label, float(max(r.lower - r.value, r.value - r.upper)), tol, False)
             for r in chk["bound_violations"].itertuples()]
    t["constraint_checks"] = pd.DataFrame(rows, columns=["check", "label", "residual", "tolerance", "passed"])

    if "KKT" in sheets:
        k = sheets["KKT"]
        t["kkt_conditions"] = pd.DataFrame({"condition": k["condition"], "residual": k["residual"],
                                            "tolerance": k["tolerance"], "passed": k["passed"].astype(bool),
                                            "source": k["source"] if "source" in k else None})
        km = sheets["KKT Multipliers"]
        t["kkt_multipliers"] = pd.DataFrame({"kind": km["kind"], "index": km["index"].astype(np.int64),
                                             "label": km["label"], "value": km["value"]})

    if "Prediction Check" in sheets:
        pc = sheets["Prediction Check"]
        t["prediction_check"] = pd.DataFrame({"protein": pc["Gene"], "psite": pc["Psite"].map(_site),
                                              "min_prediction": pc["min_prediction"],
                                              "negative_points": pc["negative_points"].astype(np.int64),
                                              "negative": pc["negative"].astype(bool)})

    series = read_fitted_series(results_dir)
    rec = reconstruction(alpha, beta, series, tp, transform=transform)
    est_t = t["estimated"].rename(columns={"entity": "protein", "site": "psite", "value": "estimated"})
    rec["psite"] = rec["psite"].map(_site)
    mrg = est_t.merge(rec, on=["protein", "psite", "time"], how="left")
    err = (mrg["estimated"] - mrg["value_reconstructed"]).abs()
    per = mrg.assign(err=err).groupby(["protein", "psite"], sort=False, dropna=False)["err"].max().reset_index()
    t["reconstruction"] = pd.DataFrame({"protein": per["protein"], "psite": per["psite"],
                                        "max_abs_error": per["err"], "tolerance": 1e-12,
                                        "reproduced": per["err"] <= 1e-12})
    t = {name: add_ids(table, genes) for name, table in t.items()}
    t.update(analysis_tables(RunData(alpha, beta, series, observed, estimated, tp, transform, (lower, upper),
                                     run_config, workbook)))
    if not (run_config["network_provenance"]["licences"]["no_redistribution"] or _by_reference(run_config)):
        out = pd.read_csv(_find(results_dir, "network_edges_not_fitted.csv"))
        for side in ("source", "target"):
            out[f"{side}_gene"] = [genes.get(str(i).split("-")[0]) for i in out[f"{side}_id"]]
        t["excluded_edges"] = out

    context = {"run_config": run_config, "workbook": workbook, "results_dir": results_dir, "params": params,
               "param_labels": [" ".join(str(x) for x in lab if x is not None) for lab in labels],
               "start_ids": start_ids, "series": series, "time_points": tp,
               "genes": genes, "multistart_files": (npz_path, summ_path)}
    return t, context


def _typed_table(name: str, df: pd.DataFrame, spec: dict) -> pa.Table:
    """Cast a DataFrame to the contract's columns and dtypes (extra columns are kept as inferred)."""
    df = df.reset_index(drop=True)
    arrays, fields = [], []
    for col in spec["columns"]:
        if col["name"] not in df.columns:
            raise ValueError(f"table {name}: column {col['name']} is missing")
        typ = _PA_TYPES[col["dtype"]]
        values = df[col["name"]]
        pylist = [None if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA) else v
                  for v in values.astype(object).tolist()]
        if col["dtype"] == "string":
            pylist = [None if v is None else str(v) for v in pylist]
        elif col["dtype"] == "int64":
            pylist = [None if v is None else int(v) for v in pylist]
        elif col["dtype"] == "float64":
            pylist = [None if v is None else float(v) for v in pylist]
        elif col["dtype"] == "bool":
            pylist = [None if v is None else bool(v) for v in pylist]
        arrays.append(pa.array(pylist, type=typ))
        fields.append(pa.field(col["name"], typ, nullable=bool(col["nullable"])))
    for extra in [c for c in df.columns if c not in {x["name"] for x in spec["columns"]}]:
        arr = pa.array(df[extra].astype(object).where(df[extra].notna(), None).tolist())
        arrays.append(arr)
        fields.append(pa.field(str(extra), arr.type))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def _by_reference(run_config) -> bool:
    """True if the run's study folder asks for its network not to be copied (``[study] network_storage``)."""
    return ((run_config.get("study") or {}).get("network") or {}).get("storage") == "reference"


def _licences(network: dict, prior: dict | None) -> dict:
    """The licences the result carries: those of the network and, with one, of the prior."""
    blocks = [network["licences"]] + ([] if prior is None else [prior["licences"]])
    return {"licences": sorted({x for b in blocks for x in b["licences"]}),
            "non_commercial": any(b.get("non_commercial") for b in blocks),
            "no_redistribution": any(b.get("no_redistribution") for b in blocks),
            "notes": [n for b in blocks for n in b.get("notes", [])]}


def make_bundle(results_dir, out_dir=None, zip=False, max_input_bytes=DEFAULT_MAX_INPUT_BYTES) -> Path:
    """Write a run bundle for a results folder (the folder itself is not changed).

    Args:
        results_dir (str | Path): A results folder written by ``kinopt.api.run`` or the command line.
        out_dir (str | Path | None): Bundle folder to write; default ``<results_dir>.kinopt`` next to it. It must
            not exist yet.
        zip (bool): Also write ``<bundle>.zip`` (the folder is kept); the zip path is returned.
        max_input_bytes (int): Inputs larger than this are referenced by sha256 instead of copied.

    Returns:
        Path: The bundle folder, or the zip file with ``zip=True``.

    Raises:
        FileExistsError: The bundle folder already exists.
    """
    results_dir = Path(results_dir)
    out = Path(out_dir) if out_dir is not None else results_dir.parent / f"{results_dir.name}.kinopt"
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new bundle folder")
    contract = load_contract()
    tables, ctx = build_tables(results_dir)
    rc = ctx["run_config"]
    warnings, missing, skipped = [], [], []

    staging = out.with_name(out.name + f".partial-{uuid.uuid4().hex[:8]}")
    (staging / "provenance").mkdir(parents=True)
    files = []

    def record(path: Path, kind: str, **extra):
        files.append({"path": path.relative_to(staging).as_posix(), "sha256": _sha256(path),
                      "bytes": path.stat().st_size, "kind": kind, **extra})

    # provenance
    prov = staging / "provenance"
    shutil.copy2(ctx["workbook"], prov / ctx["workbook"].name)
    (prov / "run_config.json").write_text(json.dumps(rc, indent=2, default=str))
    (prov / "config_resolved.json").write_text(json.dumps(rc["config"], indent=2, default=str))
    logs = sorted((results_dir / "logs").glob("*.log")) if (results_dir / "logs").exists() else []
    if logs:
        (prov / "logs").mkdir()
        for log in logs:
            shutil.copy2(log, prov / "logs" / log.name)
    else:
        missing.append({"item": "logs", "reason": "no log files in the results folder"})
    # Every start, under the names and in the folder of a results folder, so that a reader of
    # General/multistart_params.npz and multistart_summary.csv can read <bundle>/provenance the same way.
    (prov / "General").mkdir()
    for src in ctx["multistart_files"]:
        shutil.copy2(src, prov / "General" / src.name)
    network, prior = rc["network_provenance"], rc.get("alpha_prior")
    closed, by_reference = network["licences"]["no_redistribution"], _by_reference(rc)
    inputs = []
    for item in rc["inputs"]:
        src, name = Path(item["path"]), item["name"]
        folder = "network" if name.startswith("network_") else "alpha_prior" if name.startswith("alpha_prior_") else "inputs"
        entry = {"name": name, "sha256": item["sha256"], "bytes": int(item["bytes"]),
                 "description": f"{src.name} as used by the run", "copied": False}
        if name in ("network_nodes", "network_edges") and closed:
            reason = "is not copied: the network's licences do not allow redistribution"
        elif name in ("network_nodes", "network_edges") and by_reference:
            reason = "is not copied: the study stores its network by reference"
        elif name == "alpha_prior_edges":
            reason = "is not copied: ptmlink's data stay with their own bundle"
        elif not src.exists() or _sha256(src) != item["sha256"]:
            reason = "not available or changed since the run"
        elif src.stat().st_size > max_input_bytes:
            reason = "larger than the copy limit"
        else:
            reason = None
        if reason is None:
            # manifest.json, nodes.* and edges.* keep their names: the folder is again a ptmweave network
            target = prov / folder / (f"{name}.csv" if folder == "inputs" else src.name)
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(src, target)
            entry["copied"] = True
            entry["path"] = target.relative_to(staging).as_posix()
        else:
            warnings.append({"code": "input_not_copied", "message": f"{name} {reason}; referenced by sha256"})
        inputs.append(entry)
    if closed:
        warnings.append({"code": "no_redistribution", "message": "the network's licences do not allow redistribution (or are "
                         "unknown), and edge_weights and dropped_kinase_edges list its edges: do not share this bundle"})
        missing.append({"item": "table excluded_edges", "reason": "the network may not be redistributed"})
    elif by_reference:
        missing.append({"item": "table excluded_edges", "reason": "the study stores its network by reference"})
    if prior is not None and prior["licences"].get("no_redistribution"):
        warnings.append({"code": "no_redistribution", "message": "the prior on alpha is derived from data that may not be "
                         "redistributed, and edge_weights lists its means: do not share this bundle"})
    if not rc.get("control_protein"):
        skipped.append({"item": "rows of table control_dag", "reason": "no protein was chosen (setting control_protein)"})
    if rc["loss"]["version"] == 1:
        warnings.append({"code": "loss_version_1", "message": "fitted with loss_version = 1, only to reproduce an old run; "
                         "with the weighted loss it can stop far from the best fit (KNOWN_ISSUES.md, KO1)"})
    data = rc["kinase_data"]
    if data["kinases_without_data"]:
        warnings.append({"code": "kinases_without_data", "message":
                         f"kinase_data_fallback = {data['fallback']}: {len(data['kinases_without_data'])} kinase(s) without data and "
                         f"{len(data['dropped_edges'])} edge(s) dropped; {len(data['sites_without_kinase']) + len(data['sites_dropped'])} "
                         "site(s) not fitted (dropped_kinase_edges)"})
    if data["declared_drives"]:
        warnings.append({"code": "declared_drives", "message": "the series of " + ", ".join(
            d["kinase"] for d in data["declared_drives"]) + " is the study's declared drive, not a measurement"})
    if rc["baseline_share"].get("high_sites"):
        warnings.append({"code": "baseline_high", "message": f"{len(rc['baseline_share']['high_sites'])} site(s) have a baseline "
                         f"share above {rc['baseline_share']['high_above']:g}: the shares of their kinases mean little"})
    if data["conditional_sites"]:
        warnings.append({"code": "conditional_weights", "message":
                         f"{len(data['conditional_sites'])} site(s) lost a kinase: " + data["conditional_weights"]})
    copied = {i["name"]: i["copied"] for i in inputs}
    for p in sorted(prov.rglob("*")):
        if p.is_file():
            record(p, "provenance")

    # tables
    (staging / "tables").mkdir()
    for name, spec in contract["tables"].items():
        if name not in tables:
            if not any(m["item"] == f"table {name}" for m in missing):
                missing.append({"item": f"table {name}", "reason": "not produced"})
            continue
        table = _typed_table(name, tables[name], spec)
        path = staging / "tables" / f"{name}.parquet"
        pq.write_table(table, path)
        record(path, "table", table=name, rows=table.num_rows,
               columns=[{"name": f.name, "dtype": next((c["dtype"] for c in spec["columns"] if c["name"] == f.name),
                                                       str(f.type)), "nullable": f.nullable} for f in table.schema])

    # arrays
    (staging / "arrays").mkdir()
    arr_path = staging / "arrays" / "multistart_params.npy"
    np.save(arr_path, np.asarray(ctx["params"], dtype=np.float64))
    record(arr_path, "array", array={"name": "multistart_params", "dtype": "float64",
                                     "shape": list(np.shape(ctx["params"])), "axes": ["start", "parameter"]})

    # resim: what a viewer needs to recompute predictions under changed weights
    (staging / "resim").mkdir()
    s = ctx["series"]
    tcols = time_columns(s.columns)
    long = s.melt(id_vars=["GeneID", "Psite"], value_vars=tcols, var_name="col", value_name="value")
    long["time"] = long["col"].map({c: ctx["time_points"][i] for i, c in enumerate(tcols)})
    kin = set(tables["regulator_weights"]["kinase"])
    long = long[long["GeneID"].isin(kin)]
    series_tbl = pd.DataFrame({"kinase": long["GeneID"], "component": long["Psite"].map(_site),
                               "time": long["time"], "value": long["value"]})
    from kinopt.analysis.readout import add_ids
    series_tbl = add_ids(series_tbl, ctx["genes"])
    spec = contract["resim"]["kinase_series"]
    path = staging / "resim" / "kinase_series.parquet"
    pq.write_table(_typed_table("kinase_series", series_tbl, spec), path)
    record(path, "resim", table="kinase_series", rows=len(series_tbl))
    model = {"equation": "prediction_i(t) = transform(sum_k alpha_ik * sum_j beta_kj * X_kj(t))",
             "transform": rc["config"]["prediction_transform"],
             "transforms": {"clip": "max(0, x)", "none": "x", "softplus": "log(1 + exp(x))"},
             "alpha": "tables/edge_weights.parquet (protein, psite, kinase, alpha)",
             "beta": "tables/regulator_weights.parquet (kinase, component, beta)",
             "series": "resim/kinase_series.parquet (kinase, component, time, value); component null = protein",
             "constraints": {"alpha": "sum over a site's kinases = 1, 0 <= alpha <= 1",
                             "beta": "sum over a kinase's components = 1, lower <= beta <= upper"}}
    if rc["baseline_share"]["fitted"]:
        model["equation"] = "prediction_i(t) = transform(b_i + (1 - b_i) * sum_k alpha_ik * sum_j beta_kj * X_kj(t))"
        model["baseline"] = "tables/edge_weights.parquet (protein, psite, baseline_share): b_i, the same in every row of a site"
        model["constraints"]["baseline"] = "0 <= b_i <= 1"
    path = staging / "resim" / "model.json"
    path.write_text(json.dumps(model, indent=2))
    record(path, "resim")

    git = rc.get("git") or {}
    cfg_json = json.dumps(rc["config"], sort_keys=True, default=str).encode()
    manifest = {
        "bundle_schema": BUNDLE_SCHEMA,
        "bundle_id": "kopt-" + hashlib.sha256(cfg_json + rc["created_utc"].encode()).hexdigest()[:16],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_created_utc": rc["created_utc"],
        "producer": {"kinopt_version": rc.get("kinopt_version", __version__), "git_commit": git.get("commit"),
                     "git_branch": git.get("branch"), "git_dirty": git.get("dirty"),
                     "repository": "https://github.com/bibymaths/KinOpt", "doi": KINOPT_DOI,
                     "bundle_writer_version": __version__},
        "workflows": ["local"],
        "model": {"model_id": "kinopt-local", "variant": rc["config"]["prediction_transform"],
                  "description": "kinase weights alpha and kinase-component weights beta, fitted by "
                                 f"{rc['config']['method']}"},
        "config": rc["config"],
        "config_sha256": hashlib.sha256(cfg_json).hexdigest(),
        "parameter_order_sha256": hashlib.sha256("\n".join(ctx["param_labels"]).encode()).hexdigest(),
        "identifiers": rc["identifiers"],
        "time": rc["time"],
        "values": rc["values"],
        "network_provenance": {**network, "storage": "copy" if copied.get("network_edges") else "reference",
                               "manifest": next((i.get("path") for i in inputs if i["name"] == "network_manifest"), None)},
        "loss": rc["loss"],
        "kinase_data": data,
        "baseline_share": rc["baseline_share"],
        "weight_signs": rc["weight_signs"],
        "alpha_prior": None if prior is None else {k: v for k, v in prior.items() if k != "means"},
        "licences": _licences(network, prior),
        "starts": {"count": len(ctx["start_ids"]), "table": "tables/multistart_parameters.parquet",
                   "params": "provenance/General/multistart_params.npz",
                   "summary": "provenance/General/multistart_summary.csv",
                   "order": "alpha rows of edge_weights, then beta rows of regulator_weights"},
        "seeds": {"start_seed": int(rc["config"]["start_seed"]), "base_seed": int(rc["config"]["base_seed"]),
                  "starts": [int(s) for s in rc["seeds"]]},
        "selected_start": int(rc["selected_start"]),
        "inputs": inputs,
        "files": sorted(files, key=lambda f: f["path"]),
        "missing": missing,
        "skipped": skipped,
        "warnings": warnings,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    staging.rename(out)

    if zip:
        zpath = out.with_name(out.name + ".zip")
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    zf.write(p, (Path(out.name) / p.relative_to(out)).as_posix())
        return zpath
    return out
