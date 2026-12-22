"""Fit the same data with version 1 and version 2 of the weighted loss and list the weights that change.

    pixi run -e dev compare-loss STUDY                                       a PhosKinTime study folder
    pixi run -e dev compare-loss --config config.toml                        the files named in a config.toml
    pixi run -e dev compare-loss --input1 series.csv --input2 sites.csv      the old files (GeneID, Psite, x1 ... xn)

Version 1 is the loss of KinOpt 0.10.0 and 0.11.0, which can stop far from the best fit (KNOWN_ISSUES.md, KO1). The
inputs are only read. The output folder (default results_loss_comparison) gets weights.csv (every alpha and beta),
weights_changed.csv (those that change by more than --threshold) and fits.csv; for a study or a config.toml also both
result folders. The old files are fitted without canonical ids, only for this comparison.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

VERSIONS = (1, 2)
#: Starts whose objective is within this fraction of the best one count as equally good.
EQUAL_FIT = 1e-3


def read_old_files(input1, input2, fallback):
    """Series and sites of the old files. The columns are fitted in file order; their times do not enter the loss."""
    series = pd.read_csv(input1)
    sites = pd.read_csv(input2)
    for name, table, need in ((input1, series, {"GeneID", "Psite"}), (input2, sites, {"GeneID", "Psite", "Kinase"})):
        if need - set(table.columns):
            raise SystemExit(f"{name}: no column {', '.join(sorted(need - set(table.columns)))}")
    values = [c for c in series.columns if re.fullmatch(r"x\d+", c)]
    if not values:
        raise SystemExit(f"{input1}: no columns x1 ... xn; for time columns use a study folder or --config")
    series = series[["GeneID", "Psite", *values]].rename(columns={c: str(i) for i, c in enumerate(values)})
    sites = sites[["GeneID", "Psite", "Kinase"]].copy()
    sites["Kinase"] = [[k.strip() for k in str(v).strip().strip("{}").split(",") if k.strip()] for v in sites["Kinase"]]
    known, present = set(series["GeneID"]), set(zip(series["GeneID"], series["Psite"]))
    missing = sorted({k for ks in sites["Kinase"] for k in ks} - known)
    unmeasured = [(g, p) not in present for g, p in zip(sites["GeneID"], sites["Psite"])]
    if missing and fallback == "drop_sites":
        sites = sites[[all(k in known for k in ks) for ks in sites["Kinase"]]]
    else:
        sites["Kinase"] = [[k for k in ks if k in known] for ks in sites["Kinase"]]
    sites = sites[[(g, p) in present and len(ks) > 0 for g, p, ks in zip(sites["GeneID"], sites["Psite"], sites["Kinase"])]]
    if missing:
        print(f"kinases without data ({fallback}): {', '.join(missing)}")
    if any(unmeasured):
        print(f"{sum(unmeasured)} site(s) without a series are left out")
    if sites.empty:
        raise SystemExit("no site with a series and a kinase with data")
    fitted, kinases = set(zip(sites["GeneID"], sites["Psite"])), {k for ks in sites["Kinase"] for k in ks}
    used = series[[g in kinases or (g, p) in fitted for g, p in zip(series["GeneID"], series["Psite"])]]
    if used.drop(columns=["GeneID", "Psite"]).isna().any(axis=None):
        raise SystemExit(f"{input1}: missing values in the series of the fitted sites or their kinases")
    return series, sites.reset_index(drop=True)


def fit_old_files(series, sites, version, settings):
    """One multistart fit of the prepared old files, with the functions of `kinopt.api.run`."""
    from kinopt.local.objfn import objective_wrapper
    from kinopt.local.objfn.minfn import weighted_loss_sums
    from kinopt.local.opt.optrun import multistart_run_optimization
    from kinopt.local.optcon import (build_K_data, build_P_initial, build_constraints, compute_time_weights,
                                     convert_to_sparse, init_parameters, precompute_mappings)
    from kinopt.local.utils.params import extract_parameters
    from kinopt.api import RunConfig
    c = RunConfig(input1="-", network="-", ids="-", results_dir="-", time_unit="min", value_type="linear_fc", **settings)
    P_initial, P = build_P_initial(series, sites)
    K_index, K, _ = build_K_data(series, sites, False)
    _, data, indices, indptr = convert_to_sparse(K)
    kinases, counts, starts, idx, n_alpha, beta_counts, beta_starts = precompute_mappings(P_initial, K_index)
    x0, bounds = init_parameters(n_alpha, c.lower_bound, c.upper_bound, beta_counts, seed=c.start_seed)
    t_max, P, w = compute_time_weights(P, "weighted")
    total, explained = weighted_loss_sums(P, w)
    objective = partial(objective_wrapper, P_init_dense=P, t_max=t_max, gene_alpha_starts=starts, gene_kinase_counts=counts,
                        gene_kinase_idx=idx, total_alpha=n_alpha, kinase_beta_starts=beta_starts, kinase_beta_counts=beta_counts,
                        K_data=data, K_indices=indices, K_indptr=indptr, time_weights=w, loss_type="weighted",
                        prediction_transform=c.prediction_transform, loss_version=version)
    constraints = build_constraints(c.method, counts, kinases, n_alpha, beta_counts, len(x0))
    _, x, outcomes = multistart_run_optimization(
        obj_fun=objective, params_initial=x0, opt_method=c.method, bounds=bounds, constraints=constraints,
        n_starts=c.n_starts, n_jobs=c.n_jobs, base_seed=c.base_seed, init_strategy=c.init_strategy,
        jitter_scale=c.jitter_scale, stiff=version == 2, legacy_scale=total / explained if version == 1 else None)
    alpha, beta = extract_parameters(P_initial, counts, n_alpha, kinases, K_index, np.arange(len(x)))
    rows = [("alpha", f"{g} {p}", k, i) for (g, p), ks in alpha.items() for k, i in ks.items()]
    rows += [("beta", k, "protein" if pd.isna(p) else p, i) for (k, p), i in beta.items()]
    rows.sort(key=lambda r: r[3])
    labels = pd.DataFrame([r[:3] for r in rows], columns=["weight", "of", "from"])
    prediction = np.asarray(_prediction(x, P, t_max, starts, counts, idx, n_alpha, beta_starts, beta_counts, data, indices,
                                        indptr, c.prediction_transform))
    return _fit(labels, x, outcomes, P, prediction, version, total / explained)


def _prediction(x, P, t_max, starts, counts, idx, n_alpha, beta_starts, beta_counts, data, indices, indptr, transform):
    from kinopt.local.objfn import estimated_series
    return estimated_series(x, t_max, P.shape[0], starts, counts, idx, n_alpha, beta_starts, beta_counts, data, indices,
                            indptr, prediction_transform=transform)


def _fit(labels, x, outcomes, P, prediction, version, ratio):
    """The weights of a fit with their range over the equally good starts, and its summary row."""
    good = [o for o in outcomes if o.accepted] or [o for o in outcomes if np.array_equal(o.optimized_params, x)]
    best = min(o.fun for o in good)
    scale = ratio if version == 1 else 1.0
    near = np.array([o.optimized_params for o in good if o.fun <= best + EQUAL_FIT * max(best, EQUAL_FIT / scale)])
    ss = float(np.sum((P - prediction) ** 2))
    summary = {"loss_version": version, "loss_on_version_2_scale": min(o.fun for o in outcomes if np.array_equal(
                   o.optimized_params, x)) * scale,
               "r2": 1 - ss / float(np.sum((P - P.mean()) ** 2)), "starts": len(outcomes),
               "starts_accepted": sum(o.accepted for o in outcomes), "starts_equally_good": len(near)}
    return labels.assign(value=x, low=near.min(axis=0), high=near.max(axis=0)), summary


def fit_with_api(args, version, settings, out):
    """One run of a study or a config.toml with `kinopt.api`, into its own results folder."""
    from types import SimpleNamespace
    from kinopt import api
    from kinopt.local.objfn.minfn import weighted_loss_sums
    from kinopt.local.optcon import compute_time_weights
    settings = {**settings, "loss_version": version, "plots": False, "fit_analysis": False, "report": False}
    folder = out / f"loss_version_{version}"
    if args.study is not None:
        result = api.run_study(args.study, args.condition, folder, args.config, quiet=True, **settings)
    else:
        result = api.run(api.load_config(args.config, results_dir=folder, copy_to_ode_data_dir=None, **settings), quiet=True)
    if result.config.loss_type != "weighted":
        raise SystemExit(f"loss_type is {result.config.loss_type!r}: only the weighted loss changed")
    sheets = pd.read_excel(result.workbook, sheet_name=None)
    a, b = sheets["Alpha Values"], sheets["Beta Values"]
    labels = pd.concat([
        pd.DataFrame({"weight": "alpha", "of": a["Site ID"], "from": a["Kinase"]}),
        pd.DataFrame({"weight": "beta", "of": b["Kinase"], "from": b["Psite"].fillna("protein")})], ignore_index=True)
    drop = ["GeneID", "Gene", "Psite", "Site ID", "Gene Symbol"]
    P, prediction = (sheets[s].drop(columns=drop, errors="ignore").to_numpy(float) for s in ("Observed", "Estimated"))
    z = np.load(folder / "multistart_params.npz")
    table = pd.read_csv(folder / "multistart_summary.csv").set_index("start_id")
    outcomes = [SimpleNamespace(optimized_params=p, fun=f, accepted=bool(table.loc[int(i), "accepted"]))
                for i, p, f in zip(z["start_id"], z["params"], z["fun"])]
    x = next(p for i, p in zip(z["start_id"], z["params"]) if int(i) == result.selected_start)
    total, explained = weighted_loss_sums(P, compute_time_weights(P, "weighted")[2])
    return _fit(labels, x, outcomes, P, prediction, version, total / explained)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", nargs="?", type=Path, help="PhosKinTime study folder")
    p.add_argument("--condition", default=None, help="condition of the study, if it has several")
    p.add_argument("--config", type=Path, default=None, help="a KinOpt config.toml (with a study: only its fit settings)")
    p.add_argument("--input1", type=Path, default=None, help="old series file: GeneID, Psite, x1 ... xn")
    p.add_argument("--input2", type=Path, default=None, help="old site file: GeneID, Psite, Kinase ({K1,K2})")
    p.add_argument("--threshold", type=float, default=0.05, help="list weights that change by more than this (default 0.05)")
    p.add_argument("--n-starts", type=int, default=None, help="starts per fit (default: the settings', else 64)")
    p.add_argument("--n-jobs", type=int, default=None, help="parallel starts (default: the settings', else all cores)")
    p.add_argument("--kinase-data-fallback", choices=["drop", "drop_sites"], default="drop", help="old files only")
    p.add_argument("-o", "--out", type=Path, default=Path("results_loss_comparison"), help="new folder for the results")
    args = p.parse_args(argv)
    old = args.input1 is not None or args.input2 is not None
    if old and (args.input1 is None or args.input2 is None or args.study is not None or args.config is not None):
        p.error("--input1 and --input2 go together, without a study or --config")
    if not old and args.study is None and args.config is None:
        p.error("name the data: a study folder, --config, or --input1 and --input2")
    if args.out.exists():
        p.error(f"{args.out} exists; choose another folder with -o")
    settings = {k: v for k, v in (("n_starts", args.n_starts), ("n_jobs", args.n_jobs)) if v is not None}
    if old:
        series, sites = read_old_files(args.input1, args.input2, args.kinase_data_fallback)
        print(f"{len(sites)} sites, {sites['Kinase'].map(len).sum()} site-kinase pairs, {series.shape[1] - 2} columns")
    args.out.mkdir(parents=True)
    os.environ["KINOPT_LOG_DIR"] = str((args.out / "logs").resolve())
    os.environ["KINOPT_CONSOLE_LEVEL"] = "ERROR"
    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # no notice about an unused GPU from every worker
    fits, rows = {}, []
    for version in VERSIONS:
        print(f"fitting with loss version {version} ...", flush=True)
        fits[version], row = fit_old_files(series, sites, version, settings) if old else fit_with_api(args, version, settings, args.out)
        rows.append(row)
    keys = ["weight", "of", "from"]
    if not fits[1][keys].equals(fits[2][keys]):
        raise SystemExit("the two fits do not have the same weights")
    table = fits[2][keys].assign(old=fits[1]["value"], new=fits[2]["value"], change=fits[2]["value"] - fits[1]["value"],
                                 new_low=fits[2]["low"], new_high=fits[2]["high"])
    changed = table[table["change"].abs() > args.threshold]
    changed = changed.reindex(changed["change"].abs().sort_values(ascending=False).index).sort_values("weight", kind="stable")
    summary = pd.DataFrame(rows)
    table.to_csv(args.out / "weights.csv", index=False)
    changed.to_csv(args.out / "weights_changed.csv", index=False)
    summary.to_csv(args.out / "fits.csv", index=False)
    print("\n" + summary.to_string(index=False, float_format="%.6g"))
    for name in ("alpha", "beta"):
        part = changed[changed["weight"] == name]
        print(f"\n{name}: {len(part)} of {(table['weight'] == name).sum()} change by more than {args.threshold:g}")
        if len(part):
            print(part.drop(columns="weight").to_string(index=False, float_format="%.3f"))
    print(f"\nnew_low and new_high: the range over the starts that fit equally well (loss within {EQUAL_FIT:.1%}). A wide range "
          f"means\nthat the data do not determine the weight, so its change says little.\nTables in {args.out}")
    if not all(r["starts_accepted"] for r in rows[1:]):
        print("WARNING: no start of version 2 converged; use more starts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
