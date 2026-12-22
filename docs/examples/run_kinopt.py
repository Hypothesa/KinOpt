#!/usr/bin/env python3
"""Fit KinOpt with a config.toml and write the results, a run bundle and the network readout.

Usage:
    python run_kinopt.py                                  # writes and fits the synthetic example project
    python run_kinopt.py --config config.toml             # your project: settings and inputs from config.toml
    python run_kinopt.py --config config.toml --input1 a.csv --ids ids.csv --network network/ --out results

Needs KinOpt with bundle contract 1.1 (later than 0.11.0). Every setting, including the unit of input1's times and its
value type, comes from the config.toml; the options here override the inputs, the results folder and the number of starts.
"""
import argparse
from pathlib import Path

from kinopt import api
from kinopt.analysis import network_readout
from kinopt.bundle import check_bundle
from kinopt.examples import write_example


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=None,
                   help="config.toml (default: write the synthetic example project into ./kinopt_example)")
    p.add_argument("--input1", type=Path, default=None, help="time series CSV (overrides the config)")
    p.add_argument("--ids", type=Path, default=None, help="canonical ids from ptmweave map (overrides the config)")
    p.add_argument("--network", type=Path, default=None, help="ptmweave network folder (overrides the config)")
    p.add_argument("--out", type=Path, default=Path("kinopt_results"), help="results folder")
    p.add_argument("--n-starts", type=int, default=None, help="multistart starts (overrides the config)")
    args = p.parse_args()

    config_file = args.config or write_example(Path("kinopt_example"))
    overrides = {"results_dir": args.out, "plots": False, "fit_analysis": False}
    for name in ("input1", "ids", "network", "n_starts"):
        if getattr(args, name) is not None:
            overrides[name] = getattr(args, name)
    config = api.load_config(config_file, **overrides)

    report = api.validate_config(config)
    for row in report.checks.itertuples():
        print(f"[{row.status}] {row.check} {row.detail}")
    if not report.ok:
        raise SystemExit("the inputs do not pass the checks")

    result = api.run(config, progress=lambda done, total, o: print(f"  start {done}/{total} finished"), quiet=True)
    print(f"best objective {result.best_objective:.8g} (start {result.selected_start})")
    print(result.kkt.conditions.to_string(index=False))

    readout = args.out / "readout"
    readout.mkdir(exist_ok=True)
    for name, table in network_readout(args.out).items():
        table.to_csv(readout / f"{name}.csv", index=False)

    check = check_bundle(result.bundle)
    print(f"workbook {result.workbook}")
    print(f"run bundle {result.bundle} ({'valid' if check.ok else 'INVALID'})")
    print(f"readout tables in {readout}")


if __name__ == "__main__":
    main()
