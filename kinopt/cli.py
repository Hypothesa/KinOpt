"""The ``kinopt`` command: subcommands for running, checking and post-processing KinOpt.

``kinopt run`` fits the model (the same as ``kinopt-local``), ``kinopt validate`` checks the inputs. Every
subcommand calls the library functions of ``kinopt.api`` (and the other ``kinopt`` modules); see
``kinopt <subcommand> --help``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_RUN_OPTIONS = {
    # option: (RunConfig field, type)
    "--input1": ("input1", Path), "--network": ("network", Path), "--ids": ("ids", Path),
    "--time-unit": ("time_unit", str), "--value-type": ("value_type", str), "--baseline": ("baseline", str),
    "--results-dir": ("results_dir", Path),
    "--method": ("method", str), "--n-starts": ("n_starts", int), "--jitter-scale": ("jitter_scale", float),
    "--start-seed": ("start_seed", int), "--loss-type": ("loss_type", str), "--loss-version": ("loss_version", int),
    "--lower-bound": ("lower_bound", float), "--upper-bound": ("upper_bound", float),
    "--prediction-transform": ("prediction_transform", str), "--n-jobs": ("n_jobs", int),
    "--control-protein": ("control_protein", str),
    "--alpha-prior": ("alpha_prior", Path), "--alpha-prior-strength": ("alpha_prior_strength", float),
    "--alpha-uniform-strength": ("alpha_uniform_strength", float),
    "--beta-uniform-strength": ("beta_uniform_strength", float),
    "--derivative-strength": ("derivative_strength", float),
}
_INPUT_OPTIONS = ("--input1", "--network", "--ids", "--time-unit", "--value-type", "--baseline")


def _add_config(p):
    p.add_argument("--config", type=Path, default=None,
                   help="config.toml to read (default: the one above the working directory, or in the clone)")


def _add_study(p):
    p.add_argument("study", type=Path, nargs="?", default=None, metavar="STUDY",
                   help="PhosKinTime study folder: its data, ids and network are the inputs (it is only read)")
    p.add_argument("--condition", default=None, help="the study's condition to fit, if it has several")


def _check_study_options(args) -> None:
    """Refuse options that do not go with (or without) a study folder."""
    from kinopt.inputs import InputError
    if args.study is None:
        if args.condition is not None:
            raise InputError("--condition goes with a study folder: kinopt run STUDY --condition NAME")
        return
    given = [o for o in _INPUT_OPTIONS if getattr(args, o.lstrip("-").replace("-", "_")) is not None]
    if given:
        raise InputError(f"the study folder decides the inputs; remove {', '.join(given)}")


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``kinopt`` command."""
    parser = argparse.ArgumentParser(prog="kinopt", description=__doc__.splitlines()[0])
    from kinopt import __version__
    parser.add_argument("--version", action="version", version=f"kinopt {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="fit the model: a study folder, or the files of config.toml (overridable here)")
    _add_study(p)
    _add_config(p)
    from kinopt.local.opt.methods import METHOD_ALIASES, METHODS
    from kinopt.inputs import VALUE_TYPES
    from kinopt.inputs.legacy import EVIDENCE_CLASSES
    from kinopt.local.utils.timecols import TIME_UNITS
    choices = {"--method": list(METHODS) + list(METHOD_ALIASES), "--prediction-transform": ["clip", "none", "softplus"],
               "--time-unit": list(TIME_UNITS), "--value-type": list(VALUE_TYPES),
               "--loss-type": ["base", "weighted", "softl1", "cauchy", "arctan"],
               "--loss-version": [2, 1]}
    for opt, (field, typ) in _RUN_OPTIONS.items():
        p.add_argument(opt, type=typ, default=None, choices=choices.get(opt),
                       help=f"overrides `{field}` of config.toml")
    p.add_argument("--baseline-share", action="store_true", default=None,
                   help="also fit a constant share per site (overrides `baseline_share` of config.toml)")
    p.add_argument("--no-plots", action="store_true", help="skip the plots")
    p.add_argument("--no-fit-analysis", action="store_true", help="skip the fit analysis")
    p.add_argument("--no-report", action="store_true", help="skip organizing the outputs and report.html")
    p.add_argument("--no-bundle", action="store_true", help="skip the run bundle (<results>/<name>.kinopt.zip)")

    p = sub.add_parser("bundle", help="write a run bundle from a results folder, or check one (--check)")
    p.add_argument("path", type=Path, help="results folder (or, with --check, a bundle folder or .zip)")
    p.add_argument("--check", action="store_true", help="validate a bundle against the contract and its hashes")
    p.add_argument("--out", type=Path, default=None, help="bundle folder to write (default <results>.kinopt)")
    p.add_argument("--zip", action="store_true", help="also write <bundle>.zip")
    p.add_argument("--max-input-mb", type=float, default=50.0,
                   help="inputs larger than this are referenced by sha256, not copied (default 50)")

    p = sub.add_parser("validate", help="check a study folder, or input1, the ids and the network, before a run")
    _add_study(p)
    _add_config(p)
    for opt in _INPUT_OPTIONS:
        field, typ = _RUN_OPTIONS[opt]
        p.add_argument(opt, type=typ, default=None, choices=choices.get(opt), help=f"overrides `{field}` of config.toml")

    p = sub.add_parser("entities", help="list the names of old input files for `ptmweave map --key entity`")
    p.add_argument("--input1", type=Path, default=None, help="input1 with GeneID and Psite columns")
    p.add_argument("--input2", type=Path, default=None, help="legacy input2 (GeneID, Psite, Kinase)")
    p.add_argument("-o", "--out", type=Path, default=Path("entities.csv"))

    p = sub.add_parser("convert-input2", help="legacy: write a ptmweave-network/1 folder from input2.csv")
    p.add_argument("input2", type=Path)
    p.add_argument("--ids", type=Path, required=True, help="output of `ptmweave map entities.csv --key entity`")
    p.add_argument("--evidence-class", choices=EVIDENCE_CLASSES, required=True,
                   help="evidence class of the edges (input2 does not record it)")
    p.add_argument("-o", "--out", type=Path, default=Path("network"), help="folder to write (must not exist)")

    p = sub.add_parser("example", help="write the synthetic example project (config.toml, data/input1.csv, data/ids.csv, data/network/)")
    p.add_argument("folder", type=Path)
    p.add_argument("--n-starts", type=int, default=4)

    p = sub.add_parser("app", help="start the guided GUI (the same as kinopt-app)")
    p.add_argument("app_args", nargs=argparse.REMAINDER, help="options of kinopt-app")

    p = sub.add_parser("readout", help="network readout of a results folder: every analysis table as CSV")
    p.add_argument("results_dir", type=Path)
    p.add_argument("--out", type=Path, default=None, help="output folder (default <results_dir>/readout)")

    p = sub.add_parser("similarity", help="Fréchet distance between observed and estimated series per site")
    p.add_argument("results_dir", type=Path)
    p.add_argument("--out", type=Path, default=None, help="CSV to write (default <results_dir>/curve_similarity.csv)")
    return parser


def _example(args) -> int:
    from kinopt.examples import write_example
    cfg = write_example(args.folder, n_starts=args.n_starts)
    print(f"example project in {args.folder}: run it with `kinopt run --config {cfg}`")
    return 0


def _app(args) -> int:
    from kinopt.app.__main__ import main as app_main
    return app_main(args.app_args)


def _readout(args) -> int:
    from kinopt.analysis import network_readout
    out = args.out or args.results_dir / "readout"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in network_readout(args.results_dir).items():
        table.to_csv(out / f"{name}.csv", index=False)
    print(f"readout tables in {out}")
    return 0


def _similarity(args) -> int:
    from kinopt.analysis import curve_similarity, load_run
    run = load_run(args.results_dir)
    out = args.out or args.results_dir / "curve_similarity.csv"
    curve_similarity(run.observed, run.estimated, run.time_points).to_csv(out, index=False)
    print(f"curve similarity in {out}")
    return 0


def _run(args) -> int:
    from kinopt import api
    _check_study_options(args)
    overrides = {field: getattr(args, opt.lstrip("-").replace("-", "_")) for opt, (field, _) in _RUN_OPTIONS.items()}
    overrides["baseline_share"] = args.baseline_share
    overrides = {k: v for k, v in overrides.items() if v is not None}
    overrides.update(plots=not args.no_plots, fit_analysis=not args.no_fit_analysis, report=not args.no_report,
                     bundle=not args.no_bundle)
    if args.study is not None:
        result = api.run_study(args.study, args.condition, config=args.config, **overrides)
    else:
        result = api.run(api.load_config(args.config, **overrides))
    print(f"best objective {result.best_objective:.10g} (start {result.selected_start}); results in "
          f"{result.results_dir}")
    if result.bundle is not None:
        print(f"run bundle: {result.bundle}")
    return 0


def _bundle(args) -> int:
    from kinopt.bundle import check_bundle, make_bundle
    if args.check:
        report = check_bundle(args.path)
        for w in report.warnings:
            print(f"warning: {w}")
        for e in report.errors:
            print(f"error: {e}")
        print(f"{args.path}: {'ok' if report.ok else 'INVALID'} ({len(report.errors)} errors)")
        return 0 if report.ok else 1
    out = make_bundle(args.path, out_dir=args.out, zip=args.zip, max_input_bytes=int(args.max_input_mb * 2**20))
    print(f"run bundle: {out}")
    return 0


def _entities(args) -> int:
    from kinopt.inputs.legacy import write_entities
    n, left_out = write_entities(args.out, args.input1, args.input2)
    for label in left_out:
        print(f"left out: {label} (not one residue and position)")
    print(f"{n} entities in {args.out}; next: ptmweave map {args.out} --key entity -o ids.csv")
    return 0


def _convert_input2(args) -> int:
    import json
    from kinopt.inputs.legacy import convert_input2
    out = convert_input2(args.input2, args.ids, args.out, args.evidence_class)
    manifest = json.loads((out / "manifest.json").read_text())
    for u in manifest["unmapped"]:
        print(f"unmapped: {u['entity']} ({u['reason']})")
    print(f"network in {out}: {manifest['counts']['edges']} edges, licence unknown")
    return 0


def _validate(args) -> int:
    from kinopt import api
    _check_study_options(args)
    overrides = {}
    for opt in _INPUT_OPTIONS:
        value = getattr(args, opt.lstrip("-").replace("-", "_"))
        if value is not None:
            overrides[_RUN_OPTIONS[opt][0]] = value
    if args.study is not None:
        report = api.validate_study(args.study, args.condition, config=args.config)
    else:
        report = api.validate_config(api.load_config(args.config, **overrides))
    for row in report.checks.itertuples():
        print(f"[{row.status:7s}] {row.check}" + (f" ({row.count})" if row.count else "")
              + (f": {row.detail}" if row.detail else ""))
    return 0 if report.ok else 1


def main(argv=None) -> int:
    """Entry point of the ``kinopt`` command.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit status.
    """
    from kinopt.inputs import InputError
    args = build_parser().parse_args(argv)
    commands = {"run": _run, "validate": _validate, "bundle": _bundle, "readout": _readout,
            "similarity": _similarity, "example": _example, "app": _app,
            "entities": _entities, "convert-input2": _convert_input2}
    try:
        return commands[args.command](args)
    except InputError as exc:  # a file that breaks its contract: the message says what to do, no traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1


def console_main() -> None:
    """Console script ``kinopt``: `main` with a clean exit (``kinopt._exit.run_and_exit``)."""
    from kinopt._exit import run_and_exit
    run_and_exit(main)


if __name__ == "__main__":
    console_main()
