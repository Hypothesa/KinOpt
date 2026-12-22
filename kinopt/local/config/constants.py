"""Paths, defaults and command-line arguments for kinopt.local.

The module constants (``OUT_DIR``, ``OUT_FILE``, ``INPUT1``, ``NETWORK``, ``IDS``, ``LOG_DIR``, ``START_SEED``, ``N_STARTS``,
``JITTER_SCALE``, ``TIME_POINTS``, ...) are read from the ``[kinopt]`` table of config.toml merged with
``[kinopt.modes.local]`` (via ``config_loader.load``) on first use, not on import, so KinOpt can be imported and
used as a library without a config.toml. `ensure_output_dirs()` creates the results and log folders when a run
starts.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np

from config_loader import load
from kinopt.inputs.prepare import KINASE_DATA_FALLBACKS, resolve_kinase_data_fallback
from kinopt.local.opt.methods import METHOD_ALIASES, METHODS

@lru_cache(maxsize=1)
def _values() -> dict:
    """Read config.toml once (on first use) and return the derived paths and defaults."""
    cfg = load("local", "kinopt")
    paths = cfg.get("_paths", {}) or {}
    root = Path(cfg["_root"])
    data_dir = root / paths.get("data_dir", "data")
    out_dir = root / paths.get("results_dir", "results")
    return {
        "_CFG": cfg,
        "PROJECT_ROOT": root,
        "DATA_DIR": data_dir,
        "OUT_DIR": out_dir,
        "LOG_DIR": root / paths.get("logs_dir", "results/logs"),
        "ODE_DATA_DIR": root / paths.get("ode_data_dir", "data/ode"),
        "INPUT1": data_dir / cfg.get("input1", "input1.csv"),
        "NETWORK": data_dir / cfg.get("network", "network"),
        "IDS": data_dir / cfg.get("ids", "ids.csv"),
        "OUT_FILE": out_dir / cfg.get("out_file", "kinopt_results.xlsx"),
        "START_SEED": int(cfg.get("start_seed", 20260115)),
        # Multistart settings; optional config keys, defaults are the values used before they existed.
        "N_STARTS": int(cfg.get("n_starts", 10)),
        "JITTER_SCALE": float(cfg.get("jitter_scale", 0.20)),
        # Optional: a run takes its times from input1's headers. None if missing (an error on use).
        "TIME_POINTS": None if cfg.get("time_points") is None else np.asarray(cfg["time_points"], dtype=float),
    }


_LAZY_NAMES = {"_CFG", "PROJECT_ROOT", "DATA_DIR", "OUT_DIR", "LOG_DIR", "ODE_DATA_DIR", "INPUT1", "NETWORK", "IDS",
               "OUT_FILE", "START_SEED", "N_STARTS", "JITTER_SCALE", "TIME_POINTS"}


def __getattr__(name):
    """Resolve the module constants (``OUT_DIR``, ``INPUT1``, ``START_SEED``, ...) from config.toml on first use.

    Other names (for example ``__path__``, which the import system asks for) raise AttributeError without reading
    any configuration.
    """
    if name in _LAZY_NAMES:
        value = _values()[name]
        if name == "TIME_POINTS" and value is None:
            raise ValueError("config.toml has no [kinopt] time_points: pass time_points (minutes)")
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def ensure_output_dirs():
    """Create the results and log folders of a run (from config.toml).

    Called by ``main()`` when a run starts; importing this module creates nothing.
    """
    for d in (_values()["OUT_DIR"], _values()["LOG_DIR"]):
        d.mkdir(parents=True, exist_ok=True)


def _local_settings(config_path) -> dict:
    """``[kinopt]`` merged with ``[kinopt.modes.local]`` of a config.toml."""
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib
    raw = tomllib.loads(Path(config_path).read_text())
    kin = dict(raw.get("kinopt", {}) or {})
    kin.update((kin.pop("modes", {}) or {}).get("local", {}) or {})
    return kin


def parse_args_namespace(argv=None):
    """Parse the kinopt.local command-line arguments, with defaults from config.toml.

    Defaults come from config.toml (``[kinopt]`` merged with ``[kinopt.modes.local]``): the file given with
    ``--config``, else the one ``config_loader`` finds.

    Args:
        argv (list[str] | None): Arguments to parse; defaults to ``sys.argv[1:]``.

    Returns:
        argparse.Namespace: All options, including ``prediction_transform`` and ``copy_to_ode_data_dir``.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    config_path = pre.parse_known_args(argv)[0].config
    config_missing = None
    if config_path is not None:
        _CFG = _local_settings(config_path)
    else:
        try:
            _CFG = _values()["_CFG"]
        except FileNotFoundError as exc:  # --help still works; a run stops with a clear message below
            _CFG, config_missing = {}, exc
    parser = argparse.ArgumentParser(
        description="KinOpt: fit the kinase weights (alpha) and kinase-site weights (beta) to phosphosite time series. "
                    "Defaults come from config.toml."
    )

    parser.add_argument("--config", type=Path, default=None,
                        help="config.toml to use (default: the one above the working directory, or in the clone)")
    parser.add_argument("--lower_bound", type=float, default=float(_CFG.get("lower_bound", -4.0)))
    parser.add_argument("--upper_bound", type=float, default=float(_CFG.get("upper_bound", 4.0)))

    parser.add_argument(
        "--loss_type",
        type=str,
        choices=["base", "weighted", "softl1", "cauchy", "arctan"],
        default=str(_CFG.get("loss_type", "weighted")),
        help="Loss function to use.",
    )

    parser.add_argument("--loss_version", type=int, choices=[2, 1], default=int(_CFG.get("loss_version", 2)),
                        help="Scaling of the weighted loss; 1 only reproduces runs of KinOpt 0.10.0 and 0.11.0.")

    parser.add_argument(
        "--kinase_data_fallback",
        type=str,
        choices=list(KINASE_DATA_FALLBACKS),
        default=None,
        help="A kinase without any input1 series: drop only that kinase (default), stop (error) or drop its sites.",
    )

    parser.add_argument(
        "--estimate_missing_kinases",
        type=str,
        choices=["yes", "no"],
        default=None,
        help="Deprecated: yes is --kinase_data_fallback error, no is drop_sites.",
    )

    parser.add_argument(
        "--scaling_method",
        type=str,
        choices=["min_max", "log", "temporal", "segmented", "slope", "cumulative", "none"],
        default=str(_CFG.get("scaling_method", "none")),
        help="Scaling method for time-series data.",
    )

    parser.add_argument("--split_point", type=int, default=int(_CFG.get("split_point", 9)))

    # Keep CLI format intact but allow TOML list as the default
    default_seg = _CFG.get("segment_points", [0, 3, 6, 9, 14])
    default_seg_str = ",".join(str(int(x)) for x in default_seg)

    parser.add_argument(
        "--segment_points",
        type=str,
        default=default_seg_str,
        help="Comma-separated segment points for segmented scaling.",
    )

    parser.add_argument(
        "--method",
        type=str,
        choices=list(METHODS) + list(METHOD_ALIASES),
        default=str(_CFG.get("method", "scipy-slsqp")),
        help="Optimization method: scipy-slsqp keeps the constraints exactly; the others are approximate "
             "(penalty).",
    )

    parser.add_argument(
        "--prediction_transform",
        type=str,
        choices=["clip", "none", "softplus"],
        default=str(_CFG.get("prediction_transform", "none")),
        help="Transform of the prediction in the objective and in Estimated: none (default), clip (max(0, x), the "
             "default up to 0.10.0) or softplus.",
    )

    parser.add_argument(
        "--copy_to_ode_data_dir",
        action="store_true",
        help="Also copy the results workbook into paths.ode_data_dir (may overwrite the workbook there).",
    )

    args = parser.parse_args(argv)
    if config_missing is not None:
        parser.error(f"{config_missing} Or pass --config PATH.")
    # The command line replaces config.toml, under either name of the setting.
    given = args.kinase_data_fallback is not None or args.estimate_missing_kinases is not None
    old = None if args.estimate_missing_kinases is None else args.estimate_missing_kinases == "yes"
    try:
        args.kinase_data_fallback = (
            resolve_kinase_data_fallback(args.kinase_data_fallback, old) if given else
            resolve_kinase_data_fallback(_CFG.get("kinase_data_fallback"), _CFG.get("estimate_missing_kinases")))
    except ValueError as exc:
        parser.error(str(exc))
    # argparse does not check defaults against `choices`, so check the value from config.toml here.
    if args.method not in METHODS and args.method not in METHOD_ALIASES:
        parser.error(f"method {args.method!r} (config.toml) is not supported; choose from {', '.join(METHODS)}")

    if args.prediction_transform not in ("clip", "none", "softplus"):
        parser.error(f"prediction_transform {args.prediction_transform!r} (config.toml) is not supported")
    return args


def parse_args():
    """Parse the kinopt.local command-line arguments (compatibility form of `parse_args_namespace`).

    Returns:
        tuple: ``(lower_bound, upper_bound, loss_type, estimate_missing, scaling_method, split_point,
        seg_points, method, copy_to_ode_data_dir)``. ``lower_bound`` and ``upper_bound`` are the beta
        bounds; ``estimate_missing`` is true if a kinase without data stops the run; ``seg_points`` is a list of ints for ``segmented``
        scaling and ``None`` otherwise; ``copy_to_ode_data_dir`` is a bool.
    """
    args = parse_args_namespace()
    estimate_missing = args.kinase_data_fallback == "error"
    seg_points = list(map(int, args.segment_points.split(","))) if args.scaling_method == "segmented" else None

    return (
        args.lower_bound,
        args.upper_bound,
        args.loss_type,
        estimate_missing,
        args.scaling_method,
        args.split_point,
        seg_points,
        args.method,
        args.copy_to_ode_data_dir,
    )
