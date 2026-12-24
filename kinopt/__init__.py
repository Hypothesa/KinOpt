"""KinOpt: optimization-based estimation of cumulative kinase effects on substrate phosphorylation.

Subpackages:

- `kinopt.local`: fits the kinase-substrate model with local (gradient-based) optimization and writes the
  results workbook.
- `kinopt.fitanalysis`: post-fit plots and tables built from the results workbook.
- `kinopt.optimality`: constraint (feasibility) checks and summary statistics on the results workbook.
"""


def _read_version() -> str:
    """Version of KinOpt: the installed package's metadata, or pyproject.toml in a clone."""
    from pathlib import Path
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.exists():
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover
            import tomli as tomllib
        return tomllib.loads(pyproject.read_text())["project"]["version"]
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("kinopt")
    except PackageNotFoundError:  # a source tree that is neither a clone nor installed
        return "unknown"


__version__ = _read_version()


def __getattr__(name):
    # `kinopt.KinOpt` is imported on first use, so `import kinopt` stays as light as before.
    if name == "KinOpt":
        from kinopt.facade import KinOpt
        return KinOpt
    raise AttributeError(f"module 'kinopt' has no attribute {name!r}")
