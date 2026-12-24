"""Write the reference values of a default fit, for tests/test_default_fit_unchanged.py.

The fit is that of the invented shared study ``tests/data/ecosystem_study_2`` with every setting at its default (only
plots, the fit analysis, the report and parallel workers are off). The reference holds values, not files: the fitted α
and β, the objective, and every table of the run bundle. Parquet files record the pyarrow version that wrote them, so
their checksums are not compared.

Rewrite the reference only for a change that is meant to change default fits, and say so in the release notes:

    pixi run -e dev python tools/default_fit_reference.py tests/data/default_fit_reference
"""
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "tests" / "data" / "ecosystem_study_2"
#: Run settings of the reference: outputs and workers only; the model, loss, solver and starts stay at their defaults.
SETTINGS = dict(plots=False, fit_analysis=False, report=False, n_jobs=1, quiet=True)
#: Columns that differ between two identical fits (wall-clock times).
VOLATILE = {"runtime_s"}


def default_fit(workdir):
    """Fit a copy of the shared study with the default settings; return the run result."""
    from kinopt import api
    study = Path(workdir) / "study"
    shutil.copytree(STUDY, study)
    return api.run_study(study, **SETTINGS)


def reference_values(result):
    """The values the reference holds: ``{name: DataFrame}`` and the objective."""
    from kinopt import api
    sheets = api.read_results(result.results_dir).sheets
    out = {"sheet_alpha": sheets["Alpha Values"], "sheet_beta": sheets["Beta Values"]}
    with zipfile.ZipFile(result.bundle) as z:
        for member in sorted(n for n in z.namelist() if "/tables/" in n and n.endswith(".parquet")):
            out["table_" + Path(member).stem] = pd.read_parquet(io.BytesIO(z.read(member)))
    out = {k: v.drop(columns=[c for c in v.columns if c in VOLATILE]) for k, v in out.items()}
    summary = sheets["Summary"].set_index(sheets["Summary"].columns[0]).iloc[:, 0]
    (objective,) = [float(v) for k, v in summary.items() if str(k).startswith("Objective")]  # "Objective (<loss>)"
    return out, objective


def main(folder):
    folder = Path(folder)
    with tempfile.TemporaryDirectory() as tmp:
        tables, objective = reference_values(default_fit(tmp))
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g")
    (folder / "objective.json").write_text(json.dumps({"objective": objective}, indent=1) + "\n")
    print(f"{len(tables)} tables and the objective in {folder}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "tests" / "data" / "default_fit_reference")
