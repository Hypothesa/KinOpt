"""A default fit gives the values it gave before: α, β, the objective and every table of the run bundle.

The reference in tests/data/default_fit_reference was written by tools/default_fit_reference.py from KinOpt 0.13.0
(main 112a13a), before the optional penalties of issue #22. Values are compared, not files: Parquet files record the
pyarrow version that wrote them.

What is compared, and how:

- The fitted result and everything computed from it (α, β, predictions, readouts, metrics): every value, within the
  precision of the optimum. The starts that succeed agree to about 3e-7, and machines differ in which of them is selected:
  six fits with other start seeds moved no value by more than 4.3e-7, so the absolute tolerance is 5e-6. On the machine
  that wrote the reference the values are identical.
- Not compared, because they follow the solver's path or reorder ties of values that are compared: the number of
  iterations and function evaluations (``NOISE_ROWS``) and columns that rank or bucket other columns (``rank``,
  ``*_rank``, ``*_bucket``).
- Per-start tables (``PER_START``): the same starts, seeds and labels, and the objective of each start that succeeded in
  both fits. Which of several starts with the same objective (to about 1e-13) ranks first, the per-start diagnostics and
  the values of a start that failed depend on that rounding: on one thread, or on CI, the ranks change and a failed start
  can converge.
- KKT tables (``SOLVER_DIAGNOSTICS``): the same conditions, tolerances and multiplier labels. Residuals and multipliers
  are at the solver's precision (about 1e-6), so they, their pass flags and where the multipliers came from (the solver,
  or estimated when it reports none that fit) change with the selected start too.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "data" / "default_fit_reference"
spec = importlib.util.spec_from_file_location("default_fit_reference", ROOT / "tools" / "default_fit_reference.py")
reference_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_tool)
RTOL, ATOL = 1e-6, 5e-6
#: Rows that follow the solver's path, not its result.
NOISE_ROWS = {"table_metrics": ("metric", {"Iterations", "Function Evaluations"})}
#: Per-start tables: the columns that are compared in full; the objective is compared for starts that succeeded in both.
PER_START = {"table_convergence": ["start"], "table_multistart": ["start", "seed"],
             "table_multistart_parameters": ["start", "parameter", "protein", "psite", "kinase", "component", "conditional",
                                             "site_id", "gene", "kinase_id", "kinase_gene"]}
#: Solver diagnostics: the columns that are compared.
SOLVER_DIAGNOSTICS = {"table_kkt_conditions": ["condition", "tolerance"],
                      "table_kkt_multipliers": ["kind", "index", "label"]}


@pytest.fixture(scope="module")
def fit(tmp_path_factory):
    result = reference_tool.default_fit(tmp_path_factory.mktemp("default_fit"))
    return reference_tool.reference_values(result)


def _differences(new, old, name, columns=None):
    """Return a list of differences between two tables (empty if they agree)."""
    if list(new.columns) != list(old.columns):
        return [f"{name}: columns {list(new.columns)} != {list(old.columns)}"]
    if len(new) != len(old):
        return [f"{name}: {len(new)} rows != {len(old)}"]
    out = []
    if columns is None:
        columns = [c for c in old.columns if not (c == "rank" or c.endswith("_rank") or c.endswith("_bucket"))]
    for col in columns:
        a, b = new[col], old[col]
        if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
            try:
                x = pd.to_numeric(a, errors="raise").to_numpy(float)
            except (ValueError, TypeError):
                out.append(f"{name}.{col}: not numbers")
                continue
            y = b.to_numpy(float)
            bad = ~np.isclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True)
            if bad.any():
                i = int(np.flatnonzero(bad)[0])
                out.append(f"{name}.{col}: {int(bad.sum())} of {len(y)} differ, e.g. row {i}: {x[i]!r} != {y[i]!r}")
        elif a.astype(str).where(a.notna(), "").tolist() != b.astype(str).where(b.notna(), "").tolist():
            out.append(f"{name}.{col}: text differs")
    return out


def _start_objectives(new, old, name):
    """The objectives of the starts that succeeded in both fits."""
    both = (new["success"].astype(str) == "True") & (old["success"].astype(str) == "True")
    if not both.any():
        return [f"{name}: no start succeeded in both fits"]
    return _differences(new.loc[both, ["objective"]].reset_index(drop=True),
                        old.loc[both, ["objective"]].reset_index(drop=True), name)


def test_the_default_objective_is_unchanged(fit):
    _, objective = fit
    old = json.loads((REFERENCE / "objective.json").read_text())["objective"]
    assert objective == pytest.approx(old, rel=RTOL, abs=ATOL)


def test_default_alpha_beta_and_every_bundle_table_are_unchanged(fit):
    tables, _ = fit
    names = sorted(p.stem for p in REFERENCE.glob("*.csv"))
    assert sorted(tables) == names, "the bundle has other tables than the reference"
    problems = []
    for name in names:
        old = pd.read_csv(REFERENCE / f"{name}.csv")
        new = pd.read_csv(pd.io.common.StringIO(tables[name].to_csv(index=False, float_format="%.17g")))
        if name in NOISE_ROWS:
            key, rows = NOISE_ROWS[name]
            new, old = new[~new[key].isin(rows)].reset_index(drop=True), old[~old[key].isin(rows)].reset_index(drop=True)
        if name in SOLVER_DIAGNOSTICS:
            problems += _differences(new, old, name, SOLVER_DIAGNOSTICS[name])
        elif name in PER_START:
            problems += _differences(new, old, name, PER_START[name])
            if "objective" in old and "success" in old:
                problems += _start_objectives(new, old, name)
        else:
            problems += _differences(new, old, name)
    assert not problems, "\n".join(problems)
