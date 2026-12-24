"""A default fit gives the values it gave before: α, β, the objective and every table of the run bundle.

The reference in tests/data/default_fit_reference was written by tools/default_fit_reference.py from KinOpt 0.13.0
(main 112a13a), before the optional penalties of issue #22. Values are compared, not files: Parquet files record the
pyarrow version that wrote them. The tolerance allows for rounding that differs between machines; on the machine that
wrote the reference the values are identical.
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
RTOL, ATOL = 1e-6, 1e-8


@pytest.fixture(scope="module")
def fit(tmp_path_factory):
    result = reference_tool.default_fit(tmp_path_factory.mktemp("default_fit"))
    return reference_tool.reference_values(result)


def _same(new, old, name):
    assert list(new.columns) == list(old.columns), name
    assert len(new) == len(old), name
    for col in old.columns:
        a, b = new[col], old[col]
        if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
            np.testing.assert_allclose(pd.to_numeric(a, errors="coerce").to_numpy(float), b.to_numpy(float),
                                       rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=f"{name}.{col}")
        else:
            assert a.astype(str).where(a.notna(), "").tolist() == b.astype(str).where(b.notna(), "").tolist(), \
                f"{name}.{col}"


def test_the_default_objective_is_unchanged(fit):
    _, objective = fit
    old = json.loads((REFERENCE / "objective.json").read_text())["objective"]
    assert objective == pytest.approx(old, rel=RTOL, abs=ATOL)


def test_default_alpha_beta_and_every_bundle_table_are_unchanged(fit):
    tables, _ = fit
    names = sorted(p.stem for p in REFERENCE.glob("*.csv"))
    assert sorted(tables) == names, "the bundle has other tables than the reference"
    for name in names:
        old = pd.read_csv(REFERENCE / f"{name}.csv", keep_default_na=True)
        new = pd.read_csv(pd.io.common.StringIO(tables[name].to_csv(index=False, float_format="%.17g")))
        _same(new, old, name)
