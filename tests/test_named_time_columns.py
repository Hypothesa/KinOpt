"""input1 time columns named by their time read identically to the positional x1..x14 (KinOpt)."""
import numpy as np
import pandas as pd
import pytest

from kinopt import api
from kinopt.local.optcon import build_K_data, build_P_initial
from kinopt.local.utils.iodata import apply_scaling
from kinopt.local.utils.timecols import time_columns, positional_names
from test_k1_kinase_ordering import INPUT2_ROWS, _full_df, _interact_df

TIMES = [0, 0.5, 0.75, 1, 2, 4, 8, 15, 30, 60, 120, 240, 480, 960]
NAMES = ["0", "0.5", "0.75", "1", "2", "4", "8", "15", "30", "60", "120", "240", "480", "960"]


def _named(df):
    return df.rename(columns=dict(zip(positional_names(), NAMES)))


def test_arrays_identical():
    old, new = _full_df(), _named(_full_df())
    assert list(new.columns[2:]) == NAMES
    pa, pb = build_P_initial(old, _interact_df(INPUT2_ROWS)), build_P_initial(new, _interact_df(INPUT2_ROWS))
    np.testing.assert_array_equal(pa[1], pb[1])
    ka, kb = build_K_data(old, _interact_df(INPUT2_ROWS), True), build_K_data(new, _interact_df(INPUT2_ROWS), True)
    np.testing.assert_array_equal(ka[1], kb[1])


def test_scaling_identical():
    old, new = _full_df(), _named(_full_df())
    a = apply_scaling(old.copy(), time_columns(old.columns), "min_max", 7, None)
    b = apply_scaling(new.copy(), time_columns(new.columns), "min_max", 7, None)
    np.testing.assert_array_equal(a[positional_names()].to_numpy(), b[NAMES].to_numpy())


def test_validate_inputs_same_report(tmp_path):
    old, new = _full_df(), _named(_full_df())
    i2 = pd.DataFrame([{"GeneID": g, "Psite": p, "Kinase": "{" + ",".join(k) + "}"} for g, p, k in INPUT2_ROWS])
    ra, rb = api.validate_inputs(old, i2), api.validate_inputs(new, i2)
    assert ra.checks.equals(rb.checks)


def test_positional_warns(caplog):
    with caplog.at_level("WARNING"):
        assert time_columns(["GeneID", "Psite"] + positional_names()) == positional_names()
    assert "by position" in caplog.text


def test_grid_check():
    assert time_columns(NAMES, grid=TIMES) == NAMES
    assert time_columns([str(t / 60) for t in TIMES], grid=TIMES, time_unit="h")
    with pytest.raises(ValueError, match="configured time points"):
        time_columns(NAMES, grid=[t + 1 for t in TIMES])


@pytest.mark.parametrize("cols, msg", [
    (NAMES[:5] + ["x6"] + NAMES[6:], "mix"),
    (NAMES[:13], "13 time columns"),
    (NAMES[:6] + NAMES[5:13], "two columns of time"),
    ([NAMES[1], NAMES[0]] + NAMES[2:], "not sorted"),
    (["x1", "x2"], "missing time columns"),
])
def test_refused(cols, msg):
    with pytest.raises(ValueError, match=msg):
        time_columns(cols)
