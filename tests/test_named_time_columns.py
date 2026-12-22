"""input1's columns are named by their time in a declared unit; x1..xN is refused with the way out."""
import numpy as np
import pandas as pd
import pytest

from kinopt.examples import ACCESSIONS, ids_table
from kinopt.inputs import InputError, read_series
from kinopt.local.utils.iodata import apply_scaling
from kinopt.local.utils.timecols import check_grid, column_minutes, time_columns

NAMES = ["0", "0.5", "2", "24"]
ROWS = [("ZK", None), ("SUB1", "S_10")]


def _input1(values, names=NAMES):
    df = pd.DataFrame(np.asarray(values, dtype=float), columns=names)
    df.insert(0, "series", ["ZK", "SUB1_S10"])
    return df


def test_labels_and_minutes():
    assert time_columns(["GeneID", "Psite", *NAMES]) == NAMES
    assert column_minutes(NAMES, "min") == [0, 0.5, 2, 24]
    assert column_minutes(NAMES, "h") == [0, 30, 120, 1440]
    np.testing.assert_allclose(column_minutes(NAMES, "s"), [0, 0.5 / 60, 2 / 60, 0.4])
    for unit in ("", None, "minutes", "d"):
        with pytest.raises(ValueError, match="time_unit"):
            column_minutes(NAMES, unit)


@pytest.mark.parametrize("cols, msg", [
    (["x1", "x2", "x3"], "phoskintime convert-times"),
    (["0", "x2", "4"], "phoskintime convert-times"),
    (["0", "2", "2.0"], "two columns of time"),
    (["2", "0"], "not sorted"),
    (["GeneID", "Psite"], "no time columns"),
])
def test_refused(cols, msg):
    with pytest.raises(ValueError, match=msg):
        time_columns(cols)


def test_optional_check_of_the_times():
    check_grid([0, 30, 120], [0, 30, 120])
    with pytest.raises(ValueError, match="time_points"):
        check_grid([0, 30, 120], [0, 30, 60])
    with pytest.raises(ValueError, match="time_points"):
        check_grid([0, 30, 120], [0, 30])


def test_a_repeated_header_in_a_file_is_refused(tmp_path):
    (tmp_path / "input1.csv").write_text("series,0,2,2\nZK,1,2,3\n")
    with pytest.raises(InputError, match="two columns of time"):
        read_series(tmp_path / "input1.csv", ids_table(ROWS), "min", "linear_fc")
    (tmp_path / "input1.csv").write_text("series,0\nZK,1\n")
    with pytest.raises(InputError, match="at least two times"):
        read_series(tmp_path / "input1.csv", ids_table(ROWS), "min", "linear_fc")


def test_value_types_give_linear_fold_changes():
    linear = np.array([[1.0, 2.0, 4.0, 0.5], [1.0, 1.0, 0.25, 8.0]])
    scale = np.array([[7.0], [0.5]])
    args = (ids_table(ROWS), "h")
    ref, minutes, genes, record = read_series(_input1(linear), *args, "linear_fc")
    assert minutes == [0, 30, 120, 1440] and list(ref.columns[2:]) == ["0", "30", "120", "1440"]
    assert list(ref["GeneID"]) == [ACCESSIONS["ZK"], ACCESSIONS["SUB1"]] and ref["Psite"].tolist()[1] == "S_10"
    assert genes[ACCESSIONS["ZK"]] == "ZK" and record["values"]["baseline"] is None
    for values, kind, baseline in ((np.log2(linear), "log2_fc", None), (linear * scale, "intensity", 0),
                                   (np.log2(linear * scale), "log2_intensity", "first")):
        got, _, _, rec = read_series(_input1(values), *args, kind, baseline)
        np.testing.assert_allclose(got.iloc[:, 2:].to_numpy(float), linear, rtol=1e-12, err_msg=kind)
        assert rec["values"]["value_type"] == kind and rec["values"]["baseline"] == (None if baseline is None else 0)


def test_value_types_are_declared_and_checked():
    ok = _input1(np.ones((2, 4)))
    ids = ids_table(ROWS)
    for kind in ("", None, "ratio"):
        with pytest.raises(InputError, match="value_type"):
            read_series(ok, ids, "min", kind)
    with pytest.raises(InputError, match="baseline"):
        read_series(ok, ids, "min", "intensity")
    with pytest.raises(InputError, match="baseline"):
        read_series(ok, ids, "min", "intensity", 3)
    with pytest.raises(InputError, match="baseline"):
        read_series(ok, ids, "min", "linear_fc", 0)
    with pytest.raises(InputError, match="negative"):  # log2 values declared as linear
        read_series(_input1(np.log2([[1, 2, 4, 0.5], [1, 1, 1, 1]])), ids, "min", "linear_fc")


@pytest.mark.parametrize("method", ["min_max", "log", "temporal", "segmented"])
def test_scaling_works_on_any_number_of_times(method):
    df, _, _, _ = read_series(_input1([[1, 2, 4, 0.5], [1, 1, 0.25, 8]]), ids_table(ROWS), "min", "linear_fc")
    out = apply_scaling(df.copy(), NAMES, method, 2, [0, 2, 4])
    assert out[NAMES].shape == (2, 4) and np.isfinite(out[NAMES].to_numpy(float)).all()
    if method == "log":
        np.testing.assert_allclose(out[NAMES].to_numpy(float), np.log(df[NAMES].to_numpy(float)))
    if method in ("temporal", "segmented"):
        with pytest.raises(ValueError, match="time"):
            apply_scaling(df.copy(), NAMES, method, 9, [0, 9])
