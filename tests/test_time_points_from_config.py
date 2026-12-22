"""The times come from input1's headers: neither the source code nor the shipped configuration holds a time grid."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [p for d in ("kinopt", "processing", "config") for p in (ROOT / d).rglob("*.py")] + [ROOT / "config_loader.py"]


def test_no_time_grid_in_the_source():
    pattern = re.compile(r"DEFAULT_TIME_POINTS|\b960(\.0)?\b|0\.5,\s*0\.75")
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in SOURCES for i, line in enumerate(p.read_text().splitlines(), 1)
            if pattern.search(line)]
    assert not hits, hits


def test_unit_and_value_type_have_no_default(tmp_path):
    from kinopt import api
    from test_api import write_project
    files = dict(input1="a.csv", network="n", ids="i.csv", results_dir="r")
    with pytest.raises(TypeError):
        api.RunConfig(**files)
    assert api.RunConfig(**files, time_unit="h", value_type="log2_ratio").value_type == "log2_fc"
    proj = write_project(tmp_path)
    text = (proj / "config.toml").read_text()
    for key in ("time_unit", "value_type"):
        (proj / "config.toml").write_text(re.sub(rf"(?m)^{key}\s*=.*$", "", text))
        with pytest.raises(ValueError, match=key):
            api.load_config(proj / "config.toml")


def test_shipped_config_declares_nothing_about_the_data():
    import tomllib
    from kinopt import api
    shipped = tomllib.loads((ROOT / "config.toml").read_text())["kinopt"]
    assert not {"time_points", "time_unit", "value_type", "baseline"} & set(shipped)
    with pytest.raises(ValueError, match="time_unit and value_type"):
        api.load_config(ROOT / "config.toml")


def test_analysis_functions_require_time_points():
    from kinopt.analysis import auc, time_windows
    with pytest.raises(TypeError):
        auc([1.0, 2.0])
    with pytest.raises(TypeError):
        time_windows()
    assert auc([1.0, 1.0], [0.0, 2.0]) == pytest.approx(1.0)


def test_the_run_records_the_times_of_the_headers(tmp_path):
    from kinopt.examples import EXAMPLE_TIMES, example_inputs
    from kinopt.inputs import prepare_inputs
    f = example_inputs(tmp_path)
    got = prepare_inputs(f["input1"], f["network"], f["ids"], "h", "linear_fc")
    assert got.time_points == [float(t) * 60 for t in EXAMPLE_TIMES]
    assert got.record["time"]["time_unit"] == "h" and got.record["time"]["times"] == [float(t) for t in EXAMPLE_TIMES]


def test_gui_asks_for_unit_and_value_type_without_a_config_file(tmp_path):
    from kinopt.app.backend import Session
    from kinopt.examples import write_example
    with_cfg = Session(tmp_path / "w1", config=write_example(tmp_path / "p"))
    assert with_cfg.defaults()["values"]["time_unit"] == "min"
    assert with_cfg.run_config({}).value_type == "linear_fc"
    without = Session(tmp_path / "w2", config=None)
    assert without.defaults()["values"]["time_unit"] is None and without.defaults()["values"]["value_type"] is None
    with pytest.raises(ValueError, match="time_unit and value_type"):
        without.run_config({})
    assert without.run_config({"time_unit": "h", "value_type": "log2_fc"}).time_unit == "h"
    # the shipped template declares neither: its other settings are used, and the user is still asked
    shipped = Session(tmp_path / "w3", config=ROOT / "config.toml")
    values = shipped.defaults()["values"]
    assert values["time_unit"] is None and values["value_type"] is None and values["n_starts"] == 64
    with pytest.raises(ValueError, match="time_unit and value_type"):
        shipped.run_config({})
