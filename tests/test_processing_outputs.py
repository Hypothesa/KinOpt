"""processing.cleanup writes only to the configured output folder ([paths] data_dir), never to kinopt/ or tfopt/."""
from pathlib import Path

import pandas as pd

import config_loader
from processing import cleanup

ROOT = Path(__file__).resolve().parents[1]


def test_default_output_folder_is_the_configured_data_dir():
    paths = config_loader.load("local", "kinopt")["_paths"]
    assert cleanup.output_dir() == Path(config_loader._project_root()) / paths.get("data_dir", "data")


def test_outputs_go_only_to_the_given_folder(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"source": ["TF1", "COMPLEX:A_B", "TF2"], "source_genesymbol": ["TF1", "A_B", "TF2"],
                  "target_genesymbol": ["G1", "G1", "G9"]}).to_csv(raw / "CollecTRI.csv", index=False)
    pd.DataFrame({"GeneID": ["G1"], "Psite": ["S_1"], "Kinase": ["{K1}"]}).to_csv(raw / "input2.csv", index=False)
    monkeypatch.setattr(cleanup, "base_dir", raw)
    before = {p.name for p in cleanup.BASE.iterdir()}
    out = tmp_path / "out"

    cleanup.process_collecttri(out_dir=out)

    assert sorted(p.name for p in out.iterdir()) == ["input2.csv", "input4.csv"]
    assert pd.read_csv(out / "input4.csv").to_dict("list") == {"Source": ["TF1"], "Target": ["G1"]}
    assert {p.name for p in cleanup.BASE.iterdir()} == before  # nothing written next to the code
    assert not (ROOT / "tfopt").exists() and not (ROOT / "kinopt" / "data").exists()


def test_no_copying_into_kinopt_or_tfopt_data():
    assert not hasattr(cleanup, "move_processed_files")
    source = Path(cleanup.__file__).read_text()
    assert '"tfopt"' not in source and '"kinopt" / "data"' not in source


def test_series_columns_are_named_by_the_declared_times(monkeypatch):
    import pytest
    pivot = pd.DataFrame([[1.0, 2.0, 3.0]], columns=[0, 1, 2])
    monkeypatch.setattr(cleanup, "ms_times", lambda: [0, 0.5, 60])
    assert cleanup.time_names(pivot) == {0: "0", 1: "0.5", 2: "60"}
    monkeypatch.setattr(cleanup, "ms_times", lambda: [0, 0.5])
    with pytest.raises(ValueError, match="ms_times"):
        cleanup.time_names(pivot)


def test_the_times_of_the_ms_table_have_no_default():
    import pytest
    with pytest.raises(ValueError, match="ms_times"):
        cleanup.ms_times()
