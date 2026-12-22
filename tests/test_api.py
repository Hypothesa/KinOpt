"""Library API: load_config, validate_inputs, run, read_results; the CLI and the API give identical results."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kinopt
from kinopt import api
from kinopt.examples import ACCESSIONS, ids_table, write_network
from test_k1_kinase_ordering import INPUT2_ROWS, SERIES_ROWS, TIME, _full_df

ROOT = Path(__file__).resolve().parents[1]


def write_project(folder, n_starts=2):
    """A small invented project: data/input1.csv, data/ids.csv, data/network/ and a config.toml with few starts."""
    data = Path(folder) / "data"
    data.mkdir(parents=True, exist_ok=True)
    ids = ids_table(SERIES_ROWS)
    ids.to_csv(data / "ids.csv", index=False)
    series = _full_df()[TIME]
    series.insert(0, "series", ids["series"])
    series.to_csv(data / "input1.csv", index=False)
    write_network(data / "network", [(g, p, ",".join(k)) for g, p, k in INPUT2_ROWS])
    cfg = (ROOT / "config.toml").read_text()
    cfg = cfg.replace('results_dir   = "results_test"', 'results_dir   = "results"')
    cfg = cfg.replace('logs_dir      = "results_test/logs"', 'logs_dir      = "results/logs"')
    cfg = cfg.replace("n_starts = 64", f"n_starts = {n_starts}")
    cfg = cfg.replace("[kinopt]\n", '[kinopt]\ntime_unit = "min"\nvalue_type = "linear_fc"\n', 1)
    (Path(folder) / "config.toml").write_text(cfg)
    return Path(folder)


def test_public_api_names():
    for name in ("RunConfig", "load_config", "validate_inputs", "run", "read_results"):
        assert hasattr(api, name), name
    assert kinopt.__version__


def test_load_config_reads_toml_and_applies_overrides(tmp_path):
    proj = write_project(tmp_path)
    cfg = api.load_config(proj / "config.toml", n_starts=3, prediction_transform="softplus")
    assert cfg.input1 == proj / "data" / "input1.csv" and cfg.results_dir == proj / "results"
    assert (cfg.method, cfg.n_starts, cfg.jitter_scale, cfg.start_seed) == ("scipy-slsqp", 3, 0.10, 20260115)
    assert cfg.prediction_transform == "softplus"
    with pytest.raises(ValueError):
        api.load_config(proj / "config.toml", method="trust-constr")
    with pytest.raises(TypeError):
        api.load_config(proj / "config.toml", not_a_setting=1)


def test_validate_inputs_reports_problems(tmp_path):
    proj = write_project(tmp_path)
    data = proj / "data"
    ok = api.validate_inputs(data / "input1.csv", data / "network", data / "ids.csv", "min", "linear_fc")
    assert ok.ok and ok.errors.empty
    assert ok.coverage["sites"] == 4 and ok.coverage["kinases"] == 3 and ok.coverage["kinases_with_series"] == 3

    # a kinase without any series: dropped by default, or an error, or dropped with its sites
    input1 = pd.read_csv(data / "input1.csv")
    no_ak = input1[input1["series"] != "AK"]
    rep = api.validate_inputs(no_ak, data / "network", data / "ids.csv", "min", "linear_fc")
    assert rep.ok and "kinase without series" in set(rep.checks[rep.checks["status"] == "warning"]["check"])
    rep = api.validate_inputs(no_ak, data / "network", data / "ids.csv", "min", "linear_fc", kinase_data_fallback="error")
    assert set(rep.errors["check"]) == {"kinase without series"} and ACCESSIONS["AK"] in rep.errors["detail"].iloc[0]
    rep = api.validate_inputs(no_ak, data / "network", data / "ids.csv", "min", "linear_fc",
                              kinase_data_fallback="drop_sites")
    assert rep.ok and len(rep.skipped) == 2 and rep.coverage["sites"] == 2

    # an undeclared unit or value type is an error, never a guess
    for unit, kind in (("", "linear_fc"), ("min", ""), ("min", "fold change")):
        assert not api.validate_inputs(input1, data / "network", data / "ids.csv", unit, kind).ok


def test_api_and_cli_refuse_positional_columns(tmp_path, capsys):
    from kinopt.cli import main
    proj = write_project(tmp_path)
    path = proj / "data" / "input1.csv"
    df = pd.read_csv(path)
    df.columns = ["series"] + [f"x{i}" for i in range(1, len(df.columns))]
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="phoskintime convert-times"):
        api.run(api.load_config(proj / "config.toml"))
    assert main(["validate", "--config", str(proj / "config.toml")]) == 1
    assert "phoskintime convert-times" in capsys.readouterr().out
    assert main(["run", "--config", str(proj / "config.toml")]) == 1
    assert "phoskintime convert-times" in capsys.readouterr().err


def test_run_writes_results_kkt_and_provenance(tmp_path):
    proj = write_project(tmp_path)
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, n_jobs=1)
    res = api.run(cfg)
    assert res.workbook == proj / "results" / "kinopt_results.xlsx" and res.workbook.exists()
    sheets = pd.read_excel(res.workbook, sheet_name=None)
    assert {"Alpha Values", "Beta Values", "Summary", "Observed", "Estimated", "Residuals", "KKT",
            "KKT Multipliers"} <= set(sheets)
    assert set(sheets["KKT"]["condition"]) == {"stationarity", "primal feasibility", "dual feasibility",
                                               "complementary slackness"}
    prov = json.loads((proj / "results" / "run_config.json").read_text())
    assert prov["config"]["prediction_transform"] == "none" and prov["config"]["start_seed"] == 20260115
    assert len(prov["seeds"]) == 2 and prov["kinopt_version"] == kinopt.__version__
    # KKT cross-check: the same gradient with least-squares-estimated multipliers
    est = prov["kkt"]["estimated_multipliers"]
    assert est["source"] == "estimated" and {c["condition"] for c in est["conditions"]} == set(sheets["KKT"]["condition"])
    out = api.read_results(proj / "results")
    assert out.best_objective == pytest.approx(res.best_objective)
    assert len(out.multistart) == 2 and "Alpha Values" in out.sheets


def test_cli_and_api_give_identical_results(tmp_path):
    cli_proj = write_project(tmp_path / "cli")
    api_proj = write_project(tmp_path / "api")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg"}
    run = subprocess.run([sys.executable, "-m", "kinopt", "run", "--config", str(cli_proj / "config.toml"),
                          "--no-plots", "--no-fit-analysis", "--no-report"],
                         cwd=cli_proj, capture_output=True, text=True, env=env, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    api.run(api.load_config(api_proj / "config.toml", plots=False, fit_analysis=False, report=False))
    a = pd.read_excel(cli_proj / "results" / "kinopt_results.xlsx", sheet_name=None)
    b = pd.read_excel(api_proj / "results" / "kinopt_results.xlsx", sheet_name=None)
    for sheet, col in (("Alpha Values", "Alpha"), ("Beta Values", "Beta")):
        np.testing.assert_array_equal(a[sheet][col].to_numpy(), b[sheet][col].to_numpy())
    pd.testing.assert_frame_equal(a["Estimated"], b["Estimated"], check_exact=True)


def test_quiet_run_keeps_the_console_clean_and_the_log_complete(tmp_path, capfd):
    proj = write_project(tmp_path)
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=False, bundle=False, n_jobs=1)
    api.run(cfg, quiet=True)
    out, err = capfd.readouterr()
    assert "INFO" not in out + err and "\\begin{table}" not in out + err
    log = "".join(p.read_text() for p in (proj / "results" / "logs").glob("*.log"))
    assert "Started" in log and "KKT diagnostics" in log
