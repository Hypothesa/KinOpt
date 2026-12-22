"""The three use cases of the docs (docs/examples/), run as published on the shipped synthetic example."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from kinopt.bundle import check_bundle
from kinopt.examples import example_inputs, write_example

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples"


def _env():
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    env.pop("KINOPT_LOG_DIR", None)
    return env


def test_example_project_is_generated_not_shipped(tmp_path):
    import kinopt.examples
    pkg = Path(kinopt.examples.__file__).parent
    assert not [p for p in pkg.rglob("*") if p.suffix in (".csv", ".xlsx", ".tsv")]
    paths = example_inputs(tmp_path / "gen")
    assert all(p.exists() for p in paths.values())
    cfg = write_example(tmp_path / "p")
    assert cfg.name == "config.toml" and (tmp_path / "p" / "data" / "network" / "manifest.json").exists()
    with pytest.raises(FileExistsError):
        write_example(tmp_path / "p")


def test_cli_use_case(tmp_path):
    # `kinopt` and `kinopt-local` as the console scripts would run them (the clone is not installed in the env)
    prelude = (f'kinopt() {{ "{sys.executable}" -m kinopt "$@"; }}\n'
               f'kinopt-local() {{ "{sys.executable}" -m kinopt.local "$@"; }}\nset -e\n')
    script = prelude + (EXAMPLES / "cli_example.sh").read_text()
    r = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=_env(), capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = tmp_path / "my-project" / "results"
    assert check_bundle(res / "results.kinopt.zip").ok
    assert (res / "readout" / "knockouts.csv").exists() and (res / "curve_similarity.csv").exists()


def test_library_use_case(tmp_path):
    r = subprocess.run([sys.executable, str(EXAMPLES / "library_example.py")], cwd=tmp_path, env=_env(),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "bundle ok: True" in r.stdout


def test_script_use_case(tmp_path):
    r = subprocess.run([sys.executable, str(EXAMPLES / "run_kinopt.py"), "--out", "out"], cwd=tmp_path, env=_env(),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "(valid)" in r.stdout
    alpha = pd.read_excel(tmp_path / "out" / "kinopt_results.xlsx", sheet_name="Alpha Values")
    assert alpha.groupby(["Gene", "Psite"])["Alpha"].sum().sub(1).abs().max() < 1e-9
