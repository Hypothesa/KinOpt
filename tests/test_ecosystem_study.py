"""KinOpt on the study shared with TFOpt (tests/data/ecosystem_study; invented, built in TFOpt's repository)."""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from kinopt.bundle import check_bundle
from kinopt.inputs import read_study

STUDY = Path(__file__).parent / "data" / "ecosystem_study"
KINASE, SITES = "Q9ZZA1", ["Q9ZZB2-S-8-phospho", "Q9ZZB2-T-13-phospho"]


def test_the_plain_command_runs_with_every_plot_and_records_the_network(tmp_path):
    """All weights are 1 here (one kinase, one series), which crashed the t-SNE plot of 0.11."""
    study = shutil.copytree(STUDY, tmp_path / "study")
    done = subprocess.run([sys.executable, "-m", "kinopt", "run", str(study)], cwd=tmp_path, capture_output=True, text=True,
                          env={**__import__("os").environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(STUDY.parents[2])})
    assert done.returncode == 0, done.stderr[-2000:]
    bundle = study / "results_kinopt" / "results_kinopt.kinopt.zip"
    assert check_bundle(bundle).ok
    with zipfile.ZipFile(bundle) as z:
        manifest = json.loads(z.read(next(n for n in z.namelist() if n.count("/") == 1 and n.endswith("/manifest.json"))))
    network = manifest["network_provenance"]
    assert network["edges_file"] == "edges.parquet"  # the folder has a csv too
    assert network["edges_sha256"] == hashlib.sha256((STUDY / "network" / "edges.parquet").read_bytes()).hexdigest()
    assert manifest["starts"]["count"] == 3  # from the study's kinopt.toml
    metadata = pd.read_excel(study / "results_kinopt" / "kinopt_results.xlsx", sheet_name="Metadata").set_index("key")["value"]
    assert metadata["network_edges_sha256"] == network["edges_sha256"] and metadata["network_edges_file"] == "edges.parquet"


def test_the_series_are_those_of_the_sheets():
    series = read_study(STUDY).input1.set_index("entity")
    assert KINASE in series.index and set(SITES) <= set(series.index)
    raw = pd.read_excel(STUDY / "data.xlsx", sheet_name="phospho")
    times = [c for c in raw.columns if str(c).replace(".", "", 1).isdigit()]
    fold = raw[times].div(raw[times[0]], axis=0).groupby(raw["residue"].astype(str) + raw["position"].astype(str)).mean()
    for site in SITES:
        _, residue, position, _ = site.split("-")
        np.testing.assert_allclose(series.loc[site].to_numpy(float), fold.loc[residue + position].to_numpy(float), rtol=1e-12)
