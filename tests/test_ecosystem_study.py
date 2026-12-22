"""KinOpt on the study shared with TFOpt (tests/data/ecosystem_study; invented, built in TFOpt's repository)."""
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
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


def test_the_second_study_reports_every_kind_of_kinase(tmp_path):
    """Shared sites; kinases with every kind of data, and two without, of which one has a declared drive."""
    from kinopt import api
    study = shutil.copytree(STUDY.with_name("ecosystem_study_2"), tmp_path / "study")
    result = api.run_study(study, plots=False, fit_analysis=False, report=False, n_jobs=1)
    assert check_bundle(result.bundle).ok
    data = json.loads((result.results_dir / "run_config.json").read_text())["kinase_data"]
    k = dict(zip(range(1, 6), ["Z9ZZE2", "Z9ZZE3", "Z9ZZE5", "Z9ZZF2", "Z9ZZF4"]))
    a, b = "Z9ZZG1", "Z9ZZG4"
    assert {x["kinase"]: x["data"] for x in data["kinases_with_data"]} == {k[1]: "both", k[2]: "protein", k[3]: "phosphosites"}
    assert {x["kinase"]: x["lost_sites"] for x in data["kinases_without_data"]} == {
        k[4]: [f"{a}-S-30-phospho", f"{b}-S-15-phospho"]}
    drive, = data["declared_drives"]
    assert (drive["kinase"], drive["kind"], drive["scale_factor"]) == (k[5], "expr", 1.0)
    times = json.loads((result.results_dir / "run_config.json").read_text())["config"]["time_points"]
    curve = 1 + 0.9 * np.array(times) / 90 * np.exp(1 - np.array(times) / 90)
    np.testing.assert_allclose(drive["values"], curve, rtol=1e-12)
    assert {x["site_id"]: x["remaining_kinases"] for x in data["conditional_sites"]} == {
        f"{a}-S-30-phospho": [k[2]]}
    assert data["sites_without_kinase"] == [f"{b}-S-15-phospho"]
    weights = pd.read_excel(result.workbook, sheet_name="Alpha Values").set_index(["Site ID", "Kinase"])
    assert set(weights.index[weights["Conditional"]].get_level_values(0)) == {f"{a}-S-30-phospho"}
    # The shares behind the invented curves, on the sites whose kinases all have a series.
    true = {f"{a}-S-10-phospho": {1: 0.7, 2: 0.3}, f"{a}-T-20-phospho": {1: 0.4, 3: 0.6},
            f"{b}-S-35-phospho": {1: 0.5, 2: 0.2, 3: 0.3}, f"{a}-Y-40-phospho": {1: 0.4, 2: 0.2, 5: 0.4},
            f"{b}-T-25-phospho": {5: 1.0}}
    for site, shares in true.items():
        for i, share in shares.items():
            assert weights.loc[(site, k[i]), "Alpha"] == pytest.approx(share, abs=0.01), (site, i)
