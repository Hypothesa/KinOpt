"""A study layer from a ptmcurve bundle (raw observations, PhosKinTime 0.7.2's read_ptmcurve rules): invented data."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kinopt import api
from kinopt.inputs import read_study
from kinopt.inputs.ids import InputError

STUDY = Path(__file__).parent / "data" / "ecosystem_study_2"
FAST = dict(plots=False, fit_analysis=False, report=False, n_jobs=1, quiet=True)
TIMES = [0, 5, 10, 20, 30, 60, 90, 120, 240]


def _bundle_study(root: Path, value_type="linear_fc", values=None, extra_meta=None, contrasts=None) -> Path:
    """The study with its phospho sheet moved into a format 3 ptmcurve bundle (``ptmcurve/phospho``)."""
    shutil.copytree(STUDY, root)
    sheets = pd.read_excel(root / "data.xlsx", sheet_name=None)
    phospho = sheets.pop("phospho")
    ids = read_study(STUDY).ids.set_index("input")["id"]
    rows, sids = [], {}
    for _, r in phospho.iterrows():
        cid = ids[" ".join(str(x) for x in (r.protein, r.gene, r.residue, r.position, r.ptm))]
        sid = sids.setdefault(cid, f"S{len(sids)}")  # one site_id per entity, its replicates as rows
        for t in TIMES:
            v = r[str(t)] if values is None else values(r[str(t)])
            rows.append({"site_id": sid, "condition": "", "replicate": r.replicate, "time": float(t), "value": v,
                         "sigma": "", "used": "true", "tech_replicate": "", "ptm_id": cid, "protein": r.protein,
                         "gene": r.gene, "residue": r.residue, "position": r.position, "ptm": r.ptm})
    bundle = root / "ptmcurve" / "phospho"
    bundle.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(bundle / "observations.csv", index=False)
    meta = {"package": "ptmcurve", "version": "0.5.0", "format_version": 3,
            "dataset": {"dataset_id": "invented", "time_unit": "min", "value_type": value_type}, **(extra_meta or {})}
    (bundle / "metadata.json").write_text(json.dumps(meta))
    if contrasts is not None:
        contrasts(bundle, rows)
    sheets["meta"] = sheets["meta"][sheets["meta"]["sheet"] != "phospho"]
    with pd.ExcelWriter(root / "data.xlsx") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
    mech = root / "mechanism.toml"
    text = mech.read_text()
    old = 'layer = "phospho"\nsheet = "phospho"'
    assert old in text
    mech.write_text(text.replace(old, 'layer = "phospho"\nbundle = "ptmcurve/phospho"'))
    # `phoskintime study map` lists the entities of the xlsx sheets only, so the sites leave ids_input.csv and ids.csv
    keys = pd.read_csv(root / "ids_input.csv", dtype=str, keep_default_na=False)
    mapped = pd.read_csv(root / "ids.csv", dtype=str, keep_default_na=False)
    keep = (keys["residue"] == "").to_numpy()
    keys[keep].to_csv(root / "ids_input.csv", index=False)
    mapped = mapped[keep].assign(input_row=[str(i) for i in range(1, int(keep.sum()) + 1)])
    mapped.to_csv(root / "ids.csv", index=False)
    return root


def test_one_series_as_a_sheet_and_as_a_bundle_gives_the_same_input(tmp_path):
    sheet, bundle = read_study(STUDY), read_study(_bundle_study(tmp_path / "b"))
    pd.testing.assert_frame_equal(sheet.input1, bundle.input1)
    same = ["entity", "id", "accession", "residue", "position", "ptm", "status"]
    pd.testing.assert_frame_equal(sheet.ids[same], bundle.ids[same])
    layer = bundle.record["layers"]["phospho"]
    assert layer["sheet"] is None and layer["bundle"]["bundle"] == "ptmcurve/phospho"
    assert layer["bundle"]["curves_read"] is False and layer["bundle"]["ids_from"] == "ptm_id"
    assert {"ptmcurve/phospho/observations.csv", "ptmcurve/phospho/metadata.json"} <= set(bundle.record["files_sha256"])
    assert layer["times_min"] == sheet.record["layers"]["phospho"]["times_min"]


def test_one_series_as_a_sheet_and_as_a_bundle_gives_the_same_fit(tmp_path):
    shutil.copytree(STUDY, tmp_path / "a")
    a = api.read_results(api.run_study(tmp_path / "a", **FAST).results_dir)
    b = api.read_results(api.run_study(_bundle_study(tmp_path / "b"), **FAST).results_dir)
    for sheet, value in (("Alpha Values", "Alpha"), ("Beta Values", "Beta")):
        np.testing.assert_array_equal(a.sheets[sheet][value].to_numpy(), b.sheets[sheet][value].to_numpy())
    assert a.best_objective == b.best_objective
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a" / "results_kinopt" / "study" / "input1.csv"),
                                  pd.read_csv(tmp_path / "b" / "results_kinopt" / "study" / "input1.csv"))


def test_raw_intensities_are_divided_by_the_bundles_reference_time(tmp_path):
    def contrasts(bundle, rows):
        pd.DataFrame([{"site_id": r["site_id"], "condition": "", "time": r["time"], "ref_time": 0.0} for r in rows]
                     ).to_csv(bundle / "contrasts.csv", index=False)
    bundle = read_study(_bundle_study(tmp_path / "b", "log2_intensity", values=lambda v: 10 + np.log2(v),
                                      contrasts=contrasts))
    sheet = read_study(STUDY)
    cols = sheet.input1.columns[1:]
    np.testing.assert_allclose(bundle.input1[cols].to_numpy(), sheet.input1[cols].to_numpy(), rtol=1e-12)
    layer = bundle.record["layers"]["phospho"]
    assert layer["baseline"] == 0.0 and layer["bundle"]["reference_time_from"] == "contrasts.csv"


def test_the_smooth_curves_are_never_read(tmp_path):
    root = _bundle_study(tmp_path / "b")
    pd.DataFrame({"site_id": ["S0"], "time": [0.0], "mean": [99.0]}).to_csv(root / "ptmcurve/phospho/curves.csv", index=False)
    pd.testing.assert_frame_equal(read_study(root).input1, read_study(STUDY).input1)


def test_a_layer_with_a_sheet_and_a_bundle_is_refused(tmp_path):
    root = _bundle_study(tmp_path / "b")
    mech = root / "mechanism.toml"
    mech.write_text(mech.read_text().replace('bundle = "ptmcurve/phospho"', 'bundle = "ptmcurve/phospho"\nsheet = "phospho"'))
    with pytest.raises(InputError, match="sheet and bundle; a layer has one source"):
        read_study(root)


def test_a_bundle_and_a_sheet_named_as_the_layer_are_refused(tmp_path):
    root = _bundle_study(tmp_path / "b")
    sheets = pd.read_excel(STUDY / "data.xlsx", sheet_name=None)
    with pd.ExcelWriter(root / "data.xlsx") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name, index=False)
    with pytest.raises(InputError, match="one source per layer"):
        read_study(root)


def test_different_reference_times_per_series_are_refused(tmp_path):
    def contrasts(bundle, rows):
        pd.DataFrame([{"site_id": r["site_id"], "condition": "", "time": r["time"],
                       "ref_time": 0.0 if r["site_id"] == "S0" else 5.0} for r in rows]).to_csv(bundle / "contrasts.csv",
                                                                                                index=False)
    with pytest.raises(InputError, match="different reference times"):
        read_study(_bundle_study(tmp_path / "b", contrasts=contrasts))


def test_an_unknown_bundle_format_is_refused(tmp_path):
    root = _bundle_study(tmp_path / "b")
    meta = json.loads((root / "ptmcurve/phospho/metadata.json").read_text())
    (root / "ptmcurve/phospho/metadata.json").write_text(json.dumps({**meta, "format_version": 9}))
    with pytest.raises(InputError, match="format_version 9"):
        read_study(root)


def test_rows_without_a_ptm_id_are_left_out_and_listed(tmp_path):
    root = _bundle_study(tmp_path / "b", extra_meta={"identifiers": {"unresolved": {"residue_mismatch": 1}}})
    obs = pd.read_csv(root / "ptmcurve/phospho/observations.csv", dtype=str, keep_default_na=False)
    obs.loc[obs["site_id"] == "S0", "ptm_id"] = ""
    obs.to_csv(root / "ptmcurve/phospho/observations.csv", index=False)
    study = read_study(root)
    record = study.record["layers"]["phospho"]["bundle"]
    assert record["site_ids_without_id"] == ["S0"] and record["rows_without_id"] == 2 * len(TIMES)
    assert "Z9ZZE2-S-12-phospho" not in set(study.input1["entity"])
    assert len(study.input1) == len(read_study(STUDY).input1) - 1
