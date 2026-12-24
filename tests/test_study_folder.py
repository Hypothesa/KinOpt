"""``kinopt run STUDY``: a PhosKinTime study folder as the single input, on invented data only."""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from kinopt import api
from kinopt.bundle import check_bundle
from kinopt.cli import main
from kinopt.examples import ACCESSIONS, write_network
from kinopt.inputs import InputError, read_study

FAST = dict(plots=False, fit_analysis=False, report=False, n_jobs=1, n_starts=2)
TIMES = [0, 0.5, 4, 24]
PROTEINS = ["ZK", "AK", "MK"]
SITES = [("SUB1", "S", 10), ("SUB2", "S", 20), ("SUB3", "T", 30)]
EDGES = [("SUB1", "S_10", "ZK,AK"), ("SUB2", "S_20", "MK"), ("SUB3", "T_30", "AK,MK,ZK")]
MECHANISM = '''[[observables]]
layer = "mrna"
sheet = "mrna"
[[observables]]
layer = "protein"
sheet = "prot"
[[observables]]
layer = "phospho"
sheet = "ptm"
where = { ptm = "phospho" }
'''


def tables(reps=("a", "b"), seed=3):
    """Invented protein and site sheets (linear fold changes)."""
    rng = np.random.default_rng(seed)
    prot = pd.DataFrame([{"protein": ACCESSIONS[g], "gene": g, "replicate": r, **dict(zip(TIMES, rng.uniform(0.5, 2, 4)))}
                         for g in PROTEINS for r in reps])
    ptm = pd.DataFrame([{"protein": ACCESSIONS[g], "gene": g, "residue": aa, "position": pos, "ptm": "phospho",
                         "replicate": r, **dict(zip(TIMES, rng.uniform(0.5, 2, 4)))} for g, aa, pos in SITES for r in reps])
    return prot, ptm


def write_study(root, prot=None, ptm=None, meta=None, study="", mechanism=MECHANISM, extra=None, names=("prot", "ptm")):
    """Write a study folder; returns it."""
    base = tables()
    prot, ptm = base[0] if prot is None else prot, base[1] if ptm is None else ptm
    root.mkdir()
    (root / "config.toml").write_text(f'[study]\nname = "invented"\n{study}\n[networkmodel]\nn_starts = 7\n')
    if mechanism:
        (root / "mechanism.toml").write_text(mechanism)
    if meta is None:
        meta = [(n, "h", "linear_fc", None) for n in names]
    with pd.ExcelWriter(root / "data.xlsx") as xw:
        prot.to_excel(xw, sheet_name=names[0], index=False)
        ptm.to_excel(xw, sheet_name=names[1], index=False)
        pd.DataFrame(meta, columns=["sheet", "time_unit", "value_type", "baseline"]).to_excel(xw, sheet_name="meta", index=False)
        for name, df in (extra or {}).items():
            df.to_excel(xw, sheet_name=name, index=False)
    write_network(root / "network", EDGES, phosphatase_sites=[("SUB1", "S_10")])
    return root


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*")
            if p.is_file() and "results" not in p.relative_to(root).parts[0]}


def write_ids(root, rows):
    """phoskintime study map's two files; rows: (protein, gene, residue, position, ptm, id, status, reason)."""
    keys = pd.DataFrame([r[:5] for r in rows], columns=["protein", "gene", "residue", "position", "ptm"])
    keys.to_csv(root / "ids_input.csv", index=False)
    out = keys.drop(columns="protein").assign(
        input_row=range(1, len(rows) + 1), input=[r[0] for r in rows], id=[r[5] for r in rows],
        accession=[r[5].split("-")[0] for r in rows], status=[r[6] for r in rows], reason=[r[7] for r in rows])
    out[["input_row", "input", "id", "accession", "gene", "residue", "position", "ptm", "status", "reason"]].to_csv(
        root / "ids.csv", index=False)


# ------------------------------------------------------------------------------------------------ running

def test_a_study_runs_like_the_same_data_in_separate_files_and_is_only_read(tmp_path):
    root = write_study(tmp_path / "s")
    before = hashes(root)
    result = api.run_study(root, quiet=True, **FAST)
    assert hashes(root) == before and result.results_dir == root / "results_kinopt"

    # the same data by hand: replicate means, hours
    prot, ptm = tables()
    both = pd.concat([prot.assign(entity=prot["protein"]),
                      ptm.assign(entity=[f"{p}-{r}-{n}-phospho" for p, r, n in zip(ptm["protein"], ptm["residue"], ptm["position"])])])
    input1 = both.groupby("entity", sort=False)[TIMES].mean().reset_index()
    input1.columns = [str(c) for c in input1.columns]
    split = [e.split("-") + [""] * 3 for e in input1["entity"]]
    ids = pd.DataFrame({"entity": input1["entity"], "id": input1["entity"], "accession": [s[0] for s in split], "gene": "",
                        "status": "ok", "reason": ""})
    input1.to_csv(tmp_path / "input1.csv", index=False)
    ids.to_csv(tmp_path / "ids.csv", index=False)
    separate = api.run(api.RunConfig(input1=tmp_path / "input1.csv", ids=tmp_path / "ids.csv", network=root / "network",
                                     time_unit="h", value_type="linear_fc", results_dir=tmp_path / "r", **FAST), quiet=True)
    assert result.best_objective == pytest.approx(separate.best_objective, rel=1e-9)
    assert result.config.time_points == [0, 30, 240, 1440]

    rec = json.loads((result.results_dir / "run_config.json").read_text())["study"]
    assert rec["name"] == "invented" and rec["layers"]["protein"]["replicates"] == ["a", "b"]
    assert rec["layers"]["phospho"]["time_unit"] == "h" and rec["files_sha256"]["data.xlsx"] == before["data.xlsx"]
    assert check_bundle(result.bundle).ok


def test_command_line(tmp_path, capsys):
    root = write_study(tmp_path / "s")
    assert main(["validate", str(root)]) == 0
    assert not (root / "results_kinopt").exists() and "study readable" in capsys.readouterr().out
    flags = ["--n-starts", "1", "--n-jobs", "1", "--no-plots", "--no-fit-analysis", "--no-report"]
    assert main(["run", str(root), "--results-dir", str(tmp_path / "out"), *flags]) == 0
    assert (tmp_path / "out" / "out.kinopt.zip").is_file() and not (root / "results_kinopt").exists()
    assert main(["run", str(root), "--time-unit", "h"]) == 1 and "--time-unit" in capsys.readouterr().err
    assert main(["run", "--condition", "x"]) == 1
    assert main(["validate", str(tmp_path)]) == 1


def test_fit_settings_come_from_a_kinopt_config_not_from_the_study(tmp_path):
    root = write_study(tmp_path / "s")
    cfg = tmp_path / "kinopt.toml"
    cfg.write_text('[kinopt]\ninput1 = "none.csv"\nn_starts = 3\nestimate_missing_kinases = false\n')
    assert api._study_settings(root, None, {}) == ({}, None)  # the study's [networkmodel] n_starts is PhosKinTime's
    settings, _ = api._study_settings(root, cfg, {"n_starts": 1})
    assert settings["n_starts"] == 1 and settings["kinase_data_fallback"] == "drop_sites"
    assert not {"input1", "ids", "network", "results_dir"} & set(settings)
    with pytest.raises(TypeError, match="value_type"):
        api.run_study(root, value_type="log2_fc")
    # the study's own kinopt.toml is read without being named; --config replaces it
    own = root / "kinopt.toml"
    own.write_text('[kinopt]\nn_starts = 5\nloss_type = "base"\n')
    settings, source = api._study_settings(root, None, {})
    assert (settings["n_starts"], settings["loss_type"], source) == (5, "base", own)
    own.write_text('[kinopt]\nloss_type = "base"\n')
    settings, _ = api._study_settings(root, None, {})
    assert (settings["n_starts"], settings["jitter_scale"]) == (64, 0.10)  # RunConfig's defaults
    settings, source = api._study_settings(root, cfg, {})
    assert (settings["n_starts"], settings["loss_type"], source) == (3, "weighted", cfg)
    assert "kinopt.toml" in read_study(root).record["files_sha256"]
    for text, message in (('[kinopt]\nnetwork = "x"\n', "network cannot be set"), ('[kinopt]\nn_start = 2\n', "n_start cannot"),
                          ('[paths]\ndata_dir = "x"\n', "one table"), ("n_starts = 2\n", "one table")):
        own.write_text(text)
        with pytest.raises(InputError, match=message):
            api._study_settings(root, None, {})


# ------------------------------------------------------------------------------------------------ times and values

def test_different_times_in_the_two_sheets_stop_the_run(tmp_path):
    prot, ptm = tables()
    root = write_study(tmp_path / "s", prot=prot.drop(columns=[4]))
    with pytest.raises(InputError, match=r"the times differ: sheet 'prot' has 0, 30, 1440 min and sheet 'ptm' has 0, 30, 240"):
        read_study(root)
    assert api.validate_study(root).ok is False


def test_same_times_in_different_units_are_the_same_times(tmp_path):
    prot, ptm = tables()
    root = write_study(tmp_path / "s", prot=prot.rename(columns={t: t * 60 for t in TIMES}),
                       meta=[("prot", "min", "linear_fc", None), ("ptm", "h", "linear_fc", None)])
    assert list(read_study(root).input1.columns) == ["entity", "0", "30", "240", "1440"]


@pytest.mark.parametrize("value_type, baseline, change", [
    ("log2_fc", None, np.log2), ("log2_fc", 0, np.log2), ("intensity", 0, lambda x: 50 * x),
    ("log2_intensity", "first", lambda x: np.log2(50 * x))])
def test_values_are_converted_per_replicate_before_the_mean(tmp_path, value_type, baseline, change):
    prot, _ = tables()
    raw = prot.copy()
    raw[TIMES] = change(prot[TIMES].astype(float))
    root = write_study(tmp_path / "s", prot=raw, meta=[("prot", "h", value_type, baseline), ("ptm", "h", "linear_fc", None)])
    expected = prot[TIMES].astype(float)
    if "intensity" in value_type:
        expected = expected.div(expected[0], axis=0)
    expected = expected.groupby(prot["protein"], sort=False).mean()
    got = read_study(root).input1.iloc[:3, 1:].to_numpy(float)
    np.testing.assert_allclose(got, expected.to_numpy(), rtol=1e-12)


def test_declarations_are_needed_and_must_agree(tmp_path):
    with pytest.raises(InputError, match="no time_unit declared"):
        read_study(write_study(tmp_path / "a", meta=[("prot", None, "linear_fc", None), ("ptm", "h", "linear_fc", None)]))
    source = '[study.sources.prot]\ntime_unit = "{}"\nvalue_type = "linear_fc"\n'
    ok = write_study(tmp_path / "b", meta=[("ptm", "h", "linear_fc", None)], study=source.format("hours"))
    assert read_study(ok).record["layers"]["protein"]["time_unit"] == "h"
    with pytest.raises(InputError, match="'h' in the meta sheet and 'min'"):
        read_study(write_study(tmp_path / "c", study=source.format("min")))
    with pytest.raises(InputError, match="needs a baseline"):
        read_study(write_study(tmp_path / "d", meta=[("prot", "h", "intensity", None), ("ptm", "h", "linear_fc", None)]))


def test_series_without_a_baseline_value_are_listed(tmp_path):
    prot, _ = tables()
    prot.loc[prot["gene"] == "ZK", 0] = 0.0
    root = write_study(tmp_path / "s", prot=prot, meta=[("prot", "h", "intensity", 0), ("ptm", "h", "linear_fc", None)])
    zk = ACCESSIONS["ZK"]
    assert read_study(root).record["layers"]["protein"]["series_without_baseline"] == [f"{zk} a", f"{zk} b"]
    report = api.validate_study(root)
    assert "study series without a baseline value" in set(report.checks.loc[report.checks["status"] == "warning", "check"])


def test_replicates_and_states_are_not_mixed_silently(tmp_path):
    prot, ptm = tables()
    with pytest.raises(InputError, match="give a replicate column"):
        read_study(write_study(tmp_path / "a", prot=prot.drop(columns="replicate")))
    half = prot.copy()
    half.loc[half.index[::2], "replicate"] = None
    with pytest.raises(InputError, match="some do not"):
        read_study(write_study(tmp_path / "b", prot=half))
    with pytest.raises(InputError, match="several states"):
        read_study(write_study(tmp_path / "c", prot=prot.assign(state=["x", "y"] * 3)))


def test_a_missing_value_in_every_replicate_stops_the_run(tmp_path):
    prot, _ = tables()
    one = prot.copy()
    one.loc[0, 4] = np.nan  # the other replicate has a value
    assert read_study(write_study(tmp_path / "a", prot=one)).input1.notna().all(axis=None)
    prot.loc[prot["gene"] == "ZK", 4] = np.nan
    root = write_study(tmp_path / "b", prot=prot)
    assert "missing or non-numeric" in api.validate_study(root).errors["detail"].iloc[0]
    with pytest.raises(InputError, match="missing or non-numeric"):
        api.run_study(root, quiet=True, **FAST)


def test_positional_repeated_and_unknown_columns_are_refused(tmp_path):
    prot, _ = tables()
    with pytest.raises(InputError, match="convert-times"):
        read_study(write_study(tmp_path / "a", prot=prot.rename(columns={t: f"x{i}" for i, t in enumerate(TIMES, 1)})))
    with pytest.raises(InputError, match="'4' twice"):
        read_study(write_study(tmp_path / "b", prot=pd.concat([prot, prot[[4]]], axis=1)))
    with pytest.raises(InputError, match="neither id columns nor times"):
        read_study(write_study(tmp_path / "c", prot=prot.assign(note="n")))


# ------------------------------------------------------------------------------------------------ conditions, layers, network

def test_several_conditions_need_a_choice(tmp_path):
    prot, ptm = tables()
    two = [pd.concat([d.assign(condition="ctrl"), d.assign(condition="drug", **{"4": None}).drop(columns="4")]) for d in (prot, ptm)]
    for d in two:
        d.loc[d["condition"] == "drug", TIMES] *= 2
    root = write_study(tmp_path / "s", *two)
    with pytest.raises(InputError, match=r"several conditions \(ctrl, drug\).*--condition"):
        read_study(root)
    ctrl, drug = (read_study(root, c) for c in ("ctrl", "drug"))
    np.testing.assert_allclose(drug.input1.iloc[:, 1:], 2 * ctrl.input1.iloc[:, 1:])
    assert drug.record["condition"] == "drug" and drug.record["conditions"] == ["ctrl", "drug"]
    with pytest.raises(InputError, match="no rows of the condition 'other'"):
        read_study(root, "other")


def test_sheets_named_as_the_layers_need_no_mechanism(tmp_path):
    root = write_study(tmp_path / "a", mechanism=None, names=("protein", "phospho"))
    assert len(read_study(root).input1) == 6
    with pytest.raises(InputError, match="no phospho sheet"):
        read_study(write_study(tmp_path / "b", mechanism=None))
    # a layer may come from a ptmcurve bundle (tests/test_study_ptmcurve_bundle.py); this one names none that exists
    with pytest.raises(InputError, match=r"bundle = 'ptmcurve/x': .* not found"):
        read_study(write_study(tmp_path / "c", mechanism=MECHANISM.replace('sheet = "ptm"', 'bundle = "ptmcurve/x"')))


def test_the_network_is_needed_and_a_reference_is_never_built(tmp_path):
    with pytest.raises(InputError, match="no network"):
        read_study(write_study(tmp_path / "a", study='network = "none"'))
    with pytest.raises(InputError, match="outside the study folder"):
        read_study(write_study(tmp_path / "b", study='network = "../a/network"'))
    marker = tmp_path / "ran"
    root = write_study(tmp_path / "c", study=f'network_storage = "reference"\nnetwork_build = "touch {marker}"')
    edges = root / "network" / "edges.parquet"
    ref = {"format": "phoskintime-network-reference/1", "files_sha256": {"edges.parquet": hashlib.sha256(edges.read_bytes()).hexdigest()}}
    (root / "network" / "network_reference.json").write_text(json.dumps(ref))
    result = api.run_study(root, quiet=True, **FAST)
    folder = tmp_path / "bundle"
    shutil.unpack_archive(result.bundle, folder)
    names = {p.name for p in folder.rglob("*")}
    assert not {"edges.parquet", "nodes.parquet", "excluded_edges.parquet"} & names and check_bundle(result.bundle).ok
    ref["files_sha256"]["edges.parquet"] = "0" * 64
    (root / "network" / "network_reference.json").write_text(json.dumps(ref))
    with pytest.raises(InputError, match="differ from network_reference.json"):
        read_study(root)
    edges.unlink()
    with pytest.raises(InputError, match="touch .*never runs"):
        read_study(root)
    assert not marker.exists()


# ------------------------------------------------------------------------------------------------ ids

def test_ids_come_from_ptm_id_then_the_table_then_the_accession(tmp_path):
    prot, ptm = tables(reps=("a",))
    genes = prot.assign(protein="")  # symbols only
    with pytest.raises(InputError, match="phoskintime study map"):
        read_study(write_study(tmp_path / "a", prot=genes))
    root = write_study(tmp_path / "b", prot=genes, ptm=ptm.assign(ptm_id=[f"{ACCESSIONS[g]}-{r}-{n}-phospho" for g, r, n in SITES]))
    write_ids(root, [("", "AK", "", "", "", ACCESSIONS["AK"], "ok", ""), ("", "MK", "", "", "", "", "ambiguous_gene", "two genes"),
                     ("", "ZK", "", "", "", ACCESSIONS["ZK"], "ok", "")])
    study = read_study(root)
    assert list(study.input1["entity"]) == [ACCESSIONS["ZK"], ACCESSIONS["AK"], "MK"] + [
        f"{ACCESSIONS[g]}-{r}-{n}-phospho" for g, r, n in SITES]
    unresolved = api.validate_study(root).checks.set_index("check").loc["unresolved input1 rows"]
    assert unresolved["count"] == 1 and "MK (ambiguous_gene)" in unresolved["detail"]
    write_ids(root, [("", "AK", "", "", "", ACCESSIONS["AK"], "ok", "")])
    with pytest.raises(InputError, match=r"ids_input.csv does not list the data's entities \(2 new, 0 gone, e.g. "
                                         r"\('', 'MK', '', '', ''\)\); run phoskintime study map"):
        read_study(root)
    names = [("", g, "", "", "", ACCESSIONS[g], "ok", "") for g in ("AK", "MK", "ZK")]
    write_ids(root, [*names, ("", "RNAONLY", "", "", "", "", "unknown", "x")])  # may belong to the mRNA sheet
    assert len(read_study(root).input1) == 6
    write_ids(root, [*names, ("", "OLD", "S", "5", "phospho", "", "unknown", "x")])
    with pytest.raises(InputError, match=r"0 new, 1 gone"):
        read_study(root)
    (root / "ids.csv").unlink()
    with pytest.raises(InputError, match="go together"):
        read_study(root)


def test_ptm_id_rows_of_one_gene_stay_apart_and_must_agree(tmp_path):
    _, ptm = tables(reps=("a",))
    only = ptm.assign(ptm_id=[f"{ACCESSIONS[g]}-{r}-{n}-phospho" for g, r, n in SITES], gene="SAME").drop(
        columns=["protein", "residue", "position", "ptm"])
    mech = MECHANISM.replace('where = { ptm = "phospho" }\n', "")
    assert len(read_study(write_study(tmp_path / "a", ptm=only, mechanism=mech)).input1) == 6
    wrong = ptm.assign(ptm_id=f"{ACCESSIONS['SUB1']}-S-11-phospho")
    with pytest.raises(InputError, match="disagree"):
        read_study(write_study(tmp_path / "b", ptm=wrong))


def test_two_entities_with_one_id_and_isoform_sites(tmp_path):
    prot, ptm = tables(reps=("a",))
    ak = ACCESSIONS["AK"]
    root = write_study(tmp_path / "a", prot=prot.assign(protein=""))
    rows = [("", g, "", "", "", ak, "ok", "") for g in ("AK", "MK", "ZK")]
    rows += [(ACCESSIONS[g], g, r, str(n), "phospho", f"{ACCESSIONS[g]}-{r}-{n}-phospho", "ok", "") for g, r, n in SITES]
    write_ids(root, rows)
    with pytest.raises(InputError, match="are the same entity"):
        read_study(root)
    ptm.loc[0, "protein"] += "-2"
    study = read_study(write_study(tmp_path / "b", ptm=ptm))
    assert list(study.ids.loc[study.ids["status"] != "ok", "status"]) == ["isoform"]
