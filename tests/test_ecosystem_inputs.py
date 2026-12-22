"""Canonical ids, ptmweave networks, the legacy converter and the opt-in ptmlink prior, on invented data only."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kinopt import api
from kinopt.bundle import check_bundle
from kinopt.examples import ACCESSIONS, example_tables, ids_table, write_example, write_network
from kinopt.inputs import InputError, prepare_inputs, read_alpha_prior, read_ids, read_network, site_id
from kinopt.inputs.legacy import convert_input2, write_entities

#: ptmweave's invented tests/fixtures/example_network, copied unchanged.
NETWORK = Path(__file__).parent / "data" / "example_network"
FAST = dict(plots=False, fit_analysis=False, report=False, n_jobs=1)


def _ids(rows, key="site"):
    """ptmweave map --key output for (key, id, gene, status, reason) rows."""
    out = []
    for i, (name, cid, gene, status, reason) in enumerate(rows, 1):
        acc, residue, pos, ptm = (cid.split("-") + ["", "", ""])[:4] if cid else ("",) * 4
        out.append({key: name, "input_row": i, "input": name, "id": cid, "accession": acc, "gene": gene, "residue": residue,
                    "position": pos, "ptm": ptm, "status": status, "reason": reason})
    return pd.DataFrame(out)


@pytest.fixture()
def example(tmp_path):
    """Invented series for ptmweave's example network, with one row that has no canonical id."""
    ids = _ids([("KINA", "Q9ZZA1", "KINA", "ok", ""), ("SUBB_S8", "Q9ZZB2-S-8-phospho", "SUBB", "ok", ""),
                ("SUBB_T13", "Q9ZZB2-T-13-phospho", "SUBB", "ok", ""), ("KINA_S3", "Q9ZZA1-S-3-phospho", "KINA", "ok", ""),
                ("NOPE1", "", "", "unknown", "not found in the mapping table")])
    values = np.random.default_rng(1).uniform(0.5, 2.0, (5, 5))
    input1 = pd.DataFrame(values, columns=["0", "0.5", "1", "4", "24"])
    input1.insert(0, "site", ids["site"])
    ids.to_csv(tmp_path / "ids.csv", index=False)
    input1.to_csv(tmp_path / "input1.csv", index=False)
    return dict(input1=tmp_path / "input1.csv", network=NETWORK, ids=tmp_path / "ids.csv", time_unit="h",
                value_type="linear_fc")


# ------------------------------------------------------------------------------------------------ ids

def test_ids_statuses_are_known_and_rows_are_not_guessed():
    key, table = read_ids(_ids([("a", "Q9ZZA1", "KINA", "ok", ""), ("b", "", "", "ambiguous_gene", "two genes")]))
    assert key == "site" and table["a"]["id"] == "Q9ZZA1" and table["b"]["id"] is None
    with pytest.raises(InputError, match="unknown status"):
        read_ids(_ids([("a", "Q9ZZA1", "KINA", "maybe", "")]))
    with pytest.raises(InputError, match="key column"):
        read_ids(_ids([("a", "Q9ZZA1", "KINA", "ok", "")]).drop(columns="site"))


def test_rows_missing_from_ids_or_mapped_twice_are_errors(example):
    ids = pd.read_csv(example["ids"], dtype=str)
    ids[ids["site"] != "KINA"].to_csv(example["ids"], index=False)
    with pytest.raises(InputError, match="'KINA'.*ptmweave map"):
        prepare_inputs(**example)
    ids.loc[ids["site"] == "SUBB_T13", ["id", "residue", "position"]] = ["Q9ZZB2-S-8-phospho", "S", "8"]
    ids.to_csv(example["ids"], index=False)
    with pytest.raises(InputError, match="same entity"):
        prepare_inputs(**example)


# -------------------------------------------------------------------------------------------- network

@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_example_network_uses_phosphorylation_edges_only(example, tmp_path, fmt):
    folder = tmp_path / "net"
    shutil.copytree(NETWORK, folder)
    for stem in ("nodes", "edges"):
        (folder / f"{stem}.{'csv' if fmt == 'parquet' else 'parquet'}").unlink()
    p = prepare_inputs(**{**example, "network": folder})
    assert p.interactions["Kinase"].tolist() == [["Q9ZZA1"], ["Q9ZZA1"]]
    assert list(zip(p.interactions["GeneID"], p.interactions["Psite"])) == [("Q9ZZB2", "S_8"), ("Q9ZZB2", "T_13")]
    # the phosphatase edge (sign -1) is reported, not used
    assert p.excluded_edges.to_dict("records") == [{"source_id": "Q9ZZD4", "target_id": "Q9ZZB2-S-8-phospho", "sign": -1,
                                                    "source_db": "omnipath", "reason": "phosphatase"}]
    prov = p.record["network_provenance"]
    manifest = json.loads((NETWORK / "manifest.json").read_text())
    assert prov["input_sha256"] == manifest["input"]["sha256"]
    assert prov["edges_sha256"] == hashlib.sha256((folder / f"edges.{fmt}").read_bytes()).hexdigest()
    assert prov["licences"] == manifest["licences"] and prov["unmapped"] == manifest["unmapped"]
    assert prov["sources"]["omnipath"]["score_kind"] == "count" and prov["score_used_as_weight"] is False
    assert prov["edges_left_out"] == {"not_enzyme_site": 4, "phosphatase": 1}
    assert [u["input"] for u in p.record["identifiers"]["unresolved"]] == ["NOPE1"]


def test_scores_do_not_change_the_model(example, tmp_path):
    folder = tmp_path / "net"
    shutil.copytree(NETWORK, folder)
    edges = pd.read_parquet(folder / "edges.parquet")
    edges["score"] = edges["score"] * 1000 + 5
    edges.to_parquet(folder / "edges.parquet", index=False)
    a, b = prepare_inputs(**example), prepare_inputs(**{**example, "network": folder})
    pd.testing.assert_frame_equal(a.interactions, b.interactions)
    pd.testing.assert_frame_equal(a.series, b.series)


@pytest.mark.parametrize("change, msg", [
    (lambda m: m.update(format="ptmweave-network/2"), "not supported"),
    (lambda m: m["sources"]["omnipath"].pop("score_kind"), "score_kind"),
    (lambda m: m.pop("licences"), "licences"),
    (lambda m: m["counts"].update(edges=6), "manifest says 6"),
    (lambda m: m["input"].pop("sha256"), "input.sha256"),
])
def test_networks_that_break_the_format_are_refused(tmp_path, change, msg):
    folder = tmp_path / "net"
    shutil.copytree(NETWORK, folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    change(manifest)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(InputError, match=msg):
        read_network(folder)


# ------------------------------------------------------------------------------------ run and bundle

def test_run_on_the_example_network(example, tmp_path):
    res = api.run(api.RunConfig(**example, results_dir=tmp_path / "results", n_starts=2, **FAST))
    sheets = pd.read_excel(res.workbook, sheet_name=None)
    alpha, beta = sheets["Alpha Values"], sheets["Beta Values"]
    assert alpha["Gene"].tolist() == ["Q9ZZB2", "Q9ZZB2"] and alpha["Kinase"].tolist() == ["Q9ZZA1", "Q9ZZA1"]
    assert alpha["Site ID"].tolist() == ["Q9ZZB2-S-8-phospho", "Q9ZZB2-T-13-phospho"]
    assert alpha["Gene Symbol"].tolist() == ["SUBB", "SUBB"] and set(beta["Kinase Symbol"]) == {"KINA"}
    assert [str(c) for c in sheets["Observed"].columns[2:7]] == ["0", "30", "60", "240", "1440"]
    meta = dict(zip(sheets["Metadata"]["key"], sheets["Metadata"]["value"]))
    assert meta["input_time_unit"] == "h" and "negative beta is kept" in meta["beta_sign"]

    import zipfile
    zipfile.ZipFile(res.bundle).extractall(tmp_path / "b")
    root = next((tmp_path / "b").iterdir())
    assert check_bundle(res.bundle).ok
    m = json.loads((root / "manifest.json").read_text())
    assert m["network_provenance"]["input_sha256"] == json.loads((NETWORK / "manifest.json").read_text())["input"]["sha256"]
    assert m["network_provenance"]["storage"] == "copy" and m["licences"]["non_commercial"] is True
    assert m["time"]["time_unit"] == "h" and m["time"]["times_min"] == [0, 30, 60, 240, 1440]
    assert m["identifiers"]["unresolved"][0]["input"] == "NOPE1" and m["alpha_prior"] is None
    read_network(root / "provenance" / "network")  # the copy is again a network
    # every start, in the workbook's parameter order; negative weights are kept
    starts = np.load(root / m["starts"]["params"])
    assert starts["params"].shape == (2, len(alpha) + len(beta)) and m["starts"]["count"] == 2
    best = starts["params"][list(starts["start_id"]).index(res.selected_start)]
    np.testing.assert_allclose(best, [*alpha["Alpha"], *beta["Beta"]], rtol=0, atol=1e-12)
    excluded = pd.read_parquet(root / "tables" / "excluded_edges.parquet")
    assert excluded["reason"].tolist() == ["phosphatase"]
    weights = pd.read_parquet(root / "tables" / "edge_weights.parquet")
    assert weights["site_id"].tolist() == alpha["Site ID"].tolist() and set(weights["kinase_id"]) == {"Q9ZZA1"}


def test_a_network_that_may_not_be_redistributed_is_not_copied(example, tmp_path):
    folder = tmp_path / "net"
    shutil.copytree(NETWORK, folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["licences"]["no_redistribution"] = True
    (folder / "manifest.json").write_text(json.dumps(manifest))
    res = api.run(api.RunConfig(**{**example, "network": folder}, results_dir=tmp_path / "results", n_starts=1, **FAST))
    rep = check_bundle(res.bundle)
    assert rep.ok, rep.errors
    import zipfile
    with zipfile.ZipFile(res.bundle) as zf:
        names = [n.split("/", 1)[1] for n in zf.namelist()]
        m = json.loads(zf.read(next(n for n in zf.namelist() if n.endswith("/manifest.json") and n.count("/") == 1)))
    assert "provenance/network/manifest.json" in names
    assert not [n for n in names if n.startswith("provenance/network/edges") or n.endswith("excluded_edges.parquet")]
    assert m["network_provenance"]["storage"] == "reference" and m["licences"]["no_redistribution"]
    assert "no_redistribution" in {w["code"] for w in m["warnings"]}


# --------------------------------------------------------------------------------- legacy converter

def test_convert_input2_gives_the_same_model_as_the_network(tmp_path):
    rows = [("SUB1", "S_10", "{ZK,AK}"), ("SUB2", "S_20", "{MK}"), ("SUB2", "S20/T21", "{MK}"), ("NOGENE", "T_3", "{AK}")]
    pd.DataFrame(rows, columns=["GeneID", "Psite", "Kinase"]).to_csv(tmp_path / "input2.csv", index=False)
    n, left_out = write_entities(tmp_path / "entities.csv", input2=tmp_path / "input2.csv")
    entities = pd.read_csv(tmp_path / "entities.csv", dtype=str, keep_default_na=False)
    assert n == len(entities) == 6 and left_out == ["SUB2|S20/T21"]
    assert set(entities["entity"]) == {"SUB1|S_10", "SUB2|S_20", "NOGENE|T_3", "ZK", "AK", "MK"}
    ids = _ids([(e, "" if g == "NOGENE" else site_id(ACCESSIONS[g], f"{r}_{q}") if r else ACCESSIONS[g], g,
                 "unknown" if g == "NOGENE" else "ok", "no such gene" if g == "NOGENE" else "")
                for e, g, r, q in entities[["entity", "gene", "residue", "position"]].itertuples(index=False)], key="entity")
    ids.to_csv(tmp_path / "ids.csv", index=False)
    out = convert_input2(tmp_path / "input2.csv", tmp_path / "ids.csv", tmp_path / "network", "curated")
    net = read_network(out)
    ref = read_network(write_network(tmp_path / "ref", [("SUB1", "S_10", "ZK,AK"), ("SUB2", "S_20", "MK")]))
    pairs = lambda n: sorted(zip(n.edges["source_id"], n.edges["target_id"], n.edges["sign"]))  # noqa: E731
    assert pairs(net) == pairs(ref)
    assert {u["entity"] for u in net.manifest["unmapped"]} == {"NOGENE|T_3", "SUB2|S20/T21"}
    assert net.manifest["sources"]["input2"]["score_kind"] == "none" and net.edges["score"].isna().all()
    assert net.licences["no_redistribution"] and net.licences["licences"] == ["unknown"]
    with pytest.raises(FileExistsError):
        convert_input2(tmp_path / "input2.csv", tmp_path / "ids.csv", out, "curated")
    with pytest.raises(InputError, match="evidence_class"):
        convert_input2(tmp_path / "input2.csv", tmp_path / "ids.csv", tmp_path / "n2", "literature")


def test_a_config_with_input2_names_the_converter(tmp_path):
    cfg = write_example(tmp_path / "p")
    cfg.write_text(cfg.read_text().replace('network  = "network"', 'input2 = "input2.csv"'))
    with pytest.raises(ValueError, match="convert-input2"):
        api.load_config(cfg)


# --------------------------------------------------------------------------------------- alpha prior

def _ptmlink(folder, probabilities, score_kind="probability", calibration=True):
    """An invented ptmlink-links/1 bundle (no Kinase Library data)."""
    folder.mkdir()
    edges = pd.DataFrame([{"source_id": k, "target_id": s, "score": p, "score_kind": score_kind}
                          for (k, s), p in probabilities.items()])
    edges.to_parquet(folder / "edges.parquet", index=False)
    data = (folder / "edges.parquet").read_bytes()
    (folder / "manifest.json").write_text(json.dumps({
        "format": "ptmlink-links/1", "generator": {"name": "ptmlink", "version": "0.2.0"},
        "edges": {"score_kind": score_kind}, "citations": [],
        "calibration": {"sha256": "0" * 64, "licence": "CC BY-NC-SA 3.0"} if calibration else None,
        "licences": {"licences": ["CC BY-NC-SA 3.0"], "non_commercial": True, "no_redistribution": True, "notes": []},
        "outputs": [{"file": "edges.parquet", "rows": len(edges), "bytes": len(data),
                     "sha256": hashlib.sha256(data).hexdigest()}]}))
    return folder


def _probabilities(mk_missing=False):
    z, a, m = (ACCESSIONS[k] for k in ("ZK", "AK", "MK"))
    s1, s3 = site_id(ACCESSIONS["SUB1"], "S_10"), site_id(ACCESSIONS["SUB3"], "T_30")
    out = {(z, s1): 0.9, (a, s1): 0.3, (a, s3): 0.2, (m, s3): 0.1, (z, s3): 0.1}
    if mk_missing:
        del out[m, s3]
    return out


def test_prior_means_and_refusals(tmp_path):
    sites = {(ACCESSIONS["SUB1"], "S_10"): [ACCESSIONS["AK"], ACCESSIONS["ZK"]],
             (ACCESSIONS["SUB3"], "T_30"): [ACCESSIONS[k] for k in ("AK", "MK", "ZK")]}
    p = read_alpha_prior(_ptmlink(tmp_path / "a", _probabilities()), 2, sites)
    np.testing.assert_allclose(p.mean, [0.25, 0.75, 0.5, 0.25, 0.25])
    assert p.record["sites_with_prior"] == 2 and p.record["licences"]["licences"] == ["CC BY-NC-SA 3.0"]
    # a kinase without a probability: no prior for that site, never a guess
    p = read_alpha_prior(_ptmlink(tmp_path / "b", _probabilities(mk_missing=True)), 2, sites)
    assert np.isnan(p.mean[2:]).all() and p.record["sites_with_prior"] == 1
    with pytest.raises(InputError, match="percentile"):
        read_alpha_prior(_ptmlink(tmp_path / "c", _probabilities(), "percentile", False), 2, sites)
    with pytest.raises(InputError, match="alpha_prior_strength"):
        read_alpha_prior(tmp_path / "a", None, sites)
    (tmp_path / "a" / "edges.parquet").write_bytes((tmp_path / "b" / "edges.parquet").read_bytes())
    with pytest.raises(InputError, match="sha256"):
        read_alpha_prior(tmp_path / "a", 2, sites)


def test_prior_is_off_by_default_and_travels_with_the_result(tmp_path):
    cfg = write_example(tmp_path / "p", n_starts=2)
    plain = api.run(api.load_config(cfg, **FAST))
    folder = _ptmlink(tmp_path / "links", _probabilities())
    with pytest.raises(ValueError, match="set together"):
        api.load_config(cfg, alpha_prior=folder)
    alphas = {}
    for strength in (1e-9, 1e4):
        res = api.run(api.load_config(cfg, results_dir=tmp_path / f"r{strength}", alpha_prior=folder,
                                      alpha_prior_strength=strength, **FAST))
        alphas[strength] = pd.read_excel(res.workbook, sheet_name="Alpha Values")
    base = pd.read_excel(plain.workbook, sheet_name="Alpha Values")
    np.testing.assert_allclose(alphas[1e-9]["Alpha"], base["Alpha"], atol=1e-3)
    strong = alphas[1e4].set_index(["Site ID", "Kinase Symbol"])["Alpha"]
    assert strong[site_id(ACCESSIONS["SUB1"], "S_10"), "ZK"] == pytest.approx(0.75, abs=0.01)
    import zipfile
    with zipfile.ZipFile(res.bundle) as zf:
        root = zf.namelist()[0].split("/")[0]
        m = json.loads(zf.read(f"{root}/manifest.json"))
        assert not [n for n in zf.namelist() if "alpha_prior/edges" in n]
        assert f"{root}/provenance/alpha_prior/manifest.json" in zf.namelist()
    assert check_bundle(res.bundle).ok
    assert m["alpha_prior"]["score_kind"] == "probability" and m["alpha_prior"]["strength"] == 1e4
    assert "CC BY-NC-SA 3.0" in m["licences"]["licences"] and m["licences"]["non_commercial"]
    assert m["licences"]["no_redistribution"] and "no_redistribution" in {w["code"] for w in m["warnings"]}


def test_example_tables_are_invented_and_named():
    input1, ids = example_tables()
    assert not [c for c in input1.columns if str(c).startswith("x")]
    assert set(ids["accession"]) <= set(ACCESSIONS.values()) and ids.equals(ids_table(
        [(g, None if not r else f"{r}_{p}") for g, r, p in zip(ids["gene"], ids["residue"], ids["position"])]))
