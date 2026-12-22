"""Run bundles: round trip, hashes, tampering, the contract (manifest schema and tables.json)."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from kinopt import api
from kinopt.bundle import BUNDLE_SCHEMA, CONTRACT_DIR, check_bundle, load_contract, make_bundle, validate_manifest
from test_api import write_project

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    proj = write_project(tmp_path_factory.mktemp("bundle_run"))
    cfg = api.load_config(proj / "config.toml", plots=False, fit_analysis=False, report=True, n_jobs=1)
    api.run(cfg)
    return cfg


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_round_trip(results, tmp_path):
    b = make_bundle(results.results_dir, out_dir=tmp_path / "run.kinopt")
    rep = check_bundle(b)
    assert rep.ok, rep.errors
    m = json.loads((b / "manifest.json").read_text())
    assert m["bundle_schema"] == "1.1" and m["producer"]["kinopt_version"]
    assert m["config"]["prediction_transform"] == "none" and m["seeds"]["start_seed"] == 20260115
    net = results.network
    assert {i["name"]: i["sha256"] for i in m["inputs"]} == {
        "input1": _sha(results.input1), "ids": _sha(results.ids), "network_manifest": _sha(net / "manifest.json"),
        "network_nodes": _sha(net / "nodes.parquet"), "network_edges": _sha(net / "edges.parquet")}
    # tables carry the workbook's numbers
    wb = pd.read_excel(results.workbook, sheet_name=None)
    edges = pd.read_parquet(b / "tables" / "edge_weights.parquet")
    np.testing.assert_array_equal(edges["alpha"].to_numpy(), wb["Alpha Values"]["Alpha"].to_numpy())
    reg = pd.read_parquet(b / "tables" / "regulator_weights.parquet")
    assert reg["component"].isna().sum() == wb["Beta Values"]["Psite"].isna().sum()  # null, never 0 or ""
    recon = pd.read_parquet(b / "tables" / "reconstruction.parquet")
    assert recon["reproduced"].all()
    kkt = pd.read_parquet(b / "tables" / "kkt_conditions.parquet")
    assert len(kkt) == 4


def test_zip_round_trip(results, tmp_path):
    z = make_bundle(results.results_dir, out_dir=tmp_path / "run.kinopt", zip=True)
    assert z.suffixes[-2:] == [".kinopt", ".zip"] and zipfile.is_zipfile(z)
    assert check_bundle(z).ok


def test_every_table_matches_tables_json(results, tmp_path):
    b = make_bundle(results.results_dir, out_dir=tmp_path / "run.kinopt")
    contract = load_contract()
    m = json.loads((b / "manifest.json").read_text())
    tables = {f["table"]: f for f in m["files"] if f["kind"] == "table"}
    assert set(tables) == set(contract["tables"])
    dtype = {"string": "string", "int64": "int64", "float64": "double", "bool": "bool"}
    for name, spec in contract["tables"].items():
        schema = pq.read_schema(b / tables[name]["path"])
        for col in spec["columns"]:
            assert col["name"] in schema.names, (name, col["name"])
            assert str(schema.field(col["name"]).type) == dtype[col["dtype"]], (name, col["name"])


def test_tampered_file_is_detected(results, tmp_path):
    b = make_bundle(results.results_dir, out_dir=tmp_path / "run.kinopt")
    target = b / "tables" / "edge_weights.parquet"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0xFF
    target.write_bytes(bytes(data))
    rep = check_bundle(b)
    assert not rep.ok and any("edge_weights.parquet" in e and "sha256" in e for e in rep.errors)


def test_unlisted_and_missing_files_are_detected(results, tmp_path):
    b = make_bundle(results.results_dir, out_dir=tmp_path / "run.kinopt")
    (b / "tables" / "extra.parquet").write_bytes(b"x")
    (b / "tables" / "metrics.parquet").unlink()
    errors = check_bundle(b).errors
    assert any("extra.parquet" in e for e in errors) and any("metrics.parquet" in e for e in errors)


def test_manifest_schema_check():
    contract = load_contract("1.0")
    good = json.loads((Path(__file__).parent / "data" / "bundle_manifest_minimal.json").read_text())
    assert validate_manifest(good, contract["manifest_schema"]) == []
    bad = dict(good)
    del bad["producer"]
    bad["bundle_schema"] = 1
    errors = validate_manifest(bad, contract["manifest_schema"])
    assert any("producer" in e for e in errors) and any("bundle_schema" in e for e in errors)


def test_contract_1_0_is_frozen_and_still_checked():
    hashes = {name: _sha(CONTRACT_DIR.parent / "1.0" / name) for name in ("manifest.schema.json", "tables.json")}
    assert hashes == {name: _sha(ROOT / "contracts" / "kinopt" / "1.0" / name) for name in hashes}
    old, new = load_contract("1.0")["tables"], load_contract()["tables"]
    for name, spec in old.items():  # a minor version only adds
        facts = [[(c["name"], c["dtype"], c["nullable"]) for c in t["columns"]] for t in (spec, new[name])]
        assert facts[0] == facts[1][:len(facts[0])], name


def test_large_inputs_are_referenced_not_copied(results, tmp_path):
    b = make_bundle(results.results_dir, out_dir=tmp_path / "run.kinopt", max_input_bytes=10)
    m = json.loads((b / "manifest.json").read_text())
    assert all(i["copied"] is False for i in m["inputs"]) and not (b / "provenance" / "inputs").exists()
    assert any(w["code"] == "input_not_copied" for w in m["warnings"])
    assert check_bundle(b).ok


def test_published_contract_matches_the_packaged_one():
    published = ROOT / "contracts" / "kinopt" / BUNDLE_SCHEMA
    for name in ("manifest.schema.json", "tables.json"):
        assert (published / name).read_text() == (CONTRACT_DIR / name).read_text(), name


def test_reading_does_not_modify_results(results, tmp_path):
    before = {p: _sha(p) for p in Path(results.results_dir).rglob("*") if p.is_file()}
    make_bundle(results.results_dir, out_dir=tmp_path / "run.kinopt", zip=True)
    after = {p: _sha(p) for p in Path(results.results_dir).rglob("*") if p.is_file()}
    assert before == after


def test_every_run_writes_a_bundle(results):
    bundle = results.results_dir / f"{results.results_dir.name}.kinopt.zip"
    assert bundle.exists() and check_bundle(bundle).ok


def test_cli_bundle_and_check(results, tmp_path, capsys):
    from kinopt.cli import main
    out = tmp_path / "cli.kinopt"
    assert main(["bundle", str(results.results_dir), "--out", str(out)]) == 0
    assert main(["bundle", "--check", str(out)]) == 0
    assert "ok" in capsys.readouterr().out
    (out / "tables" / "metrics.parquet").write_bytes(b"changed")
    assert main(["bundle", "--check", str(out)]) == 1


def test_docs_page_lists_every_table_of_the_contract():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_contract", ROOT / "tools" / "build_contract.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    page = (ROOT / "docs" / "Documentation" / "bundle.md").read_text()
    generated = page[page.index(bc.BEGIN) + len(bc.BEGIN):page.index(bc.END)]
    assert generated.strip() == bc.tables_markdown(load_contract()).strip(), "run `pixi run build-contract`"
    assert json.loads((CONTRACT_DIR / "tables.json").read_text()) == bc.TABLES_JSON
