"""Legacy inputs: ``input2.csv`` (``GeneID, Psite, Kinase``) as a ptmweave network folder.

A run reads only networks. `write_entities` lists the names of old input files for ``ptmweave map``, and
`convert_input2` writes a ``ptmweave-network/1`` folder from input2 and the resulting ids. input2 states no source,
version, score or licence, so the network says so: score_kind ``none``, licence unknown, not to be redistributed.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from kinopt.inputs.ids import ENTITY_KEY, InputError, blank, entity_key, parse_id, parse_psite, read_ids, read_table
from kinopt.inputs.network import NETWORK_FORMAT, sha256

#: The evidence classes of network format v1; input2 does not say which one its edges have.
EVIDENCE_CLASSES = ("curated", "high-throughput", "predicted", "co-evolution")
SOURCE = "input2"


def kinase_names(value) -> list:
    """The names in an input2 ``Kinase`` cell: ``{K1,K2}`` or ``K1``."""
    return [k.strip() for k in str(value).strip().strip("{}").split(",") if k.strip()]


def _read(path, columns, name) -> pd.DataFrame:
    df = read_table(path, name)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise InputError(f"{name}: missing columns {', '.join(missing)}")
    return df


def write_entities(out, input1=None, input2=None):
    """Write the entity table for ``ptmweave map <out> --key entity``.

    Args:
        out (str | Path): CSV to write: ``entity``, ``gene``, ``residue``, ``position``, ``ptm``.
        input1, input2 (str | Path | None): Old input files with ``GeneID`` and ``Psite`` (and ``Kinase``).

    Returns:
        tuple[int, list]: The number of entities and the labels left out, because their site is not one residue and
        position (written without it they would be mapped to the protein).

    Raises:
        InputError: Missing columns, or no file given.
    """
    pairs = {}
    if input1 is not None:
        df = _read(input1, ["GeneID", "Psite"], "input1")
        pairs.update(dict.fromkeys(zip(df["GeneID"], df["Psite"])))
    if input2 is not None:
        df = _read(input2, ["GeneID", "Psite", "Kinase"], "input2")
        pairs.update(dict.fromkeys(zip(df["GeneID"], df["Psite"])))
        pairs.update(dict.fromkeys((k, "") for cell in df["Kinase"] for k in kinase_names(cell)))
    if not pairs:
        raise InputError("give input1, input2 or both")
    rows, left_out = [], []
    for gene, psite in pairs:
        parsed = parse_psite(psite)
        if blank(gene) or (parsed is None and not blank(psite)):
            left_out.append(entity_key(gene, psite))
            continue
        rows.append((entity_key(gene, psite), gene.strip(), *(parsed or ("", "")), "phospho" if parsed else ""))
    table = pd.DataFrame(rows, columns=[ENTITY_KEY, "gene", "residue", "position", "ptm"])
    table.drop_duplicates(ENTITY_KEY).to_csv(out, index=False)
    return table[ENTITY_KEY].nunique(), left_out


def convert_input2(input2, ids, out, evidence_class) -> Path:
    """Write a ``ptmweave-network/1`` folder from input2.

    Args:
        input2 (str | Path): ``GeneID, Psite, Kinase`` (``{K1,K2}``).
        ids (str | Path): ``ptmweave map`` output for the entities of `write_entities`.
        out (str | Path): Folder to write; it must not exist.
        evidence_class (str): Evidence class of the edges, one of ``EVIDENCE_CLASSES``; input2 does not record it.

    Returns:
        Path: The folder. Names without a canonical id are in its manifest under ``unmapped``.

    Raises:
        InputError: Invalid files, names missing from ids, or an unknown evidence class.
        FileExistsError: ``out`` exists.
    """
    if evidence_class not in EVIDENCE_CLASSES:
        raise InputError(f"evidence_class must be one of {', '.join(EVIDENCE_CLASSES)}; got {evidence_class!r}")
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; choose a new folder")
    df = _read(input2, ["GeneID", "Psite", "Kinase"], "input2")
    key, table = read_ids(ids)
    if key != ENTITY_KEY:
        raise InputError(f"ids: the key is {key!r}; map the table of `kinopt entities` with --key {ENTITY_KEY}")
    nodes, edges, unmapped = {}, {}, {}

    def resolve(gene, psite):
        k = entity_key(gene, psite)
        if not blank(psite) and parse_psite(psite) is None:
            unmapped[k] = "the site is not one residue and position"
            return None
        entry = table.get(k)
        if entry is None:
            raise InputError(f"input2: {k!r} is not in the ids file; run `kinopt entities` and `ptmweave map` again")
        if entry["id"] is None:
            unmapped[k] = entry["reason"] or entry["status"]
            return None
        acc, residue, position, ptm = parse_id(entry["id"])
        nodes[acc] = (acc, "protein", acc, entry["gene"], None, None, None, nodes.get(acc, (False,))[-1] or not residue)
        if residue:
            nodes[entry["id"]] = (entry["id"], "site", acc, entry["gene"], residue, position, ptm, True)
        return entry["id"]

    for row in df.itertuples(index=False):
        if blank(row.Psite):
            unmapped[entity_key(row.GeneID, "")] = "input2 row without a site"
            continue
        target = resolve(row.GeneID, row.Psite)
        for name in kinase_names(row.Kinase):
            source = resolve(name, "")
            if source and target:
                edges[source, target] = (source, target, "enzyme->site", 1, None, evidence_class, SOURCE, None, None,
                                         "unknown")
    if not edges:
        raise InputError("input2: no edge has canonical ids at both ends")
    node_df = pd.DataFrame(list(nodes.values()), columns=["id", "kind", "uniprot", "gene", "residue", "position", "ptm",
                                                          "in_input"])
    node_df["position"] = node_df["position"].astype("Int64")
    edge_df = pd.DataFrame(list(edges.values()), columns=["source_id", "target_id", "edge_type", "sign", "score",
                                                          "evidence_class", "source_db", "db_version", "reference", "licence"])
    edge_df = edge_df.astype({"score": "float64", "db_version": "string", "reference": "string"})
    digest = sha256(input2)
    from kinopt import __version__
    manifest = {
        "format": NETWORK_FORMAT,
        "ptmweave_version": f"none (written by kinopt convert-input2 {__version__})",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {"file": Path(input2).name, "sha256": digest, "rows": len(df)},
        "sources": {SOURCE: {
            "title": "KinOpt input2 (legacy interaction table)", "status": "on", "version": None, "licence": "unknown",
            "licence_url": "", "non_commercial": False, "redistribution": "unknown",
            "files": [{"file": Path(input2).name, "url": "", "retrieved": "", "sha256": digest}],
            "score_kind": "none", "score_range": None}},
        "filters": {},
        "unmapped": [{"entity": k, "reason": v} for k, v in unmapped.items()],
        "licences": {"licences": ["unknown"], "non_commercial": False, "no_redistribution": True,
                     "notes": ["input2 states neither its source nor its terms; whether commercial use is allowed is "
                               "not known either."]},
        "counts": {"nodes": len(node_df), "edges": len(edge_df)},
    }
    out.mkdir(parents=True)
    node_df.to_parquet(out / "nodes.parquet", index=False)
    edge_df.to_parquet(out / "edges.parquet", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out
