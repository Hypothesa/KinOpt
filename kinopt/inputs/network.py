"""Read a ptmweave network (``ptmweave-network/1``) as it is: a folder with manifest.json, nodes and edges.

KinOpt uses the phosphorylation edges: ``enzyme->site``, sign +1, onto a phospho site. Phosphatase edges (sign -1) and
edges without a sign are counted and listed, never fitted. A source's score is read with its ``score_kind`` and
recorded; no score is ever used as a weight.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from kinopt.inputs.ids import InputError, parse_id

NETWORK_FORMAT = "ptmweave-network/1"
_NODE_COLUMNS = ("id", "kind", "uniprot", "gene")
_EDGE_COLUMNS = ("source_id", "target_id", "edge_type", "sign", "score", "evidence_class", "source_db", "licence")


def sha256(path) -> str:
    """The sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Network:
    """A network folder.

    Attributes:
        folder (Path): The folder.
        manifest (dict): Its manifest.json.
        genes (dict): Gene symbol per accession (for display only).
        edges (DataFrame): Every edge, in file order.
        files (dict): Path of ``manifest``, ``nodes`` and ``edges``.
        hashes (dict): sha256 per file name.
    """

    folder: Path
    manifest: dict
    genes: dict
    edges: pd.DataFrame
    files: dict
    hashes: dict

    @property
    def licences(self) -> dict:
        """The manifest's licence summary."""
        return self.manifest["licences"]


def _read(folder: Path, stem: str, columns) -> tuple[Path, pd.DataFrame]:
    parquet, csv = folder / f"{stem}.parquet", folder / f"{stem}.csv"
    path = parquet if parquet.exists() else csv
    if not path.exists():
        raise InputError(f"network: {folder} has no {stem}.parquet or {stem}.csv")
    df = pd.read_parquet(path) if path == parquet else pd.read_csv(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise InputError(f"network: {path.name} lacks the columns {', '.join(missing)}")
    return path, df


def read_network(folder) -> Network:
    """Read and check a ptmweave network folder.

    Args:
        folder (str | Path): The folder ``ptmweave build`` (or ``kinopt convert-input2``) wrote.

    Returns:
        Network: Manifest, edges and hashes.

    Raises:
        InputError: Another format, missing files, columns or manifest keys, edges without a node, a source without
            a manifest entry or ``score_kind``, or counts that differ from the manifest.
    """
    folder = Path(folder)
    man_path = folder / "manifest.json"
    if not man_path.is_file():
        raise InputError(f"network: {folder} is not a ptmweave network folder (no manifest.json)")
    try:
        manifest = json.loads(man_path.read_text())
    except ValueError as exc:
        raise InputError(f"network: manifest.json is not JSON: {exc}") from None
    if manifest.get("format") != NETWORK_FORMAT:
        raise InputError(f"network: format {manifest.get('format')!r} is not supported (expected {NETWORK_FORMAT})")
    for key in ("input", "sources", "licences", "unmapped", "counts"):
        if key not in manifest:
            raise InputError(f"network: manifest.json has no {key!r}")
    if not manifest["input"].get("sha256"):
        raise InputError("network: manifest.json has no input.sha256")
    for key in ("licences", "non_commercial", "no_redistribution"):
        if key not in manifest["licences"]:
            raise InputError(f"network: manifest.json's licences block has no {key!r}")
    node_path, nodes = _read(folder, "nodes", _NODE_COLUMNS)
    edge_path, edges = _read(folder, "edges", _EDGE_COLUMNS)
    for name, df in (("nodes", nodes), ("edges", edges)):
        if manifest["counts"].get(name) != len(df):
            raise InputError(f"network: {len(df)} {name}, the manifest says {manifest['counts'].get(name)}")
    ends = set(edges["source_id"]) | set(edges["target_id"])
    lost = sorted(ends - set(nodes["id"]))
    if lost:
        raise InputError(f"network: edges name ids that are not nodes: {', '.join(lost[:5])}")
    if not edges["sign"].isin([-1, 0, 1]).all():
        raise InputError("network: an edge's sign is not -1, 0 or 1")
    for db in sorted(edges["source_db"].unique()):
        if db not in manifest["sources"]:
            raise InputError(f"network: source {db!r} has edges but no entry in the manifest")
        if not manifest["sources"][db].get("score_kind"):
            raise InputError(f"network: source {db!r} does not say what its score is (score_kind); rebuild the "
                             "network with ptmweave 0.2 or later")
    genes = {u: g for u, g in zip(nodes["uniprot"], nodes["gene"]) if isinstance(g, str) and g}
    files = {"manifest": man_path, "nodes": node_path, "edges": edge_path}
    return Network(folder, manifest, genes, edges.reset_index(drop=True), files,
                   {p.name: sha256(p) for p in files.values()})


def classify_edges(edges: pd.DataFrame) -> pd.Series:
    """Why each edge is not a phosphorylation edge (None for the ones KinOpt can use).

    Args:
        edges (DataFrame): ``Network.edges``.

    Returns:
        Series: ``not_enzyme_site``, ``not_phospho``, ``phosphatase`` (sign -1), ``sign_unknown`` (sign 0) or None.
    """
    def why(row):
        if row.edge_type != "enzyme->site":
            return "not_enzyme_site"
        if parse_id(row.target_id)[3] != "phospho":
            return "not_phospho"
        return {-1: "phosphatase", 0: "sign_unknown"}.get(int(row.sign))
    return pd.Series([why(r) for r in edges.itertuples(index=False)], index=edges.index, dtype=object)
