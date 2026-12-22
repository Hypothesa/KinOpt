"""A small synthetic example project, shipped with KinOpt, for trying the command line, the library and the GUI.

``write_example(folder)`` (or ``kinopt example <folder>``) writes ``data/input1.csv`` (time series of three kinases
and three substrates), ``data/ids.csv`` (their canonical ids, in the layout of ``ptmweave map --key``),
``data/network/`` (a ``ptmweave-network/1`` folder) and a ``config.toml`` with few starts, so a full run takes
seconds. Everything is **invented**: the accessions were not in UniProt on 2026-12-22, the genes do not exist and the values are random numbers in
[0.5, 2] from a fixed seed. They illustrate the file formats, not biology. No data file is shipped.
"""
from __future__ import annotations

import json
from pathlib import Path

#: Invented accession per invented gene: kinases ZK, AK, MK, a phosphatase PP and substrates SUB1-SUB3.
ACCESSIONS = {"ZK": "Z9ZZK4", "AK": "Z9ZZK5", "MK": "Z9ZZK6", "PP": "Z9ZZP2", "SUB1": "Z9ZZS1", "SUB2": "Z9ZZS2",
              "SUB3": "Z9ZZS3"}
#: Rows of input1. Psite None is a protein row.
_SERIES_ROWS = [("ZK", None), ("ZK", "S_1"), ("ZK", "T_2"), ("AK", None), ("MK", None), ("MK", "Y_5"),
                ("SUB1", "S_10"), ("SUB2", "S_20"), ("SUB3", "T_30")]
_SITES = [("SUB1", "S_10", "ZK,AK"), ("SUB2", "S_20", "MK"), ("SUB3", "T_30", "AK,MK,ZK"), ("ZK", "S_1", "MK")]
#: The example's times in minutes (its own choice: KinOpt has no default times).
EXAMPLE_TIMES = ("0", "1", "2.5", "5", "10", "20", "45", "90")
_SEED = 7


def _id(gene, psite) -> str:
    from kinopt.inputs import site_id
    return site_id(ACCESSIONS[gene], psite) or ACCESSIONS[gene]


def _name(gene, psite) -> str:
    return gene if psite is None else f"{gene}_{psite.replace('_', '')}"


def ids_table(rows):
    """The ids of ``(gene, psite)`` rows in the layout ``ptmweave map --key series`` writes (all resolved).

    Args:
        rows (list): ``(gene, psite)`` with genes of ``ACCESSIONS``; psite None for a protein.

    Returns:
        DataFrame: One row per entity.
    """
    import pandas as pd
    out = []
    for i, (gene, psite) in enumerate(rows, 1):
        residue, position = psite.split("_") if psite else ("", "")
        out.append({"series": _name(gene, psite), "input_row": i, "input": _name(gene, psite).replace("_", " "),
                    "id": _id(gene, psite), "accession": ACCESSIONS[gene], "gene": gene, "residue": residue,
                    "position": position, "ptm": "phospho" if psite else "", "status": "ok", "reason": ""})
    return pd.DataFrame(out)


def write_network(folder, sites, phosphatase_sites=(), csv=False) -> Path:
    """Write an invented ``ptmweave-network/1`` folder.

    Args:
        folder (str | Path): Folder to write (created).
        sites (list): ``(gene, psite, "K1,K2")`` with genes of ``ACCESSIONS``.
        phosphatase_sites (list): ``(gene, psite)`` of sites with an edge of sign -1 from PP.
        csv (bool): Write ``nodes.csv`` and ``edges.csv`` instead of Parquet.

    Returns:
        Path: The folder.
    """
    import hashlib

    import pandas as pd
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pairs = [(k.strip(), g, p, 1) for g, p, ks in sites for k in ks.split(",")]
    pairs += [("PP", g, p, -1) for g, p in phosphatase_sites]
    entities = dict.fromkeys([(g, None) for e in pairs for g in e[:2]] + [e[1:3] for e in pairs])
    nodes = []
    for gene, psite in sorted(entities, key=lambda e: (e[1] is not None, _id(*e))):
        residue, position = psite.split("_") if psite else (None, None)
        nodes.append({"id": _id(gene, psite), "kind": "site" if psite else "protein", "uniprot": ACCESSIONS[gene],
                      "gene": gene, "residue": residue, "position": int(position) if psite else None,
                      "ptm": "phospho" if psite else None, "in_input": gene != "PP"})
    edges = [{"source_id": _id(k, None), "target_id": _id(g, p), "edge_type": "enzyme->site", "sign": sign,
              "score": float(1 + i % 3), "evidence_class": "curated", "source_db": "example", "db_version": "1",
              "reference": None, "licence": "CC0-1.0"} for i, (k, g, p, sign) in enumerate(pairs)]
    node_df = pd.DataFrame(nodes).astype({"position": "Int64"})
    edge_df = pd.DataFrame(edges).astype({"reference": "string"})
    if csv:
        node_df.to_csv(folder / "nodes.csv", index=False)
        edge_df.to_csv(folder / "edges.csv", index=False)
    else:
        node_df.to_parquet(folder / "nodes.parquet", index=False)
        edge_df.to_parquet(folder / "edges.parquet", index=False)
    listing = "\n".join(_id(*e) for e in entities)
    (folder / "manifest.json").write_text(json.dumps({
        "format": "ptmweave-network/1", "ptmweave_version": "none (invented by kinopt.examples)",
        "created": "2026-01-01T00:00:00+00:00",
        "input": {"file": None, "sha256": hashlib.sha256(listing.encode()).hexdigest(), "rows": len(entities)},
        "sources": {"example": {
            "title": "invented example rows", "status": "on", "version": "1", "licence": "CC0-1.0", "licence_url": "",
            "non_commercial": False, "redistribution": "yes", "files": [], "score_kind": "count",
            "score_range": [0, None]}},
        "filters": {}, "unmapped": [],
        "licences": {"licences": ["CC0-1.0"], "non_commercial": False, "no_redistribution": False,
                     "notes": ["Invented example network."]},
        "counts": {"nodes": len(node_df), "edges": len(edge_df)}}, indent=1))
    return folder


def example_tables():
    """Generate the example's tables (no data files are shipped: the values are drawn from a fixed seed).

    Returns:
        tuple[DataFrame, DataFrame]: ``(input1, ids)``; input1 has the key column ``series`` and one column per time,
        with values uniform in [0.5, 2] (linear fold changes).
    """
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(_SEED)
    input1 = pd.DataFrame([{"series": _name(g, p),
                            **dict(zip(EXAMPLE_TIMES, rng.uniform(0.5, 2.0, size=len(EXAMPLE_TIMES))))}
                           for g, p in _SERIES_ROWS])
    return input1, ids_table(_SERIES_ROWS)


def example_inputs(folder) -> dict:
    """Write the example's input1.csv, ids.csv and network folder into ``folder``.

    Args:
        folder (str | Path): Folder to write to (created).

    Returns:
        dict[str, Path]: ``input1``, ``ids`` and ``network``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    input1, ids = example_tables()
    paths = {"input1": folder / "input1.csv", "ids": folder / "ids.csv", "network": folder / "network"}
    input1.to_csv(paths["input1"], index=False)
    ids.to_csv(paths["ids"], index=False)
    write_network(paths["network"], _SITES, phosphatase_sites=[("SUB1", "S_10")])
    return paths


def write_example(folder, n_starts: int = 4) -> Path:
    """Write the example project into ``folder``: ``config.toml`` and the inputs under ``data/``.

    Args:
        folder (str | Path): Project folder (created; existing files are not overwritten).
        n_starts (int): Multistart starts in the example's config.toml.

    Returns:
        Path: The config.toml.

    Raises:
        FileExistsError: The folder already contains one of the files.
    """
    folder = Path(folder)
    names = ["config.toml", "data/input1.csv", "data/ids.csv", "data/network"]
    existing = [n for n in names if (folder / n).exists()]
    if existing:
        raise FileExistsError(f"{folder} already contains {', '.join(existing)}")
    example_inputs(folder / "data")
    from importlib import resources
    template = resources.files("kinopt.examples").joinpath("config.toml").read_text()
    if "\nn_starts = 4\n" not in template:
        raise RuntimeError("the example config.toml template has no line 'n_starts = 4'")
    (folder / "config.toml").write_text(template.replace("\nn_starts = 4\n", f"\nn_starts = {int(n_starts)}\n"))
    return folder / "config.toml"
