"""From the user's files to the two tables the model is built from, with a record of every decision."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from kinopt.inputs.ids import ENTITY_KEY, InputError, entity_key, parse_id, parse_psite, read_ids, read_table
from kinopt.inputs.network import Network, classify_edges, read_network
from kinopt.inputs.values import to_linear_fc, value_type_name
from kinopt.local.utils.timecols import check_grid, column_minutes, format_time, time_columns

#: The input layout recorded in the manifest.
INPUT_LAYOUT = "named_times/1"


@dataclass
class PreparedInputs:
    """The model's tables and the record of how they were made.

    Attributes:
        series (DataFrame): ``GeneID`` (UniProt accession), ``Psite`` (``S_15``, NaN for the protein) and one column
            of linear fold changes per time, named by the time in minutes. input1's row order.
        interactions (DataFrame): ``GeneID``, ``Psite`` and ``Kinase`` (list of accessions, sorted) per fitted site,
            in the order of ``series``.
        time_points (list[float]): The times in minutes.
        genes (dict): Gene symbol per accession, for display.
        excluded_edges (DataFrame): The enzyme->site edges that are not fitted: ``source_id``, ``target_id``,
            ``sign``, ``source_db``, ``reason``.
        skipped (DataFrame): Sites dropped because a kinase has no series (``GeneID``, ``Psite``, ``reason``).
        missing_kinases (list): Kinases of measured sites without any series.
        network (Network): The network read.
        record (dict): ``time``, ``values``, ``identifiers`` and ``network_provenance`` for run_config.json and the
            bundle's manifest.
    """

    series: pd.DataFrame
    interactions: pd.DataFrame
    time_points: list
    genes: dict
    excluded_edges: pd.DataFrame
    skipped: pd.DataFrame
    missing_kinases: list
    network: Network
    record: dict = field(default_factory=dict)


def _keys(text: pd.DataFrame, key: str) -> list:
    """The join key of every input1 row: the key column, or GENE|SITE for ids written from ``kinopt entities``."""
    if key in text.columns:
        return [k.strip() for k in text[key]]
    if key == ENTITY_KEY and {"GeneID", "Psite"} <= set(text.columns):
        return [entity_key(g, p) for g, p in zip(text["GeneID"], text["Psite"])]
    raise InputError(f"input1 has no column {key!r}, the key of the ids file")


def read_series(input1, ids, time_unit, value_type, baseline=None, time_points=None):
    """Read input1: named times, declared values and the ids of ``ptmweave map``.

    Args:
        input1 (str | Path | DataFrame): One row per protein or site: the key column of ``ids`` and one column per
            time, named by the time. Other columns are ignored.
        ids (str | Path | DataFrame): ``ptmweave map``'s output.
        time_unit (str): Unit of the time headers: ``min``, ``h`` or ``s``.
        value_type (str): ``linear_fc``, ``log2_fc``, ``intensity`` or ``log2_intensity``.
        baseline (float | str | None): Reference time of intensities, or ``"first"``.
        time_points (list | None): Optional check: the times expected, in minutes.

    Returns:
        tuple: ``(series, minutes, genes, record)`` as in `PreparedInputs`; ``record`` has ``time``, ``values`` and
        ``identifiers``.

    Raises:
        InputError: A file breaks its contract.
    """
    text = read_table(input1, "input1", header=None)  # header=None: pandas renames a repeated header
    if not isinstance(input1, pd.DataFrame):
        text.columns = [c.strip() for c in text.iloc[0]] if len(text) else []
        text = text.iloc[1:].reset_index(drop=True)
    try:
        labels = time_columns(text.columns)
        minutes = column_minutes(labels, time_unit)
        if len(minutes) < 2:
            raise ValueError("input1: a time series needs at least two times")
        if time_points is not None:
            check_grid(minutes, time_points)
    except ValueError as exc:
        raise InputError(str(exc)) from None
    value_type = value_type_name(value_type)
    key, table = read_ids(ids)
    keys = _keys(text, key)
    values = text[labels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    rows, keep, unresolved, seen, genes = [], [], [], {}, {}
    absent = []
    for i, k in enumerate(keys):
        entry = table.get(k)
        if entry is None:
            if key == ENTITY_KEY and "|" in k and parse_psite(k.split("|", 1)[1]) is None:
                unresolved.append({"table": "input1", "input": k, "status": "unknown",
                                   "reason": "the site is not one residue and position"})
            else:
                absent.append(k)
            continue
        if entry["id"] is None:
            unresolved.append({"table": "input1", "input": k, "status": entry["status"], "reason": entry["reason"]})
            continue
        acc, residue, position, ptm = parse_id(entry["id"])
        if ptm not in (None, "phospho"):
            unresolved.append({"table": "input1", "input": k, "status": "not_phospho",
                               "reason": f"{entry['id']}: KinOpt fits phosphorylation only"})
            continue
        if entry["id"] in seen:
            raise InputError(f"input1: {seen[entry['id']]!r} and {k!r} are the same entity, {entry['id']}; keep one row")
        seen[entry["id"]] = k
        if entry["gene"]:
            genes[acc] = entry["gene"]
        rows.append((acc, np.nan if residue is None else f"{residue}_{position}"))
        keep.append(i)
    if absent:
        raise InputError(f"input1: {len(absent)} rows are not in the ids file: {', '.join(map(repr, absent[:5]))}; run "
                         "`ptmweave map` again for these entities")
    if not rows:
        raise InputError("input1: no row has a canonical id")
    values = values[keep]
    bad = ~np.isfinite(values).all(axis=1)
    if bad.any():
        raise InputError(f"input1: {int(bad.sum())} rows have missing or non-numeric values: "
                         f"{', '.join(repr(keys[keep[i]]) for i in np.flatnonzero(bad)[:5])}")
    converted, usable, reference = to_linear_fc(values, labels, value_type, baseline)
    if not usable.any():
        raise InputError("input1: no series has a non-zero value at the baseline")
    if not np.isfinite(converted[usable]).all():
        raise InputError(f"input1: value_type {value_type} overflows; are the values really on a log2 scale?")
    frame = pd.DataFrame(rows, columns=["GeneID", "Psite"])
    data = pd.DataFrame(converted, columns=[format_time(t) for t in minutes])
    series = pd.concat([frame, data], axis=1)[usable].reset_index(drop=True)
    record = {
        "time": {"input_layout": INPUT_LAYOUT, "time_unit": time_unit, "times": [float(c) for c in labels],
                 "times_min": minutes},
        "values": {"value_type": value_type, "baseline": reference, "fitted_scale": "linear_fc",
                   "series_without_baseline": [keys[keep[i]] for i in np.flatnonzero(~usable)]},
        "identifiers": {"scheme": "ptmweave", "key": key, "resolved": len(rows), "unresolved": unresolved},
    }
    return series, minutes, genes, record


def prepare_inputs(input1, network, ids, time_unit, value_type, baseline=None, time_points=None,
                   estimate_missing_kinases=True) -> PreparedInputs:
    """Read every input and select the edges and sites to fit.

    A site is fitted if it has a series in input1 and at least one phosphorylation edge. A kinase of such a site
    without any series is an error with ``estimate_missing_kinases`` (checked by the caller through
    ``missing_kinases``); otherwise the whole site is dropped, because its α would not sum over its kinases.

    Args:
        input1, ids, time_unit, value_type, baseline, time_points: See `read_series`.
        network (str | Path): A ``ptmweave-network/1`` folder.
        estimate_missing_kinases (bool): Keep sites whose kinases have no series (the run then stops).

    Returns:
        PreparedInputs: The model's tables and their record.

    Raises:
        InputError: A file breaks its contract.
    """
    series, minutes, genes, record = read_series(input1, ids, time_unit, value_type, baseline, time_points)
    net = read_network(network)
    edges = net.edges.assign(reason=classify_edges(net.edges))
    measured = {}
    for acc, psite in zip(series["GeneID"], series["Psite"]):
        parsed = parse_psite(psite)
        if parsed:
            measured[f"{acc}-{parsed[0]}-{parsed[1]}-phospho"] = (acc, psite)
    usable = edges["reason"].isna()
    edges.loc[usable & ~edges["target_id"].isin(measured), "reason"] = "site_not_measured"

    proteins = set(series["GeneID"])
    usable = edges["reason"].isna()
    without = usable & ~edges["source_id"].isin(proteins)
    missing = sorted(edges.loc[without, "source_id"].unique())
    skipped = pd.DataFrame(columns=["GeneID", "Psite", "reason"])
    if missing and not estimate_missing_kinases:
        dropped = list(dict.fromkeys(edges.loc[without, "target_id"]))
        edges.loc[usable & edges["target_id"].isin(dropped), "reason"] = "site_with_unmeasured_kinase"
        skipped = pd.DataFrame([(*measured[s], "a kinase has no input1 series") for s in dropped],
                               columns=skipped.columns)

    used = edges[edges["reason"].isna()]
    kinases = used.groupby("target_id")["source_id"].agg(lambda s: sorted(set(s))).to_dict()
    interactions = pd.DataFrame([(*measured[s], kinases[s]) for s in measured if s in kinases],
                                columns=["GeneID", "Psite", "Kinase"])
    record["network_provenance"] = _provenance(net, edges, used)
    excluded = edges[(edges["edge_type"] == "enzyme->site") & edges["reason"].notna()]
    excluded = excluded[["source_id", "target_id", "sign", "source_db", "reason"]].reset_index(drop=True)
    return PreparedInputs(series, interactions, minutes, {**net.genes, **genes}, excluded, skipped, missing, net, record)


def _provenance(net: Network, edges: pd.DataFrame, used: pd.DataFrame) -> dict:
    sources = {}
    for db, entry in net.manifest["sources"].items():
        rows = edges[edges["source_db"] == db]
        sources[db] = {"score_kind": entry.get("score_kind"), "score_range": entry.get("score_range"),
                       "version": entry.get("version"), "licence": entry.get("licence"),
                       "non_commercial": entry.get("non_commercial"),
                       "edges_used": int(rows["reason"].isna().sum()), "edges_left_out": int(rows["reason"].notna().sum())}
    return {
        "format": net.manifest["format"], "ptmweave_version": net.manifest.get("ptmweave_version"),
        "created": net.manifest.get("created"),
        "input_sha256": net.manifest["input"]["sha256"],
        "edges_sha256": net.hashes[net.files["edges"].name], "edges_file": net.files["edges"].name,
        "files_sha256": net.hashes,
        "licences": net.licences, "sources": sources, "unmapped": net.manifest["unmapped"],
        "edges_used": len(used),
        "kinase_site_pairs": int(used.drop_duplicates(["source_id", "target_id"]).shape[0]),
        "edges_left_out": {k: int(v) for k, v in edges["reason"].value_counts().sort_index().items()},
        "score_used_as_weight": False,
    }
