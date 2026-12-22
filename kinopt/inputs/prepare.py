"""From the user's files to the two tables the model is built from, with a record of every decision."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from kinopt.inputs.drive import KINDS, covers, drive_series
from kinopt.inputs.ids import ENTITY_KEY, InputError, entity_key, parse_id, parse_psite, read_ids, read_table
from kinopt.inputs.network import Network, classify_edges, read_network
from kinopt.inputs.values import to_linear_fc, value_type_name
from kinopt.local.utils.timecols import check_grid, column_minutes, format_time, time_columns

#: The input layout recorded in the manifest.
INPUT_LAYOUT = "named_times/1"
#: What to do with a kinase that has no data (the names of PhosKinTime's setting, plus ``drop_sites``).
KINASE_DATA_FALLBACKS = ("drop", "error", "drop_sites")
#: What the flag on the weights of a site that lost a kinase means; copied into every result.
CONDITIONAL_WEIGHTS = (
    "the alpha of a site that lost a kinase without data are conditional on the drop: they still sum to 1 over the remaining "
    "kinases, so they can contain the share of the dropped ones. Do not compare them with weights fitted to all kinases")
DROPPED_COLUMNS = ["kinase", "protein", "psite", "kinase_has_data", "site_fitted", "remaining_kinases"]


@dataclass
class PreparedInputs:
    """The model's tables and the record of how they were made.

    Attributes:
        series (DataFrame): ``GeneID`` (UniProt accession), ``Psite`` (``S_15``, NaN for the protein) and one column
            of linear fold changes per time, named by the time in minutes. input1's row order, then one row (NaN
            ``Psite``) per kinase whose series is its declared drive.
        interactions (DataFrame): ``GeneID``, ``Psite`` and ``Kinase`` (list of accessions, sorted) per fitted site,
            in the order of ``series``.
        time_points (list[float]): The times in minutes.
        genes (dict): Gene symbol per accession, for display.
        excluded_edges (DataFrame): The enzyme->site edges that are not fitted: ``source_id``, ``target_id``,
            ``sign``, ``source_db``, ``reason``.
        skipped (DataFrame): Sites not fitted because of kinases without data (``GeneID``, ``Psite``, ``reason``).
        missing_kinases (list): Kinases of measured sites without any series (a declared drive is one).
        dropped_edges (DataFrame): The kinase-site pairs that `kinase_data_fallback` removed: ``kinase``, ``protein``,
            ``psite``, ``kinase_has_data``, ``site_fitted`` and ``remaining_kinases`` (joined by ``;``, None if none).
        network (Network): The network read.
        record (dict): ``time``, ``values``, ``identifiers``, ``kinase_data`` and ``network_provenance`` for run_config.json and the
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
    dropped_edges: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DROPPED_COLUMNS))

    @property
    def driven_kinases(self) -> set:
        """The kinases whose series is their declared drive."""
        return {d["kinase"] for d in self.record["kinase_data"]["declared_drives"]}

    @property
    def conditional_sites(self) -> set:
        """``(GeneID, Psite)`` of the fitted sites that lost a kinase: their α are conditional on the drop."""
        rows = self.dropped_edges[self.dropped_edges["site_fitted"].astype(bool)]
        return set(zip(rows["protein"], rows["psite"]))


def resolve_kinase_data_fallback(fallback=None, estimate_missing_kinases=None) -> str:
    """The setting for kinases without data, from its name or from the deprecated ``estimate_missing_kinases``.

    Args:
        fallback (str | None): ``drop``, ``error`` or ``drop_sites``; None: not given.
        estimate_missing_kinases (bool | None): Deprecated: True is ``error``, False is ``drop_sites``.

    Returns:
        str: The setting (default ``drop``).

    Raises:
        ValueError: An unknown value, or both names given with different meanings.
    """
    if fallback is not None and fallback not in KINASE_DATA_FALLBACKS:
        raise ValueError(f"kinase_data_fallback {fallback!r} is not supported; choose from "
                         f"{', '.join(KINASE_DATA_FALLBACKS)}")
    if estimate_missing_kinases is None:
        return fallback or "drop"
    if not isinstance(estimate_missing_kinases, (bool, np.bool_)):
        raise ValueError(f"estimate_missing_kinases must be true or false, got {estimate_missing_kinases!r}")
    meant = "error" if estimate_missing_kinases else "drop_sites"
    if fallback not in (None, meant):
        raise ValueError(f"kinase_data_fallback = {fallback!r} and estimate_missing_kinases = "
                         f"{str(bool(estimate_missing_kinases)).lower()} ({meant!r}) disagree; keep kinase_data_fallback")
    warnings.warn(f"estimate_missing_kinases is deprecated; use kinase_data_fallback = \"{meant}\"", FutureWarning,
                  stacklevel=3)
    return meant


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
                   estimate_missing_kinases=None, kinase_data_fallback=None, kinase_drive=None) -> PreparedInputs:
    """Read every input and select the edges and sites to fit.

    A site is fitted if it has a series in input1 and at least one phosphorylation edge. A kinase has data if input1
    has its protein or any of its sites. A kinase without data but with a declared drive gets the drive as its series.
    ``kinase_data_fallback`` decides about the others: ``drop`` removes their
    edges (a site left without a kinase is not fitted), ``drop_sites`` removes their whole sites, and ``error`` keeps
    them for the caller, which stops on ``missing_kinases``.

    Args:
        input1, ids, time_unit, value_type, baseline, time_points: See `read_series`.
        network (str | Path): A ``ptmweave-network/1`` folder.
        estimate_missing_kinases (bool | None): Deprecated name, see `resolve_kinase_data_fallback`.
        kinase_data_fallback (str | None): ``drop`` (default), ``error`` or ``drop_sites``.
        kinase_drive (dict | None): The study's declared drive (`kinopt.inputs.drive.find_drive`).

    Returns:
        PreparedInputs: The model's tables and their record.

    Raises:
        InputError: A file breaks its contract.
    """
    fallback = resolve_kinase_data_fallback(kinase_data_fallback, estimate_missing_kinases)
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
    drives = {}
    for k in sorted(set(edges.loc[usable, "source_id"]) - proteins):
        if covers(kinase_drive, k):
            drives[k] = drive_series(kinase_drive, k, minutes)
    unused = sorted(k for k in set(edges.loc[usable, "source_id"]) & proteins
                    if covers(kinase_drive, k) and kinase_drive["kind"] in KINDS)
    without = usable & ~edges["source_id"].isin(proteins | set(drives))
    missing = sorted(edges.loc[without, "source_id"].unique())
    before = edges.loc[usable, ["source_id", "target_id"]].drop_duplicates()
    if fallback == "drop":
        edges.loc[without, "reason"] = "kinase_without_data"
    elif fallback == "drop_sites":
        edges.loc[usable & edges["target_id"].isin(edges.loc[without, "target_id"]), "reason"] = "site_with_unmeasured_kinase"

    used = edges[edges["reason"].isna()]
    kinases = used.groupby("target_id")["source_id"].agg(lambda s: sorted(set(s))).to_dict()
    interactions = pd.DataFrame([(*measured[s], kinases[s]) for s in measured if s in kinases],
                                columns=["GeneID", "Psite", "Kinase"])
    genes = {**net.genes, **genes}
    dropped, skipped, record["kinase_data"] = _kinase_data(fallback, before, kinases, missing, measured, genes,
                                                            series, set(drives))
    record["kinase_data"].update(
        declared_drives=[{"kinase": k, "gene": genes.get(k), "kind": kinase_drive["kind"],
                          "source": str(kinase_drive.get("source") or "") or None, "scale_factor": factor,
                          "reference_min": kinase_drive["reference_min"], "values": values}
                         for k, (values, factor) in drives.items()],
        drives_not_used=unused,
        own_site_edges=[{"source_id": k, "target_id": s} for s in sorted(kinases) for k in kinases[s] if measured[s][0] == k])
    if drives:
        rows = pd.DataFrame([(k, np.nan, *values) for k, (values, _) in drives.items()], columns=series.columns)
        series = pd.concat([series, rows], ignore_index=True)
    record["network_provenance"] = _provenance(net, edges, used)
    excluded = edges[(edges["edge_type"] == "enzyme->site") & edges["reason"].notna()]
    excluded = excluded[["source_id", "target_id", "sign", "source_db", "reason"]].reset_index(drop=True)
    return PreparedInputs(series, interactions, minutes, genes, excluded, skipped, missing, net, record, dropped)


def _kinase_data(fallback, before, kinases, missing, measured, genes, series, driven):
    """What the fallback did: the dropped pairs, the sites not fitted, and the record for the results.

    ``before`` has the kinase-site pairs without the fallback, ``kinases`` the kinases left per fitted site,
    ``driven`` the kinases without data that have a declared drive.
    """
    protein = set(series.loc[series["Psite"].isna(), "GeneID"])
    sites = set(series.loc[series["Psite"].notna(), "GeneID"])
    rows, conditional, no_kinase, whole = [], [], [], []
    for site, all_kinases in before.groupby("target_id")["source_id"].agg(lambda s: sorted(set(s))).items():
        left = kinases.get(site, [])
        lost = [k for k in all_kinases if k not in left]
        if not lost:
            continue
        rows += [(k, *measured[site], k not in missing, bool(left), ";".join(left) or None) for k in lost]
        if left:
            conditional.append({"site_id": site, "lost_kinases": lost, "remaining_kinases": left})
        elif set(all_kinases) <= set(missing):
            no_kinase.append(site)
        else:
            whole.append(site)
    dropped = pd.DataFrame(rows, columns=DROPPED_COLUMNS)
    skipped = pd.DataFrame([(*measured[s], "none of its kinases has data") for s in no_kinase]
                           + [(*measured[s], "a kinase has no input1 series") for s in whole],
                           columns=["GeneID", "Psite", "reason"])
    lost_pairs = before[before["target_id"].isin([s["site_id"] for s in conditional] + no_kinase + whole)]
    record = {
        "fallback": fallback, "has_data": "the kinase's protein or any of its phosphosites has a series in input1",
        "kinases_with_data": [
            {"kinase": k, "gene": genes.get(k),
             "data": "both" if k in protein and k in sites else "protein" if k in protein else "phosphosites"}
            for k in sorted(set(before["source_id"]) - set(missing) - driven)],
        "kinases_without_data": [
            {"kinase": k, "gene": genes.get(k), "lost_sites": sorted(before.loc[before["source_id"] == k, "target_id"])}
            for k in (missing if fallback != "error" else [])],
        "dropped_edges": [{"source_id": k, "target_id": s} for s, k in
                          sorted(zip(lost_pairs["target_id"], lost_pairs["source_id"])) if k not in kinases.get(s, [])],
        "conditional_sites": conditional, "sites_without_kinase": no_kinase, "sites_dropped": whole,
        "conditional_weights": CONDITIONAL_WEIGHTS,
    }
    return dropped, skipped, record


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
