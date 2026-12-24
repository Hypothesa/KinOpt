"""Read a PhosKinTime study folder (phoskintime ``docs/ecosystem/CONTRACTS.md``, section 4) as KinOpt's inputs.

KinOpt takes the ``protein`` and ``phospho`` layers of the study (a sheet of its xlsx, or the raw observations of a
ptmcurve bundle) and its ptmweave network. `read_study` turns
them into the tables a run reads anyway (one row per entity, minutes, linear fold changes, canonical ids) and
`write_study_inputs` writes those into the results folder. Nothing is ever written to the study's own files, and no
command named in the study is run.

The rules mirror ``phoskintime.study`` (copied, not imported). Two are KinOpt's own: replicates are averaged, after
their conversion to fold changes, because KinOpt fits one series per entity; and both layers must have the same times,
because one fit has one set of times. Times are never interpolated or dropped.
"""
from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from kinopt.inputs.drive import find_drive
from kinopt.inputs.ids import _ISOFORM, STATUSES, InputError, blank, parse_id, read_ids
from kinopt.inputs.network import sha256
from kinopt.inputs.values import value_type_name
from kinopt.local.utils.timecols import format_time, parse_time_header, time_columns, unit_factor

#: The layers KinOpt reads, and whether their rows are sites.
LAYERS = {"protein": False, "phospho": True}
#: Folder for the results inside the study (PhosKinTime leaves folders named ``results*`` out of a study's files).
RESULTS_FOLDER = "results_kinopt"
#: Optional KinOpt settings in the study folder (a ``[kinopt]`` table).
SETTINGS_FILE = "kinopt.toml"
IDS_INPUT, IDS = "ids_input.csv", "ids.csv"
NETWORK_REFERENCE = "network_reference.json"
_KEY = ["protein", "gene", "residue", "position", "ptm"]
_ID_COLUMNS = {*_KEY, "site", "ptm_id", "condition", "replicate", "state", "sd"}
_DEFAULT_CONDITION = "default"
_SITE = re.compile(r"^([A-Za-z])_?([0-9]+)$")
_ACCESSION = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
_PTM = {"phospho": "phospho", "phosphorylation": "phospho", "phosphorylated": "phospho", "p": "phospho", "ph": "phospho"}
_UNITS = {"s": "s", "sec": "s", "second": "s", "seconds": "s", "min": "min", "minute": "min", "minutes": "min",
          "h": "h", "hr": "h", "hour": "h", "hours": "h"}
_VALUES = {"linear": "linear_fc", "log2fc": "log2_fc", "log2_fold_change": "log2_fc", "linear_intensity": "intensity",
           "log2intensity": "log2_intensity"}


@dataclass
class Study:
    """A study folder read as KinOpt's inputs.

    Attributes:
        folder (Path): The study folder.
        input1 (DataFrame): Column ``entity`` and one column of linear fold changes per time in minutes.
        ids (DataFrame): The id of every ``entity``, in the layout of ``ptmweave map --key entity``.
        network (Path): The ptmweave network folder.
        record (dict): What was read and how it was converted, for run_config.json (no data values).
    """

    folder: Path
    input1: pd.DataFrame
    ids: pd.DataFrame
    network: Path
    record: dict


def _text(value) -> str:
    return "" if blank(value) or str(value).strip() in ("nan", "None", "NaN") else str(value).strip()


def _label(value) -> str:
    return _text(value).lower().replace(" ", "_")


def _toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise InputError(f"study: cannot read {path}: {exc}") from None


def _inside(root: Path, value, what: str) -> Path:
    path = (root / str(value)).resolve()
    if root not in (path, *path.parents):
        raise InputError(f"study: [study] {what} = {value!r} points outside the study folder")
    if not path.exists():
        raise InputError(f"study: [study] {what} = {value!r}: {path} not found")
    return path


def _sources(root: Path, st: dict) -> tuple[dict, Path | None]:
    """``{layer: (sheet, where, named, bundle)}`` from the mechanism's ``[[observables]]``, else the sheets named as the
    layers. ``bundle`` is the ``bundle`` value of a layer read from a ptmcurve bundle, else None."""
    default = {layer: (layer, {}, False, None) for layer in LAYERS}
    path = _inside(root, st["mechanism"], "mechanism") if "mechanism" in st else root / "mechanism.toml"
    if not path.is_file():
        return default, None
    entries = _toml(path).get("observables")
    if not entries:
        return default, path
    out = {}
    for e in entries:
        layer = e.get("layer")
        if layer not in LAYERS:
            continue  # the mRNA layer is not KinOpt's
        if layer in out:
            raise InputError(f"study: {path.name} [[observables]] names the layer {layer!r} twice")
        if "bundle" in e and "sheet" in e:
            raise InputError(f"study: {path.name} [[observables]] layer {layer!r}: sheet and bundle; a layer has one source")
        where = e.get("where", {})
        if not isinstance(where, dict):
            raise InputError(f"study: {path.name} [[observables]] {layer}: where must be a table")
        out[layer] = (e.get("sheet", layer), where, "sheet" in e, e.get("bundle"))
    return out, path


def _declaration(label: str, meta: dict, config: dict, first: str = "the meta sheet") -> dict:
    """time_unit, value_type and baseline of a sheet from its meta row and ``[study.sources]``, which must agree.

    ``first`` names the place of ``meta`` in the messages (a bundle's ``metadata.json``)."""
    def unit(v):
        name = _UNITS.get(str(v).strip().lower())
        if name is None:
            raise InputError(f"study: {label}: unknown time_unit {v!r}; one of min, h, s")
        return name

    def values(v):
        name = str(v).strip().lower()
        try:
            return value_type_name(_VALUES.get(name, name))
        except InputError as exc:
            raise InputError(f"study: {label}: {exc}") from None

    def baseline(v):
        if str(v).strip().lower() == "first":
            return "first"
        t = parse_time_header(v)
        if t is None:
            raise InputError(f"study: {label}: baseline {v!r} is not a time or \"first\"")
        return t

    out = {}
    for key, read in (("time_unit", unit), ("value_type", values), ("baseline", baseline)):
        given = [(place, read(d[key])) for place, d in ((first, meta), ("[study.sources]", config))
                 if _text(d.get(key))]
        if len(given) == 2 and given[0][1] != given[1][1]:
            raise InputError(f"study: {label}: {key} is {given[0][1]!r} in the meta sheet and {given[1][1]!r} in "
                             "[study.sources]")
        out[key] = given[0][1] if given else None
        if not given and key != "baseline":
            raise InputError(f"study: {label}: no {key} declared ({first}, or [study.sources] in config.toml)")
    if out["value_type"].endswith("intensity") and out["baseline"] is None:
        raise InputError(f"study: {label}: value_type {out['value_type']} needs a baseline (a time, or \"first\")")
    return out


def _sheet(book: pd.ExcelFile, name: str) -> pd.DataFrame:
    # header=None: pandas would rename a repeated time 5 to 5.1
    df = pd.read_excel(book, sheet_name=name, header=None, dtype=object)
    if df.empty:
        raise InputError(f"study: sheet {name!r} is empty")
    head, df = df.iloc[0], df.iloc[1:]
    empty = [i for i, h in enumerate(head) if not _text(h)]
    if df.iloc[:, empty].notna().any(axis=None):
        raise InputError(f"study: sheet {name!r} has values in a column without a header")
    keep = [i for i in range(len(head)) if i not in empty]
    df = df.iloc[:, keep]
    df.columns = [_label(head.iloc[i]) if _label(head.iloc[i]) in _ID_COLUMNS else _text(head.iloc[i]) for i in keep]
    df = df.assign(_row=df.index + 1)  # the row number a spreadsheet shows
    return df[df.drop(columns="_row").notna().any(axis=1)].reset_index(drop=True)


def _meta(book: pd.ExcelFile) -> dict:
    if "meta" not in book.sheet_names:
        return {}
    df = pd.read_excel(book, sheet_name="meta", dtype=object)
    df.columns = [_label(c) for c in df.columns]
    if "sheet" not in df.columns:
        raise InputError("study: the meta sheet needs a 'sheet' column")
    out = {}
    for row in df.to_dict("records"):
        name = _text(row["sheet"])
        if name in out:
            raise InputError(f"study: the meta sheet declares the sheet {name!r} twice")
        if name:
            out[name] = row
    return out


def _id_table(root: Path) -> dict | None:
    """``{(protein, gene, residue, position, ptm): entry}`` of ``phoskintime study map``'s files, or None without them."""
    given, mapped = root / IDS_INPUT, root / IDS
    if not given.is_file() and not mapped.is_file():
        return None
    again = f"run phoskintime study map {root}"
    if not (given.is_file() and mapped.is_file()):
        raise InputError(f"{root}: {IDS_INPUT} and {IDS} go together; {again}")
    keys = pd.read_csv(given, dtype=str, keep_default_na=False)
    ids = pd.read_csv(mapped, dtype=str, keep_default_na=False)
    if list(keys.columns) != _KEY:
        raise InputError(f"study: {IDS_INPUT} has the columns {list(keys.columns)}, expected {_KEY}; {again}")
    if "input_row" not in ids.columns or [str(i) for i in range(1, len(keys) + 1)] != list(ids["input_row"]):
        raise InputError(f"study: {IDS} is not the output of ptmweave map for {IDS_INPUT}; {again}")
    ids["key"] = [json.dumps(list(k)) for k in keys.itertuples(index=False, name=None)]
    _, table = read_ids(ids)
    return {tuple(json.loads(k)): entry for k, entry in table.items()}


def _agree(given: str, protein, residue, position, ptm) -> bool:
    """Whether the readable columns a row fills in say the same as its ``ptm_id``."""
    try:
        acc, res, pos, kind = parse_id(given)
    except InputError:
        return True  # reported as not canonical
    phospho = not ptm or (_PTM.get(ptm.lower()) == "phospho") == (kind == "phospho")
    return protein == acc and residue in ("", res or "") and position in ("", str(pos or "")) and phospho


def _check_entities(root: Path, table: dict, sheets: list) -> None:
    """Refuse an ids table that does not list the entities of the sheets KinOpt reads (phoskintime's rule and words).

    A listed protein that neither sheet has may belong to the mRNA sheet, which KinOpt does not read; a listed site
    can only come from the phospho sheet.
    """
    want = set().union(*sheets)
    new, gone = sorted(want - set(table)), sorted(k for k in set(table) - want if any(k[2:]))
    if new or gone:
        raise InputError(f"{root / IDS_INPUT} does not list the data's entities ({len(new)} new, {len(gone)} gone, e.g. "
                         f"{(new or gone)[0]}); run phoskintime study map {root}")


def _entity(row: dict, site: bool, table: dict | None, where: str, seen: set) -> dict:
    """The id of one row: ``ptm_id``, else ids.csv, else the accession in ``protein``. Never guessed."""
    residue, position = _text(row.get("residue")).upper(), _text(row.get("position"))
    if _text(row.get("site")):
        m = _SITE.match(_text(row["site"]))
        if m is None and site and not _text(row.get("ptm_id")):
            raise InputError(f"study: {where}: site {row['site']!r} is not like S15 or S_15")
        residue, position = (m[1].upper(), m[2]) if m else ("", "")
    number = parse_time_header(position)
    if number is not None and number.is_integer():
        position = str(int(number))
    protein, gene, ptm = (_text(row.get(c)) for c in ("protein", "gene", "ptm"))
    key = (protein, gene, residue, position, ptm) if site else (protein, gene, "", "", "")
    label = " ".join(k for k in key if k)
    readable = None
    if _ACCESSION.match(protein):
        name = _PTM.get(ptm.lower(), ptm.lower())
        readable = f"{protein}-{residue}-{position}-{name}" if site else protein
    given = _text(row.get("ptm_id"))
    if given:
        if readable is not None and not _agree(given, protein, residue, position, ptm):
            raise InputError(f"study: {where}: ptm_id {given!r} and the readable columns ({readable}) disagree")
        cid = label = given
    elif table is not None:
        seen.add(key)
        entry = table.get(key, {"id": None, "status": "unknown", "reason": None})  # refused by _check_entities
        if entry["id"] is None:
            return {"label": label, "id": None, "gene": gene, "status": entry["status"], "reason": entry["reason"] or ""}
        cid, gene = entry["id"], entry["gene"] or gene
    elif readable is not None:
        cid = label = readable
    elif site and _ISOFORM.match(protein):
        return {"label": label, "id": None, "gene": gene, "status": "isoform", "reason": "site on a numbered isoform"}
    else:
        raise InputError(f"study: {where}: {protein or 'the row'!r} is not a UniProt accession and the study has no {IDS}; "
                         "run `phoskintime study map` (KinOpt does not resolve gene symbols)")
    try:
        is_site = parse_id(cid)[1] is not None
    except InputError as exc:
        raise InputError(f"study: {where}: {exc}") from None
    if is_site != site:
        raise InputError(f"study: {where}: {cid!r} is a {'site' if is_site else 'protein'} id in a "
                         f"{'site' if site else 'protein'} sheet")
    return {"label": label, "id": cid, "gene": gene, "status": "ok", "reason": ""}


def _filter(df: pd.DataFrame, where: dict, sheet: str) -> pd.DataFrame:
    for column, wanted in where.items():
        c = _label(column)
        if c not in df.columns:
            raise InputError(f"study: [[observables]] where names the column {column!r}, which sheet {sheet!r} does not have")
        name = (lambda v: _PTM.get(_text(v).lower(), _text(v).lower())) if c == "ptm" else _text
        df = df[df[c].map(name).isin([name(w) for w in (wanted if isinstance(wanted, list) else [wanted])])]
    return df


def _fold_changes(x: np.ndarray, times: list, decl: dict, sheet: str) -> tuple[np.ndarray, np.ndarray]:
    """Linear fold changes of every row, and which rows have a non-zero value at their baseline."""
    out = np.exp2(x) if decl["value_type"].startswith("log2") else x.copy()
    usable = np.ones(len(x), dtype=bool)
    if decl["value_type"].endswith("intensity"):
        if decl["baseline"] == "first":  # each series' earliest measured time
            at = np.isfinite(out).argmax(axis=1)
        else:
            hit = np.flatnonzero(np.isclose(times, decl["baseline"]))
            if not len(hit):
                raise InputError(f"study: sheet {sheet!r}: the baseline {decl['baseline']:g} is not one of its times")
            at = np.full(len(out), hit[0])
        base = out[np.arange(len(out)), at]
        usable = np.isfinite(base) & (base != 0)
        out[usable] /= base[usable, None]
    if (out[usable] < 0).any():
        raise InputError(f"study: sheet {sheet!r}: value_type {decl['value_type']} cannot have negative values; log2 fold "
                         "changes are log2_fc")
    if np.isinf(out[usable]).any():
        raise InputError(f"study: sheet {sheet!r}: value_type {decl['value_type']} overflows; are the values on a log2 scale?")
    return out, usable


def _layer(book, sheet: str, where: dict, site: bool, decl: dict, table, seen: set) -> tuple[pd.DataFrame, list, list]:
    """The rows of one sheet as linear fold changes: ``(rows, times in minutes, series without a baseline)``."""
    df = _sheet(book, sheet)
    if "protein" not in df.columns and "ptm_id" not in df.columns:
        df = df.rename(columns={df.columns[0]: "protein"})
    if df.columns.duplicated().any():
        raise InputError(f"study: sheet {sheet!r} has the column {df.columns[df.columns.duplicated()][0]!r} twice")
    if "site" in df.columns and {"residue", "position"} & set(df.columns):
        raise InputError(f"study: sheet {sheet!r}: give a site as 'site' or as 'residue' and 'position', not both")
    headers = [c for c in df.columns if c not in _ID_COLUMNS and c != "_row"]
    other = [c for c in headers if parse_time_header(c) is None]
    try:
        labels = time_columns(sorted((c for c in headers if c not in other), key=float) + other, what=f"study: sheet {sheet!r}")
    except ValueError as exc:
        raise InputError(str(exc)) from None
    if other:
        raise InputError(f"study: sheet {sheet!r}: the columns {other} are neither id columns nor times")
    df = _filter(df, where, sheet).reset_index(drop=True)
    entities = pd.DataFrame([_entity(r, site, table, f"sheet {sheet!r} row {r['_row']}", seen) for r in df.to_dict("records")],
                            columns=["label", "id", "gene", "status", "reason"])
    for c in ("condition", "replicate", "state"):
        entities[c] = df[c].map(_text) if c in df.columns else ""
    entities["condition"] = entities["condition"].replace("", _DEFAULT_CONDITION)
    named = entities[entities["id"].notna() & (entities["label"] != entities["id"])]  # the ids from ids.csv
    several = named.groupby("id")["label"].nunique()
    if (several > 1).any():
        cid = several.index[several > 1][0]
        raise InputError(f"study: sheet {sheet!r}: {', '.join(sorted(set(named.loc[named['id'] == cid, 'label'])))} are the "
                         f"same entity, {cid}; keep one, or give them as replicates of one entity")
    raw = df[labels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    bad = df[labels].map(lambda v: bool(_text(v))).to_numpy() & np.isnan(raw)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise InputError(f"study: sheet {sheet!r} row {df['_row'].iloc[i]}: {df[labels].iat[i, j]!r} is not a number")
    values, usable = _fold_changes(raw, [float(c) for c in labels], decl, sheet)
    factor = unit_factor(decl["time_unit"])
    minutes = [float(c) * factor for c in labels]
    rows = pd.concat([entities, pd.DataFrame(values, columns=minutes)], axis=1)
    return rows, minutes, usable


def _one_series(rows: pd.DataFrame, minutes: list, sheet: str) -> pd.DataFrame:
    """The mean over the replicates of each entity, in the sheet's order."""
    ok = rows[rows["id"].notna()]
    states = ok.groupby("id")["state"].nunique()
    if (states > 1).any():
        raise InputError(f"study: sheet {sheet!r}: {states.index[states > 1][0]} has several states; KinOpt fits one series "
                         "per entity (select one with [[observables]] where)")
    if ok.duplicated(["id", "replicate"]).any():
        r = ok[ok.duplicated(["id", "replicate"])].iloc[0]
        raise InputError(f"study: sheet {sheet!r}: {r['id']} has several rows with the same condition and replicate; give a "
                         "replicate column")
    if ok["replicate"].ne("").any() and ok["replicate"].eq("").any():
        raise InputError(f"study: sheet {sheet!r}: some rows have a replicate and some do not")
    rows = rows.assign(entity=rows["id"].where(rows["id"].notna(), rows["label"]))
    first = rows.drop_duplicates("entity")[["entity", "label", "id", "gene", "status", "reason"]].set_index("entity")
    return first.join(rows.groupby("entity", sort=False)[minutes].mean()).reset_index()


def _network(root: Path, st: dict) -> tuple[Path, dict]:
    value = st.get("network", "network")
    if str(value).strip().lower() == "none" or ("network" not in st and not (root / "network").is_dir()):
        raise InputError("study: it has no network; KinOpt needs the kinases of each site (a ptmweave network folder)")
    folder = _inside(root, value, "network")
    path = folder / NETWORK_REFERENCE
    reference = {}
    if path.is_file():
        try:
            reference = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise InputError(f"study: cannot read {path}: {exc}") from None
    build = st.get("network_build") or reference.get("build")
    if not any((folder / f"edges.{ext}").is_file() for ext in ("parquet", "csv")):
        how = f"build it in {root} with: {build}" if build else "and the study gives no command to build it"
        raise InputError(f"study: the network's tables are not in {folder}; {how} (KinOpt never runs this command)")
    changed = [n for n, h in (reference.get("files_sha256") or {}).items()
               if not (folder / n).is_file() or sha256(folder / n) != h]
    if changed:
        raise InputError(f"study: {', '.join(sorted(changed))} in {folder} differ from {NETWORK_REFERENCE}")
    return folder, {"folder": folder.relative_to(root).as_posix(), "storage": st.get("network_storage", "copy")}


class _NoBook:
    """The xlsx of a study whose layers all come from ptmcurve bundles: no sheets."""
    sheet_names: list = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


#: ptmcurve bundle formats KinOpt reads (ptmcurve 0.4.0 writes 2, 0.5.0 writes 3), as PhosKinTime 0.7.2.
BUNDLE_FORMATS = (2, 3)


def _bundle_folder(root: Path, value, layer: str) -> Path:
    path = (root / str(value)).resolve()
    if not path.is_relative_to(root):
        raise InputError(f"study: [[observables]] {layer} bundle = {value!r} points outside the study folder")
    if not path.is_dir():
        raise InputError(f"study: [[observables]] {layer} bundle = {value!r}: {path} not found")
    return path


def _numbered_isoform(text) -> str | None:
    """The entity written as a numbered isoform ``ACC-n`` (``ACC-1`` too, ``sp|ACC-n|NAME`` and ``ACC-n|NAME``), or None."""
    word = _text(text).split(" ")[0]
    parts = word.split("|")
    word = parts[1] if len(parts) == 3 and parts[0] in ("sp", "tr") else parts[0]
    acc, _, iso = word.rpartition("-")
    return word if acc and iso.isdigit() and _ACCESSION.match(acc) else None


def _is_protein_id(text) -> bool:
    try:
        return parse_id(text)[1] is None
    except InputError:
        return False


def _bundle_ids(folder: Path, obs: pd.DataFrame, meta: dict, site: bool, label: str) -> tuple[dict, dict, str]:
    """``({site_id: canonical id or None}, {site_id: (status, reason)} of those without one, where they were read)``."""
    sids = list(pd.unique(obs["site_id"]))
    missing = {}
    if "ptm_id" in obs.columns:  # format 3
        col = "ptm_id" if site else "protein"
        per = obs.groupby("site_id", sort=False)[col].agg(lambda v: sorted({_text(x) for x in v}))
        unresolved = (meta.get("identifiers") or {}).get("unresolved") or {}
        why = ", ".join(f"{k} {v}" for k, v in sorted(unresolved.items())) or "not stated"
        out = {}
        for sid in sids:
            vals = [v for v in per[sid] if v]
            if len(vals) > 1:
                raise InputError(f"study: {label}: site_id {sid!r} has several {col} values {vals}")
            if not vals and not site and _is_protein_id(sid):
                vals = [sid]  # a protein layer keyed on its accession
            out[sid] = vals[0] if vals else None
            if out[sid] is None:
                missing[sid] = ("unresolved", f"no {col} in the bundle (metadata.json identifiers.unresolved: {why})")
        seen = {}
        for sid, cid in out.items():
            if cid is not None and cid in seen:
                raise InputError(f"study: {label}: site_ids {seen[cid]!r} and {sid!r} share {col} {cid!r} (multiplicity "
                                 "variants); keep one of them in ptmcurve's input")
            seen.setdefault(cid, sid)
        return out, missing, "ptm_id"
    path = folder / IDS
    if path.is_file():  # format 2 with ptmweave map --key site_id
        t = pd.read_csv(path, dtype=str, keep_default_na=False)
        need = {"site_id", "id", "status", "reason"}
        if need - set(t.columns):
            raise InputError(f"study: {label}: {IDS} lacks {sorted(need - set(t.columns))}; it is ptmweave map --key site_id "
                             "output (ptmweave >= 0.2.1)")
        unknown = sorted(set(t["status"]) - set(STATUSES))
        if unknown:
            raise InputError(f"study: {label} {IDS}: ptmweave status {unknown[0]!r} is not part of the id contract (known: "
                             f"{', '.join(STATUSES)})")
        dup = sorted(t.loc[t["site_id"].duplicated(), "site_id"])
        absent, extra = sorted(set(sids) - set(t["site_id"])), sorted(set(t["site_id"]) - set(sids))
        if dup or absent or extra:
            raise InputError(f"study: {label}: {IDS} must list every site_id of observations.csv once ({len(absent)} "
                             f"missing, {len(extra)} not in the data, {len(dup)} repeated; e.g. {(absent or extra or dup)[0]!r})")
        if site and "input" not in t.columns:
            raise InputError(f"study: {label}: {IDS} lacks the column input (the entity as written), needed to find sites "
                             "on numbered isoforms; it is ptmweave map --key site_id output (ptmweave >= 0.2.1)")
        out = {}
        for r in t.itertuples(index=False):
            ok = r.status == "ok" and _text(r.id)
            iso = _numbered_isoform(getattr(r, "input", "")) if site and ok else None
            out[r.site_id] = _text(r.id) if ok and not iso else None
            if iso:
                missing[r.site_id] = ("isoform", f"site on numbered isoform {iso}: -1 need not be the canonical sequence, "
                                                 "so it has no canonical id (as ptmcurve 0.5.0)")
            elif not ok:
                missing[r.site_id] = (r.status, _text(r.reason))
        return out, missing, IDS
    return {sid: sid for sid in sids}, missing, "site_id"


def _bundle_reference(folder: Path, meta: dict, label: str):
    """The reference time of the bundle's fold changes and where it was read: ``contrasts.csv`` ``ref_time``, else
    ``metadata.json`` ``statistics.ref_time`` (null: ``"first"``), else ``(None, None)``. ``series.csv`` is never read."""
    con = folder / "contrasts.csv"
    if con.is_file():
        c = pd.read_csv(con, usecols=["site_id", "condition", "ref_time"], dtype={"site_id": str, "condition": str},
                        keep_default_na=False)
        c["ref_time"] = pd.to_numeric(c["ref_time"], errors="coerce")
        per = c.groupby(["site_id", "condition"])["ref_time"].agg(["nunique", "first"])
        if (per["nunique"] > 1).any():
            raise InputError(f"study: {label}: contrasts.csv gives a series several ref_time values")
        times = set(per["first"].astype(float))
        if len(times) > 1:  # PhosKinTime takes one per series; one KinOpt fit has one reference time
            raise InputError(f"study: {label}: contrasts.csv gives the series different reference times "
                             f"({', '.join(f'{x:g}' for x in sorted(times))}); KinOpt fits one reference time")
        return float(times.pop()), "contrasts.csv"
    stats = meta.get("statistics")
    if isinstance(stats, dict) and "ref_time" in stats:
        rt = stats["ref_time"]
        return ("first" if rt is None else float(rt)), "metadata.json statistics.ref_time"
    return None, None


def _bundle_layer(folder: Path, value: str, site: bool, where: dict, config: dict):
    """The raw observations of a ptmcurve bundle (``used = true``) as one layer, by PhosKinTime 0.7.2's rules
    (``read_ptmcurve``): ``(declaration, rows, times in minutes, series without a baseline, record, files read)``.

    The rows are those `_layer` makes of a sheet: one per series (entity, condition, replicate), linear fold changes.
    The smooth curves (``curves.csv``) and ``series.csv`` are not read; ``sigma`` and ``noise_sd`` are not used.
    """
    label = f"bundle {value}"
    obs_path, meta_path = folder / "observations.csv", folder / "metadata.json"
    for f in (obs_path, meta_path):
        if not f.is_file():
            raise InputError(f"study: {label}: {f.name} not found")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"study: {label}: cannot read metadata.json: {exc}") from None
    if meta.get("format_version") not in BUNDLE_FORMATS:
        raise InputError(f"study: {label}: format_version {meta.get('format_version')!r}; KinOpt reads ptmcurve bundle "
                         f"formats {', '.join(map(str, BUNDLE_FORMATS))} (ptmcurve 0.4.0–0.5.x)")
    ds = meta.get("dataset") or {}
    declared = {"time_unit": ds.get("time_unit"), "value_type": ds.get("value_type")}
    ref, ref_from = _bundle_reference(folder, meta, label)
    if ref is not None:
        declared["baseline"] = ref
    decl = _declaration(label, declared, config, first="metadata.json")
    obs = pd.read_csv(obs_path, dtype={"site_id": str, "condition": str, "replicate": str, "tech_replicate": str},
                      keep_default_na=False)
    need = {"site_id", "condition", "replicate", "time", "value", "used"}
    if need - set(obs.columns):
        raise InputError(f"study: {label}: observations.csv lacks {sorted(need - set(obs.columns))}")
    n_all = len(obs)
    used = obs["used"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    obs = obs.loc[used].reset_index(drop=True)
    id_of, missing, ids_from = _bundle_ids(folder, obs, meta, site, label)
    gone = obs["site_id"].isin(list(missing)).to_numpy()
    bad = sorted({c for c in id_of.values() if c is not None and not _canonical(c)})
    if bad:
        hint = {"site_id": "a format 2 bundle has no ptm_id: put ids.csv (ptmweave map --key site_id) in the bundle folder, "
                           "or smooth again with ptmcurve >= 0.5.0 (format 3)",
                IDS: f"fix {IDS}", "ptm_id": "fix the bundle's ptm_id"}[ids_from]
        raise InputError(f"study: {label}: {len(bad)} id(s) from {ids_from} are not canonical ids (e.g. {bad[0]!r}); {hint}")
    obs = obs.loc[~gone].reset_index(drop=True)  # left out, and listed in the record (site_ids_without_id)
    other = sorted({id_of[s] for s in obs["site_id"] if (parse_id(id_of[s])[1] is not None) != site})
    if other:  # a bundle feeds one layer: rows of the other kind would be lost without a word
        raise InputError(f"study: {label}: {len(other)} {'protein ids' if site else 'site ids'} in a bundle of a "
                         f"{'site' if site else 'protein'} layer (e.g. {other[0]!r}); a bundle holds one kind")
    obs = obs.assign(id=[id_of[s] for s in obs["site_id"]], ptm=[parse_id(id_of[s])[3] or "" for s in obs["site_id"]])
    obs = _filter(obs, where, label).reset_index(drop=True)
    tech = obs["tech_replicate"].map(_text) if "tech_replicate" in obs.columns else pd.Series([""] * len(obs))
    obs["replicate"] = [f"{r}.{t}" if t else r for r, t in zip(obs["replicate"].map(_text), tech)]
    obs["condition"] = obs["condition"].map(_text).replace("", _DEFAULT_CONDITION)
    obs["time"] = pd.to_numeric(obs["time"], errors="coerce")
    obs["value"] = pd.to_numeric(obs["value"], errors="coerce")
    obs = obs.dropna(subset=["time", "value"])
    obs["label"] = obs["id"]
    keys = ["label", "condition", "replicate"]
    twice = obs[obs.duplicated([*keys, "time"])]
    if len(twice):
        r = twice.iloc[0]
        raise InputError(f"study: {label}: {r['label']} has several values at time {r['time']:g} in condition "
                         f"{r['condition']!r} replicate {r['replicate']!r}")
    wide = obs.pivot(index=keys, columns="time", values="value")
    order = list(dict.fromkeys(zip(*(obs[k] for k in keys))))
    wide = wide.reindex(pd.MultiIndex.from_tuples(order, names=keys))
    times = sorted(float(t) for t in wide.columns)
    wide = wide[times].reset_index()
    entities = pd.DataFrame({"label": wide["label"], "id": wide["label"], "gene": "", "status": "ok", "reason": "",
                             "condition": wide["condition"], "replicate": wide["replicate"], "state": ""})
    values, usable = _fold_changes(wide[times].to_numpy(dtype=np.float64), times, decl, label)
    factor = unit_factor(decl["time_unit"])
    minutes = [t * factor for t in times]
    rows = pd.concat([entities, pd.DataFrame(values, columns=minutes)], axis=1)
    sigma = pd.to_numeric(obs.get("sigma", pd.Series(dtype=float)), errors="coerce")
    record = {"bundle": str(value), "package_version": meta.get("version"), "format_version": meta.get("format_version"),
              "rows": int(n_all), "rows_used": int(used.sum()), "rows_layer": int(len(obs)), "tech_replicates": bool(any(tech)),
              "sigma_present": bool(np.isfinite(sigma).any()), "sigma_used": False,
              "noise_sd_present": "noise_sd" in obs.columns, "curves_read": False, "series_baseline_read": False,
              "reference_time_from": ref_from, "ids_from": ids_from, "rows_without_id": int(gone.sum()),
              "site_ids_without_id": sorted(missing), "identifiers": meta.get("identifiers")}
    files = [f for f in (obs_path, meta_path, folder / "contrasts.csv", folder / IDS) if f.is_file()]
    return decl, rows, minutes, usable, record, files


def _canonical(text) -> bool:
    try:
        parse_id(text)
    except InputError:
        return False
    return True


def read_study(folder, condition=None) -> Study:
    """Read a study folder.

    Args:
        folder (str | Path): The study folder (or its config.toml).
        condition (str | None): The condition to fit; needed when the data have several.

    Returns:
        Study: The run's input tables and the record of how they were made.

    Raises:
        InputError: Anything missing, undeclared or ambiguous; the message names the sheet or the key.
    """
    root = Path(folder).expanduser().resolve()
    root = root.parent if root.is_file() else root
    config = root / "config.toml"
    if not config.is_file():
        raise InputError(f"study: {root} is not a study folder (no config.toml)")
    st = _toml(config).get("study")
    if not isinstance(st, dict):
        raise InputError(f"study: {config} has no [study] table (`phoskintime study init` writes one)")
    sources, mechanism = _sources(root, st)
    data = _inside(root, st["data"], "data") if "data" in st else root / "data.xlsx"
    if not data.is_file() and (any(s[3] is None for s in sources.values()) or "data" in st):
        raise InputError(f"study: {root} has no data.xlsx")
    network, network_record = _network(root, st)
    table, declared = _id_table(root), st.get("sources") or {}
    layers, seen, bundle_files = {}, {}, []
    for layer, (_, where, _, value) in sources.items():
        if value is not None:
            names = pd.ExcelFile(data).sheet_names if data.is_file() else []
            if layer in names:
                raise InputError(f"study: layer {layer!r}: bundle {value!r} and a sheet {layer!r} in {data.name}; one source "
                                 "per layer (rename or remove the sheet)")
            folder = _bundle_folder(root, value, layer)
            decl, *rest, files = _bundle_layer(folder, str(value), LAYERS[layer], where, declared.get(str(value)) or {})
            layers[layer] = (f"bundle {value}", decl, *rest)
            bundle_files += files
    with (pd.ExcelFile(data) if data.is_file() else _NoBook()) as book:
        meta = _meta(book)
        for layer, (sheet, where, named, value) in sources.items():
            if value is not None:
                continue
            if sheet not in book.sheet_names:
                if named:
                    raise InputError(f"study: {data.name} has no sheet {sheet!r}, which feeds the layer {layer!r}")
                continue
            decl = _declaration(f"sheet {sheet!r}", meta.get(sheet, {}), declared.get(sheet) or {})
            layers[layer] = (sheet, decl, *_layer(book, sheet, where, LAYERS[layer], decl, table,
                                                      seen.setdefault(sheet, set())))
    layers = {layer: layers[layer] for layer in sources if layer in layers}  # the mechanism's order, bundles included
    if table is not None:
        _check_entities(root, table, list(seen.values()))
    if "phospho" not in layers:
        raise InputError("study: no phospho sheet; KinOpt fits phosphorylation sites")

    conditions = sorted({c for v in layers.values() for c in v[2]["condition"]})
    if condition is None:
        if len(conditions) > 1:
            raise InputError(f"study: the data have several conditions ({', '.join(conditions)}); choose one with --condition")
        condition = conditions[0] if conditions else _DEFAULT_CONDITION
    parts, record_layers, times = [], {}, {}
    for layer, (sheet, decl, rows, minutes, usable, *_) in layers.items():
        chosen = (rows["condition"] == condition).to_numpy()
        if not chosen.any():
            raise InputError(f"study: sheet {sheet!r} has no rows of the condition {condition!r} (it has "
                             f"{', '.join(sorted(set(rows['condition']))) or 'no rows'})")
        lost = rows[chosen & ~usable & rows["id"].notna()]
        rows = rows[chosen & usable]
        # A column without a value in this condition is not one of its times.
        times[sheet] = [t for t in minutes if rows[t].notna().any()]
        rows = rows.drop(columns=[t for t in minutes if t not in times[sheet]])
        parts.append(_one_series(rows, times[sheet], sheet))
        record_layers[layer] = {
            **({"sheet": None, "bundle": layers[layer][5]} if sources[layer][3] is not None else {"sheet": sheet}), **decl, "times_min": times[sheet], "rows": int(chosen.sum()), "entities": len(parts[-1]),
            "replicates": sorted(set(rows["replicate"]) - {""}),
            "series_without_baseline": [" ".join(x for x in (r.id, r.replicate) if x) for r in lost.itertuples()]}
    (first, grid), *others = times.items()
    for sheet, t in others:
        if len(t) != len(grid) or not np.allclose(t, grid, rtol=1e-9, atol=1e-12):
            def show(ts):
                return ", ".join(f"{x:g}" for x in ts)
            raise InputError(f"study: the times differ: sheet {first!r} has {show(grid)} min and sheet {sheet!r} has {show(t)} "
                             "min. KinOpt fits both together on one set of times and does not interpolate; give both sheets "
                             "the same times, or run KinOpt with separate files")
    # The time at which the data are 1: the sites' declared baseline, else the first time.
    reference = layers["phospho"][1]
    reference = grid[0] if reference["baseline"] in (None, "first") else \
        reference["baseline"] * unit_factor(reference["time_unit"])
    drive = find_drive(_toml(mechanism).get("inputs"), reference) if mechanism else None
    parts = [p.rename(columns=dict(zip(t, map(format_time, grid)))) for p, t in zip(parts, times.values())]
    both = pd.concat(parts, ignore_index=True)
    split = [(None,) * 4 if blank(i) else parse_id(i) for i in both["id"]]
    ids = pd.DataFrame({"entity": both["entity"], "input_row": range(1, len(both) + 1), "input": both["label"],
                        "id": both["id"], "accession": [s[0] for s in split], "gene": both["gene"],
                        "residue": [s[1] for s in split], "position": [s[2] for s in split], "ptm": [s[3] for s in split],
                        "status": both["status"], "reason": both["reason"]}).astype({"position": "Int64"})
    files = [config, *([data] if data.is_file() else []), *bundle_files, *([mechanism] if mechanism else []), *([root / IDS_INPUT, root / IDS] if table is not None else [])]
    files += [p for p in [root / SETTINGS_FILE] if p.is_file()]
    record = {"name": str(st.get("name") or root.name), "folder": str(root), "condition": condition,
              "conditions": conditions, "layers": record_layers, "replicates": "mean of the linear fold changes",
              "ids_from": f"ptm_id, then {IDS}" if table is not None else "ptm_id, then the accession in protein",
              "kinase_drive": drive, "network": network_record, "files_sha256": {p.relative_to(root).as_posix(): sha256(p) for p in files}}
    return Study(root, both[["entity", *map(format_time, grid)]], ids, network, record)


def write_study_inputs(study: Study, folder) -> dict:
    """Write a study's ``input1.csv`` and ``ids.csv`` into ``folder``.

    Args:
        study (Study): `read_study`'s result.
        folder (str | Path): Folder to write (created).

    Returns:
        dict: The settings of a RunConfig that read them: ``input1``, ``ids``, ``network``, ``time_unit``,
        ``value_type`` and ``baseline``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    study.input1.to_csv(folder / "input1.csv", index=False)
    study.ids.to_csv(folder / "ids.csv", index=False)
    return {"input1": folder / "input1.csv", "ids": folder / "ids.csv", "network": study.network, "time_unit": "min",
            "value_type": "linear_fc", "baseline": None}
