"""Canonical ids: reading ``ids.csv`` of ``ptmweave map --key`` and forming site ids.

A protein's id is its UniProt accession (``P04637``), a site's is ``ACCESSION-RESIDUE-POSITION-PTM``
(``P04637-S-15-phospho``). KinOpt resolves nothing itself and never guesses: what ptmweave did not resolve is listed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

#: Columns of ``ptmweave map``'s output; any other (first) column is the user's key.
IDS_COLUMNS = ("input_row", "input", "id", "accession", "gene", "residue", "position", "ptm", "status", "reason")
#: Statuses of ``ptmweave map`` 0.3.
STATUSES = ("ok", "unknown", "isoform", "ambiguous_gene", "residue_mismatch")
#: Key column written by ``kinopt entities``, joined to input1's GeneID and Psite.
ENTITY_KEY = "entity"
_SITE_ID = re.compile(r"^([A-Z0-9]+)-([A-Z])-([1-9][0-9]*)-([a-z]+)$")
_PROTEIN_ID = re.compile(r"^[A-Z0-9]+$")
_PSITE = re.compile(r"^([A-Za-z])_?([1-9][0-9]*)$")
_ISOFORM = re.compile(r"^(?:sp\||tr\|)?([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})-[0-9]+$")


class InputError(ValueError):
    """An input file breaks its contract."""


def blank(value) -> bool:
    """True for None, NaN and empty text."""
    return value is None or value is pd.NA or (isinstance(value, float) and value != value) or not str(value).strip()


def parse_psite(psite):
    """``(residue, position)`` of a site label ``S_15`` or ``S15``, or None."""
    m = None if blank(psite) else _PSITE.match(str(psite).strip())
    return (m[1].upper(), int(m[2])) if m else None


def parse_id(text):
    """``(accession, residue, position, ptm)`` of a canonical id (residue, position and ptm None for a protein).

    Raises:
        InputError: Not a canonical id.
    """
    m = _SITE_ID.match(str(text))
    if m:
        return m[1], m[2], int(m[3]), m[4]
    if _PROTEIN_ID.match(str(text)):
        return str(text), None, None, None
    raise InputError(f"{text!r} is not a canonical id (P04637 or P04637-S-15-phospho)")


def site_id(accession, psite):
    """Canonical id of a phosphosite from its accession and label (``S_15``), or None for a protein row."""
    parsed = parse_psite(psite)
    return None if parsed is None or blank(accession) else f"{accession}-{parsed[0]}-{parsed[1]}-phospho"


def entity_key(gene, psite) -> str:
    """The key ``kinopt entities`` writes: ``GENE`` for a protein, ``GENE|S_15`` for a site (labels as given)."""
    return str(gene).strip() if blank(psite) else f"{str(gene).strip()}|{str(psite).strip()}"


def read_table(source, what, **kw) -> pd.DataFrame:
    """Read a CSV as text (or copy a DataFrame as text), empty cells as ''.

    Raises:
        InputError: The file cannot be read.
    """
    if isinstance(source, pd.DataFrame):
        return source.astype(object).where(source.notna(), "").astype(str)
    try:
        return pd.read_csv(source, dtype=str, keep_default_na=False, **kw)
    except Exception as exc:
        raise InputError(f"{what}: cannot read {Path(source)}: {exc}") from None


def read_ids(source):
    """Read ``ids.csv``, the output of ``ptmweave map <entities> --key <column> -o ids.csv``.

    Args:
        source (str | Path | DataFrame): The file (or its table).

    Returns:
        tuple[str, dict]: The key column's name and, per key, ``{id, accession, gene, status, reason, input}``
        (``id`` None unless the status is ``ok``).

    Raises:
        InputError: No key column, missing columns, a repeated key, an unknown status or an invalid id.
    """
    df = read_table(source, "ids")
    missing = [c for c in ("id", "accession", "gene", "status", "reason") if c not in df.columns]
    if missing:
        raise InputError(f"ids: missing columns {', '.join(missing)}; write the file with `ptmweave map ENTITIES "
                         "--key COLUMN -o ids.csv`")
    keys = [c for c in df.columns if c not in IDS_COLUMNS]
    if len(keys) != 1:
        raise InputError(f"ids: expected one key column besides ptmweave's own, found {keys or 'none'}; run "
                         "`ptmweave map` with --key, so that rows are joined on it and not on their order")
    key = keys[0]
    out = {}
    for row in df.to_dict("records"):
        k, status = row[key].strip(), row["status"].strip()
        if not k:
            raise InputError(f"ids: empty key in column {key!r}")
        if status not in STATUSES:
            raise InputError(f"ids: {k}: unknown status {status!r} (known: {', '.join(STATUSES)})")
        entry = {"id": None, "accession": None, "gene": row["gene"].strip() or None, "status": status,
                 "reason": row["reason"].strip() or None, "input": row.get("input", "").strip() or k}
        if status == "ok":
            acc, residue, _, _ = parse_id(row["id"].strip())
            if row["accession"].strip() != acc:
                raise InputError(f"ids: {k}: id {row['id']} and accession {row['accession']!r} differ")
            if residue and _ISOFORM.match(entry["input"].split(" ")[0]):
                # Written by a ptmweave before 0.3: a site on a numbered isoform has no canonical id.
                entry.update(status="isoform", reason="site on a numbered isoform")
            else:
                entry.update(id=row["id"].strip(), accession=acc)
        if k in out and out[k] != entry:
            raise InputError(f"ids: key {k!r} has two different rows")
        out[k] = entry
    if not out:
        raise InputError("ids: the file has no rows")
    return key, out
