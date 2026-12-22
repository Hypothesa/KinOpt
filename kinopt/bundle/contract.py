"""The run-bundle contract (``contracts/kinopt/1.2``; 1.0 and 1.1 bundles are still checked) and the bundle check.

The contract has the format of phoskintime-vis's ``contracts/<producer>/<version>/``: ``manifest.schema.json``
(JSON Schema 2020-12 for ``manifest.json``) and ``tables.json`` (tables, columns, dtypes, nullability, units). The
check validates a bundle (folder or ``.zip``) in plain Python: the manifest against the schema (the subset of JSON
Schema the contract uses), every listed file's sha256 and size, no unlisted files, and every table against
``tables.json`` (required columns present with their dtypes; non-nullable columns without nulls; extra columns are
allowed within a minor version).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

#: Version of the bundle schema written by this KinOpt version.
BUNDLE_SCHEMA = "1.2"
#: Versions `check_bundle` checks, each against its own contract.
SUPPORTED_SCHEMAS = ("1.0", "1.1", "1.2")
#: Folder of the packaged contract (the published copy is contracts/kinopt/1.2 in the repository).
CONTRACT_DIR = Path(__file__).resolve().parent / "contract" / BUNDLE_SCHEMA


def load_contract(version: str = BUNDLE_SCHEMA) -> dict:
    """Load a packaged contract.

    Args:
        version (str): One of ``SUPPORTED_SCHEMAS``.

    Returns:
        dict: ``tables`` and ``resim`` (from tables.json), ``rules``, ``dtypes`` and ``manifest_schema``.
    """
    folder = CONTRACT_DIR.parent / version
    tables = json.loads((folder / "tables.json").read_text())
    return {**tables, "manifest_schema": json.loads((folder / "manifest.schema.json").read_text())}


# ------------------------------------------------------------------------------ JSON Schema (subset)

_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _is_type(value, name) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[name])


def validate_manifest(manifest, schema, _root=None, _path="manifest") -> list[str]:
    """Validate a manifest against the contract's JSON Schema, in plain Python.

    Supports the keywords the contract uses: ``type``, ``required``, ``properties``, ``additionalProperties``
    (boolean), ``items``, ``enum``, ``const``, ``pattern``, ``minimum``, ``minItems`` and local ``$ref``.

    Args:
        manifest: The parsed manifest (or a part of it, recursively).
        schema (dict): The schema (or sub-schema).

    Returns:
        list[str]: Error messages; empty if the manifest is valid.
    """
    root = schema if _root is None else _root
    errors = []
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            return [f"{_path}: unsupported $ref {ref}"]
        target = root
        for part in ref[2:].split("/"):
            target = target[part]
        return validate_manifest(manifest, target, root, _path)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(manifest, t) for t in types):
            return [f"{_path}: expected {' or '.join(types)}, got {type(manifest).__name__}"]
    if "const" in schema and manifest != schema["const"]:
        errors.append(f"{_path}: must be {schema['const']!r}")
    if "enum" in schema and manifest not in schema["enum"]:
        errors.append(f"{_path}: {manifest!r} is not one of {schema['enum']}")
    if "pattern" in schema and isinstance(manifest, str) and not re.search(schema["pattern"], manifest):
        errors.append(f"{_path}: {manifest!r} does not match {schema['pattern']}")
    if "minimum" in schema and _is_type(manifest, "number") and manifest < schema["minimum"]:
        errors.append(f"{_path}: {manifest} < {schema['minimum']}")
    if isinstance(manifest, dict):
        for key in schema.get("required", []):
            if key not in manifest:
                errors.append(f"{_path}: missing required field {key!r}")
        props = schema.get("properties", {})
        for key, value in manifest.items():
            if key in props:
                errors += validate_manifest(value, props[key], root, f"{_path}.{key}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{_path}: unexpected field {key!r}")
    if isinstance(manifest, list):
        if "minItems" in schema and len(manifest) < schema["minItems"]:
            errors.append(f"{_path}: fewer than {schema['minItems']} items")
        if "items" in schema:
            for i, item in enumerate(manifest):
                errors += validate_manifest(item, schema["items"], root, f"{_path}[{i}]")
    return errors


# ------------------------------------------------------------------------------------------- bundle check

@dataclass
class BundleCheck:
    """Result of `check_bundle`.

    Attributes:
        ok (bool): True if there are no errors.
        errors (list[str]): What is wrong (schema, hashes, files, tables).
        warnings (list[str]): Things to note (e.g. inputs referenced, not copied).
        manifest (dict | None): The parsed manifest.
    """

    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    manifest: dict | None = None


class _Source:
    """Read the files of a bundle folder or zip by their path relative to the bundle root."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.is_file() and zipfile.is_zipfile(self.path) else None
        if self.zip is not None:
            names = [n for n in self.zip.namelist() if not n.endswith("/")]
            manifests = sorted((n for n in names if n == "manifest.json" or n.endswith("/manifest.json")), key=len)
            if not manifests:
                raise FileNotFoundError("no manifest.json in the zip: not a KinOpt run bundle")
            self.prefix = manifests[0][: -len("manifest.json")]
            self.names = sorted(n[len(self.prefix):] for n in names if n.startswith(self.prefix))
        else:
            if not (self.path / "manifest.json").exists():
                raise FileNotFoundError(f"no manifest.json in {self.path}: not a KinOpt run bundle")
            self.names = sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*") if p.is_file())

    def read(self, name: str) -> bytes:
        if self.zip is not None:
            return self.zip.read(self.prefix + name)
        return (self.path / name).read_bytes()


def _check_table(name, data: bytes, spec, errors):
    import pyarrow.parquet as pq
    try:
        table = pq.read_table(io.BytesIO(data))
    except Exception as exc:
        errors.append(f"tables/{name}: not a readable Parquet file ({exc})")
        return
    want = {"string": "string", "int64": "int64", "float64": "double", "bool": "bool"}
    for col in spec["columns"]:
        if col["name"] not in table.column_names:
            errors.append(f"table {name}: column {col['name']} is missing")
            continue
        got = str(table.schema.field(col["name"]).type)
        if got != want[col["dtype"]]:
            errors.append(f"table {name}: column {col['name']} has dtype {got}, contract says {col['dtype']}")
        if not col["nullable"] and table.column(col["name"]).null_count:
            errors.append(f"table {name}: column {col['name']} has nulls but is not nullable")


def check_bundle(path) -> BundleCheck:
    """Check a run bundle (folder or ``.zip``) against the contract and its manifest.

    Args:
        path (str | Path): The bundle folder (with manifest.json) or zip.

    Returns:
        BundleCheck: ``ok`` with the errors and warnings found.
    """
    errors, warnings = [], []
    try:
        src = _Source(path)
        manifest = json.loads(src.read("manifest.json"))
    except Exception as exc:
        return BundleCheck(False, [str(exc)])
    version = manifest.get("bundle_schema")
    if version not in SUPPORTED_SCHEMAS:
        errors.append(f"bundle_schema {version!r} is not supported (known: {', '.join(SUPPORTED_SCHEMAS)})")
        version = BUNDLE_SCHEMA
    contract = load_contract(version)
    errors += validate_manifest(manifest, contract["manifest_schema"])
    listed = {}
    for f in manifest.get("files", []) if isinstance(manifest.get("files"), list) else []:
        if isinstance(f, dict) and "path" in f:
            listed[f["path"]] = f
    present = set(src.names) - {"manifest.json"}
    for p in sorted(present - set(listed)):
        errors.append(f"{p}: file is not listed in the manifest")
    for p, f in sorted(listed.items()):
        if p not in present:
            errors.append(f"{p}: listed in the manifest but missing")
            continue
        data = src.read(p)
        if hashlib.sha256(data).hexdigest() != f.get("sha256"):
            errors.append(f"{p}: sha256 does not match the manifest (file changed)")
        if len(data) != f.get("bytes"):
            errors.append(f"{p}: size {len(data)} bytes, manifest says {f.get('bytes')}")
        if f.get("kind") == "table":
            spec = contract["tables"].get(f.get("table"))
            if spec is None:
                warnings.append(f"{p}: table {f.get('table')!r} is not in the contract (allowed, not checked)")
            else:
                _check_table(f["table"], data, spec, errors)
    for name, spec in contract["tables"].items():
        if spec.get("core") and not any(f.get("table") == name for f in listed.values()):
            if not any(m.get("item") == f"table {name}" for m in manifest.get("missing", [])):
                errors.append(f"core table {name} is missing")
    for item in manifest.get("inputs", []):
        if isinstance(item, dict) and item.get("copied"):
            p = item.get("path")
            if p not in present:
                errors.append(f"input {item.get('name')}: copy {p} is missing")
            elif hashlib.sha256(src.read(p)).hexdigest() != item.get("sha256"):
                errors.append(f"input {item.get('name')}: copy does not match its sha256")
        elif isinstance(item, dict):
            warnings.append(f"input {item.get('name')} is referenced by sha256, not copied")
    return BundleCheck(not errors, errors, warnings, manifest)
