"""Declared value types of input1 and their conversion to linear fold changes, the scale KinOpt fits.

The names and rules are those of the ecosystem contract (phoskintime ``docs/ecosystem/CONTRACTS.md``, section 3).
"""
from __future__ import annotations

import numpy as np

from kinopt.inputs.ids import InputError
from kinopt.local.utils.timecols import parse_time_header

#: Value types and what converts them to a linear fold change.
VALUE_TYPES = {
    "linear_fc": "used as given",
    "log2_fc": "2**v",
    "intensity": "v / v(baseline), per series",
    "log2_intensity": "2**v, then v / v(baseline), per series",
}
_ALIASES = {"fc": "linear_fc", "fold_change": "linear_fc", "log2_ratio": "log2_fc"}


def value_type_name(value_type) -> str:
    """The value type's name, aliases resolved (``fc``, ``fold_change``, ``log2_ratio``).

    Raises:
        InputError: Not declared, or unknown.
    """
    name = _ALIASES.get(value_type, value_type)
    if name not in VALUE_TYPES:
        raise InputError(f"value_type must be declared as one of {', '.join(VALUE_TYPES)}; got {value_type!r}")
    return name


def to_linear_fc(values, labels, value_type, baseline=None):
    """Convert series to linear fold changes.

    Args:
        values (array): Shape (n_series, n_time).
        labels (list): The time columns' headers, in the declared unit.
        value_type (str): One of ``VALUE_TYPES`` or an alias.
        baseline (float | str | None): Reference time of intensities, in the unit of the headers, or ``"first"``.

    Returns:
        tuple: ``(converted, usable, reference)``: the array, a mask of the series with a finite, non-zero reference
        value (all True for fold changes) and the reference time (None for fold changes).

    Raises:
        InputError: An undeclared type, a missing, superfluous or unmeasured baseline, or negative linear values.
    """
    vt = value_type_name(value_type)
    x = np.asarray(values, dtype=np.float64)
    declared = not (baseline is None or baseline == "")
    if vt in ("linear_fc", "log2_fc"):
        if declared:
            raise InputError(f"baseline is for intensities; value_type {vt} is already relative to a reference")
        out, usable, ref = (x if vt == "linear_fc" else np.exp2(x)), np.ones(len(x), dtype=bool), None
    else:
        if not declared:
            raise InputError(f"value_type {vt} needs a baseline: the reference time in time_unit, or \"first\"")
        times = [parse_time_header(c) for c in labels]
        ref = times[0] if baseline == "first" else parse_time_header(baseline)
        if ref not in times:
            raise InputError(f"baseline {baseline!r} is not a time of input1 ({', '.join(map(str, labels))})")
        lin = x if vt == "intensity" else np.exp2(x)
        base = lin[:, times.index(ref)]
        usable = np.isfinite(base) & (base != 0)
        out = np.full_like(lin, np.nan)
        out[usable] = lin[usable] / base[usable, None]
    if (out[usable] < 0).any():
        raise InputError(f"value_type {vt}: input1 has negative values, which a {'fold change' if ref is None else 'intensity'} "
                         "cannot be; log2 fold changes are value_type log2_fc")
    return out, usable, ref
