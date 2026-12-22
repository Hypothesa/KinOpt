"""Time columns of input1: each is named by its time, in a unit the run declares.

A header that reads as a finite number is a time: ``0``, ``0.5``, ``4``. The times must be unique and in increasing
order; their number is free and there is no default time grid. The positional headers ``x1``, ``x2``, ... (read up to
KinOpt 0.11) are refused, because they do not say which time they are; ``phoskintime convert-times`` renames them.
This mirrors ``phoskintime.networkmodel.data.time_columns`` (copied, not imported: KinOpt does not depend on
PhosKinTime). Only the headers are interpreted; values are never changed.
"""
from __future__ import annotations

import math
import re

#: Length in minutes of the units a header may be written in (KinOpt's own tables are in minutes).
TIME_UNITS = {"min": 1.0, "h": 60.0, "s": 1.0 / 60.0}
_X = re.compile(r"^x\d+(_.*)?$", re.IGNORECASE)
_RTOL = 1e-9


def parse_time_header(name):
    """The time a header names (a finite number), or None."""
    s = str(name).strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def format_time(t) -> str:
    """A time as a header: ``4`` for whole numbers, else the shortest text that reads back as the same float."""
    t = float(t)
    return str(int(t)) if t.is_integer() else repr(t)


def unit_factor(time_unit) -> float:
    """Minutes per ``time_unit``.

    Raises:
        ValueError: No unit, or an unknown one.
    """
    if time_unit not in TIME_UNITS:
        raise ValueError(f"time_unit must be declared as one of {', '.join(TIME_UNITS)}; got {time_unit!r}")
    return TIME_UNITS[time_unit]


def time_columns(columns, *, what="input1") -> list:
    """The labels of the time columns of a wide table, in time order.

    Args:
        columns: The table's column labels.
        what (str): The table's name in messages.

    Returns:
        list: The labels, i-th label = i-th time.

    Raises:
        ValueError: Positional columns (``x1``, ``x2``, ...), no time column, or repeated or unsorted times.
    """
    cols = list(columns)
    xs = [str(c) for c in cols if _X.match(str(c).strip())]
    if xs:
        raise ValueError(f"{what}: the columns {', '.join(xs[:3])}{', ...' if len(xs) > 3 else ''} are positional and "
                         "do not say which time they are. Name each column by its time (0, 0.5, 4, ...); "
                         "`phoskintime convert-times` renames them from a list of times.")
    named = [(c, v) for c, v in ((c, parse_time_header(c)) for c in cols) if v is not None]
    if not named:
        raise ValueError(f"{what}: no time columns (a time column's header is its time, e.g. 0, 0.5, 4)")
    for (_, a), (_, b) in zip(named, named[1:]):
        if b == a:
            raise ValueError(f"{what}: two columns of time {a:g}; each time has one column")
        if b < a:
            raise ValueError(f"{what}: time columns are not sorted by time ({a:g} before {b:g})")
    return [c for c, _ in named]


def column_minutes(labels, time_unit) -> list:
    """The times of ``time_columns`` labels in minutes.

    Args:
        labels (list): Labels from `time_columns`.
        time_unit (str): ``min``, ``h`` or ``s``.

    Returns:
        list[float]: One time per label.
    """
    f = unit_factor(time_unit)
    return [parse_time_header(c) * f for c in labels]


def check_grid(minutes, grid, *, what="input1"):
    """Refuse a table whose times are not the declared ``time_points`` (minutes, relative tolerance 1e-9).

    Raises:
        ValueError: The numbers of times or the times differ.
    """
    grid = [float(t) for t in grid]
    if len(grid) != len(minutes) or any(not math.isclose(a, b, rel_tol=_RTOL, abs_tol=1e-12)
                                        for a, b in zip(minutes, grid)):
        raise ValueError(f"{what}: its times {[float(f'{m:g}') for m in minutes]} (min) are not the configured "
                         f"time_points {grid} (min); time_points is an optional check, remove it to use the headers")
