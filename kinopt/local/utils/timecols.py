"""Time columns of input1, named by their time (or, as before, positionally x1..xN).

A header that reads as a finite number is a time (in minutes unless a unit is given): ``0``, ``0.5``, ``4``. The
named columns must be unique and sorted by time, and there must be as many as the tool expects. Files with the
positional headers ``x1``..``xN`` are still read (column i is the i-th time of the configured ``time_points``) and
log a warning. A file that mixes the two styles is refused. This mirrors PhosKinTime's
``phoskintime.networkmodel.data.time_columns`` (copied, not imported: the tools do not depend on PhosKinTime).
Only the headers are interpreted; values are never changed.
"""
from __future__ import annotations

import logging
import math
import re

import numpy as np

log = logging.getLogger(__name__)

#: Number of time columns of input1.
N_TIMES = 14
#: Length in minutes of the units a header may be written in.
TIME_UNITS = {"min": 1.0, "h": 60.0, "s": 1.0 / 60.0}
_X = re.compile(r"^x(\d+)$", re.IGNORECASE)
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


def positional_names(n=N_TIMES):
    """``["x1", ..., "xN"]``."""
    return [f"x{i}" for i in range(1, n + 1)]


def time_columns(columns, n=N_TIMES, *, grid=None, time_unit="min", what="input1", warn=True):
    """The labels of the time columns of a wide table, in time order.

    Args:
        columns: The table's column labels.
        n (int): The number of time columns expected.
        grid: Optional time grid in minutes; named columns must lie on it (relative tolerance 1e-9).
        time_unit (str): Unit of named headers ("min", "h" or "s").
        what (str): The table's name in messages.
        warn (bool): Log the warning for positional headers (False for read-only analyses of a finished run).

    Returns:
        list: The n labels, i-th label = i-th time. For a positional file ``x1``..``xN``; for a named file the
        columns sorted by time (which is their file order, as sortedness is required).

    Raises:
        ValueError: A mix of named and positional columns, a wrong number of columns, an unsorted or repeated time,
            a time off the grid, an unknown unit, or no time columns.
    """
    cols = list(columns)
    named = [(c, parse_time_header(c)) for c in cols]
    named = [(c, v) for c, v in named if v is not None]
    xs = [c for c in cols if _X.match(str(c).strip())]
    if named and xs:
        raise ValueError(f"{what}: time columns mix the two styles (named by time: {[c for c, _ in named][:3]}..., "
                         f"positional: {xs[:3]}...); use one: headers that are the times or x1..x{n}.")
    if xs:
        want = positional_names(n)
        by_lower = {str(c).strip().lower(): c for c in xs}
        missing = [w for w in want if w not in by_lower]
        if missing:
            raise ValueError(f"{what}: missing time columns {missing}")
        if warn:
            log.warning("%s: time columns x1..x%d are read by position; a later version will require headers that "
                        "are the times (0, 0.5, ...). Rename them to the times in `time_points`.", what, n)
        return [by_lower[w] for w in want]
    if not named:
        raise ValueError(f"{what}: no time columns (headers that are times, or x1..x{n})")
    if len(named) != n:
        raise ValueError(f"{what}: {len(named)} time columns, expected {n}")
    if time_unit not in TIME_UNITS:
        raise ValueError(f"time_unit must be one of {tuple(TIME_UNITS)}, got {time_unit!r}")
    times = [v for _, v in named]
    for a, b in zip(times, times[1:]):
        if b == a:
            raise ValueError(f"{what}: two columns of time {a:g}; each time has one column")
        if b < a:
            raise ValueError(f"{what}: time columns are not sorted by time ({a:g} before {b:g})")
    if grid is not None:
        g = np.asarray(grid, dtype=float)
        mins = np.asarray(times) * TIME_UNITS[time_unit]
        if len(g) != n or not np.allclose(mins, g, rtol=_RTOL, atol=1e-12):
            raise ValueError(f"{what}: the time columns {times} ({time_unit}) are not the configured time points "
                             f"{list(g)} (min)")
    return [c for c, _ in named]
