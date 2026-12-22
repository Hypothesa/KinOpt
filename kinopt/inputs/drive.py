"""The declared kinase drive of a study (``[[inputs]] id = "kinase_drive"`` of its mechanism file) as a kinase's series.

A kinase with neither protein nor site data can have a drive: an invented or published course of its activity.
PhosKinTime uses it, so KinOpt does too (issue #22): its values at KinOpt's times are the kinase's one series.

The kinds ``expr``, ``table`` and ``pchip`` are evaluated as ``phoskintime.networkmodel.model.inputs`` does (copied, not
imported). Expressions are parsed and walked against a list of allowed operations; nothing is passed to ``eval``.

PhosKinTime fits a gain per kinase, so the scale of a drive does not matter there. In KinOpt α sums to 1, so it does:
the values are divided by the drive's value at the reference time, where the data are 1 too.
"""
from __future__ import annotations

import ast
import math

import numpy as np

from kinopt.inputs.ids import InputError

DRIVE = "kinase_drive"
#: Kinds with values of their own; the others are built from measured data.
KINDS = ("expr", "table", "pchip")
_FUNCTIONS = {"abs": (1, 1, abs), "exp": (1, 1, math.exp), "log": (1, 1, math.log), "sqrt": (1, 1, math.sqrt),
              "min": (2, None, min), "max": (2, None, max), "clip": (3, 3, lambda x, lo, hi: min(max(x, lo), hi))}
_BINARY = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}
_COMPARE = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
            ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def find_drive(entries, reference_min: float) -> dict | None:
    """The ``kinase_drive`` among a mechanism's ``[[inputs]]``, with the reference time of the data (minutes)."""
    found = [e for e in entries or [] if isinstance(e, dict) and e.get("id") == DRIVE]
    if len(found) > 1:
        raise InputError(f"study: the mechanism declares [[inputs]] {DRIVE} twice")
    return {**found[0], "reference_min": float(reference_min)} if found else None


def covers(drive: dict | None, kinase: str) -> bool:
    """Whether the drive is declared for a kinase: ``kinases``, else the keys of a ``values`` table, else every kinase.

    True for ``kinopt_activity`` too, as in PhosKinTime, which keeps the edges of such a kinase; `drive_series` refuses it.
    """
    if drive is None or drive.get("kind") not in (*KINDS, "kinopt_activity"):
        return False
    listed = drive.get("kinases")
    if listed is None and isinstance(drive.get("values"), dict):
        listed = drive["values"]
    return listed is None or kinase in listed


def drive_series(drive: dict, kinase: str, minutes) -> tuple[list, float]:
    """The drive of one kinase at the given times, scaled to 1 at the reference time.

    Args:
        drive (dict): `find_drive`'s result.
        kinase (str): The kinase's accession.
        minutes (list[float]): KinOpt's times.

    Returns:
        tuple: ``(values, factor)``: the scaled values, and the factor the declared ones were multiplied by.

    Raises:
        InputError: The declaration cannot be read or gives no usable series.
    """
    what = f"study: [[inputs]] {DRIVE} for the kinase {kinase}, which has no data"
    kind = drive.get("kind")
    if kind not in KINDS:
        raise InputError(f"{what}: kind {kind!r} is computed from measured series and KinOpt's own beta, so it cannot give this "
                         f"kinase one. List the measured kinases in `kinases`, or declare a drive of kind {', '.join(KINDS)}")
    times = [*map(float, minutes), drive["reference_min"]]
    values = _expression(drive, times, what) if kind == "expr" else _knots(drive, kinase, times, what)
    *series, at_reference = values
    if min(values) < 0:
        raise InputError(f"{what}: it has negative values; KinOpt fits fold changes")
    if not at_reference > 0:
        raise InputError(f"{what}: it is 0 at the reference time ({drive['reference_min']:g} min), so it cannot be scaled to 1 "
                         "there as the data are")
    factor = 1.0 / at_reference
    scaled = [v / at_reference for v in series]
    if not np.isfinite([*scaled, factor]).all():
        raise InputError(f"{what}: it is too small at the reference time ({drive['reference_min']:g} min) to be scaled to 1 there")
    return scaled, factor


def _numbers(value, what: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
        raise InputError(f"{what} must be a list of finite numbers")
    return np.asarray(value, dtype=np.float64)


def _knots(drive: dict, kinase: str, times: list, what: str) -> list:
    """``table`` (linear) or ``pchip`` between the knots; the first and last values are held outside them."""
    knots, values = _numbers(drive.get("knots"), f"{what}: knots"), drive.get("values")
    if len(knots) < 2 or (np.diff(knots) <= 0).any():
        raise InputError(f"{what}: knots must be at least two increasing times")
    if isinstance(values, dict):
        if kinase not in values:
            raise InputError(f"{what}: the values table has no entry for it")
        values = values[kinase]
    values = _numbers(values, f"{what}: values")
    if len(values) != len(knots):
        raise InputError(f"{what}: {len(values)} values for {len(knots)} knots")
    if drive.get("extrapolate", "hold") != "hold" and max(times) > knots[-1]:
        raise InputError(f"{what}: extrapolate = {drive['extrapolate']!r} depends on PhosKinTime's settings and a time "
                         f"({max(times):g} min) is after the last knot ({knots[-1]:g} min); add a knot there")
    t = np.clip(times, knots[0], knots[-1])
    if drive["kind"] == "table":
        return np.interp(t, knots, values).tolist()
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(knots, values)(t).tolist()


def _expression(drive: dict, times: list, what: str) -> list:
    text = drive.get("value")
    if not isinstance(text, str) or not text.strip():
        raise InputError(f"{what}: kind 'expr' needs value = \"<expression in t>\"")
    try:
        tree = ast.parse(text.strip().replace("^", "**"), mode="eval").body
    except (SyntaxError, ValueError) as exc:
        raise InputError(f"{what}: {text!r}: syntax error ({exc})") from None
    _check(tree, f"{what}: {text!r}")
    out = []
    for t in times:
        try:
            value = float(_evaluate(tree, t))
        except (ArithmeticError, ValueError, TypeError) as exc:
            raise InputError(f"{what}: {text!r} fails at t = {t:g}: {exc}") from None
        if not math.isfinite(value):
            raise InputError(f"{what}: {text!r} is not finite at t = {t:g}")
        out.append(value)
    return out


def _check(node, what: str) -> None:
    """Refuse everything that is not in the expression language of PhosKinTime's mechanism files."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return
    if isinstance(node, ast.Name):
        if node.id != "t":
            raise InputError(f"{what} may only read t, not {node.id!r}")
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _check(node.operand, what)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        parts = [node.left, node.right]
    elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        parts = [node.left, node.comparators[0]]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and (
            node.func.id == "if_else" or node.func.id in _FUNCTIONS):
        low, high, _ = (3, 3, None) if node.func.id == "if_else" else _FUNCTIONS[node.func.id]
        if len(node.args) < low or (high is not None and len(node.args) > high):
            raise InputError(f"{what}: {node.func.id}() has {len(node.args)} arguments")
        parts = node.args
    else:
        raise InputError(f"{what}: {ast.unparse(node)!r} is not allowed in an expression")
    for part in parts:
        _check(part, what)


def _evaluate(node, t: float):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return t
    if isinstance(node, ast.UnaryOp):
        value = _evaluate(node.operand, t)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_evaluate(node.left, t), _evaluate(node.right, t))
    if isinstance(node, ast.Compare):
        return _COMPARE[type(node.ops[0])](_evaluate(node.left, t), _evaluate(node.comparators[0], t))
    if node.func.id == "if_else":  # only the branch taken is evaluated
        return _evaluate(node.args[1] if _evaluate(node.args[0], t) else node.args[2], t)
    return _FUNCTIONS[node.func.id][2](*(_evaluate(a, t) for a in node.args))
