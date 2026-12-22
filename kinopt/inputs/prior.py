"""Optional prior on α from ptmlink's calibrated kinase-site probabilities (``ptmlink-links/1``, ptmlink 0.2).

Off by default. ptmweave does not take probability edges, so the ptmlink bundle is read directly. Only calibrated
probabilities (``score_kind = "probability"``) are accepted: a percentile is a rank, not a probability. The data are
CC BY-NC-SA, so the bundle's licence block travels with the result.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from kinopt.inputs.ids import InputError, site_id
from kinopt.inputs.network import sha256

PTMLINK_FORMAT = "ptmlink-links/1"


@dataclass
class AlphaPrior:
    """The prior of a run.

    Attributes:
        mean (ndarray): Prior mean per α, in the parameter order (NaN where the site has no prior).
        strength (float): Weight of the penalty.
        record (dict): What is written to run_config.json and the bundle's manifest.
        manifest (Path): The ptmlink bundle's manifest.json.
    """

    mean: np.ndarray
    strength: float
    record: dict
    manifest: Path


def read_alpha_prior(folder, strength, sites) -> AlphaPrior:
    """Prior means of α: each site's kinase probabilities, scaled to sum to 1.

    A site gets a prior only if every one of its kinases has a probability and they are not all zero. The penalty
    added to the objective is ``strength / n_sites * sum_i sum_k (alpha_ik - mean_ik)**2`` over the sites with a prior
    (``n_sites`` counts all fitted sites): a Gaussian prior of the shares around the scaled probabilities.

    Args:
        folder (str | Path): A ptmlink bundle written with ``score --calibration``.
        strength (float): Weight of the penalty, > 0; there is no default.
        sites (dict): Kinase list per ``(accession, psite)``, in parameter order.

    Returns:
        AlphaPrior: Means, strength and record.

    Raises:
        InputError: Not a calibrated ptmlink bundle, a changed edges file, no licence, or no strength.
    """
    if strength is None or not float(strength) > 0:
        raise InputError("alpha_prior needs alpha_prior_strength, a number above 0 (it has no default)")
    folder = Path(folder)
    man_path, edge_path = folder / "manifest.json", folder / "edges.parquet"
    if not man_path.is_file() or not edge_path.is_file():
        raise InputError(f"alpha_prior: {folder} is not a ptmlink bundle (manifest.json and edges.parquet)")
    manifest = json.loads(man_path.read_text())
    if manifest.get("format") != PTMLINK_FORMAT:
        raise InputError(f"alpha_prior: format {manifest.get('format')!r} is not supported (expected {PTMLINK_FORMAT})")
    kind = (manifest.get("edges") or {}).get("score_kind")
    edges = pd.read_parquet(edge_path)
    if kind != "probability" or not manifest.get("calibration") or not (edges["score_kind"] == "probability").all():
        raise InputError(f"alpha_prior: the bundle's score is a {kind}, not a calibrated probability; score with "
                         "`ptmlink score --calibration`")
    listed = {o.get("file"): o.get("sha256") for o in manifest.get("outputs", [])}
    digest = sha256(edge_path)
    if listed.get("edges.parquet") != digest:
        raise InputError("alpha_prior: edges.parquet does not match the sha256 in its manifest")
    licences = manifest.get("licences")
    if not licences or not licences.get("licences"):
        raise InputError("alpha_prior: the bundle states no licence")
    score = edges["score"]
    if ((score < 0) | (score > 1)).any():
        raise InputError("alpha_prior: a probability is outside [0, 1]")
    prob = {(s, t): float(p) for s, t, p in zip(edges["source_id"], edges["target_id"], score) if p == p}
    mean, with_prior = [], 0
    for (acc, psite), kinases in sites.items():
        p = np.array([prob.get((k, site_id(acc, psite)), np.nan) for k in kinases])
        ok = bool(np.isfinite(p).all() and p.sum() > 0)
        with_prior += ok
        mean.extend(p / p.sum() if ok else np.full(len(kinases), np.nan))
    if not with_prior:
        raise InputError("alpha_prior: no fitted site has a probability for every one of its kinases")
    calibration = manifest["calibration"]
    record = {
        "source": "ptmlink", "format": manifest["format"], "ptmlink_version": (manifest.get("generator") or {}).get("version"),
        "score_kind": "probability", "edges_sha256": digest, "manifest_sha256": sha256(man_path),
        "calibration_sha256": calibration.get("sha256"),
        "strength": float(strength), "form": "strength / n_sites * sum (alpha - mean)^2; mean = p / sum of p per site",
        "sites": len(sites), "sites_with_prior": int(with_prior),
        "licences": licences, "calibration_licence": calibration.get("licence"), "citations": manifest.get("citations"),
    }
    return AlphaPrior(np.array(mean, dtype=np.float64), float(strength), record, man_path)
