#!/usr/bin/env python3
"""Write the run-bundle contract (maintainer tool, not shipped in the package as code).

Writes ``manifest.schema.json`` and ``tables.json`` in phoskintime-vis's contract format to both
``kinopt/bundle/contract/1.2/`` (packaged; read by the bundle writer and ``kinopt bundle --check``) and
``contracts/kinopt/1.2/`` (published). A test checks that the two copies are identical. Also regenerates the
table reference in ``docs/Documentation/bundle.md``.

Usage:
    pixi run -e dev python tools/build_contract.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION = "1.2"  # 1.0 and 1.1 are frozen: their files are not regenerated
S, I, F, B = "string", "int64", "float64", "bool"


def c(name, dtype, nullable=False, unit=None, description=""):
    col = {"name": name, "dtype": dtype, "nullable": nullable}
    if unit:
        col["unit"] = unit
    if description:
        col["description"] = description
    return col


SITE = [c("protein", S, description="protein of the phosphosite (UniProt accession)"),
        c("psite", S, True, description="phosphosite (S_15; null for a protein)")]

CONDITIONAL = c("conditional", B, description="true: the site lost a kinase without data, so its α are conditional on the "
                                              "drop (manifest kinase_data.conditional_weights)")

TABLES = {
    # ----------------------------------------------------------------------------------------- core
    "edge_weights": {"core": True, "description": "Fitted kinase weights α: one row per (site, kinase) edge. "
                     "α ∈ [0, 1] and Σ_k α = 1 per site.",
                     "columns": SITE + [c("kinase", S), c("alpha", F, description="α of the edge"), CONDITIONAL,
                                        c("baseline_share", F, True, description="b of the site: the part that stays at its reference "
                                          "level; α are the shares of the rest. Null if no baseline was fitted"),
                                        c("baseline_high", B, True, description="b is above 0.95, so the α of the site mean little")]},
    "regulator_weights": {"core": True, "description": "Fitted kinase-component weights β: one row per input1 row "
                          "of each kinase (component null = the protein row). Σ β = 1 per kinase.",
                          "columns": [c("kinase", S), c("component", S, True,
                                                         description="phosphosite of the kinase; null = protein row"),
                                      c("beta", F), c("lower", F, description="lower bound of β"),
                                      c("upper", F, description="upper bound of β"),
                                      c("beta_status", S, description="fitted; fixed_single_series: β = 1 because the "
                                        "kinase has one series; declared_drive: that series is the study's declared drive")]},
    "observed": {"core": True, "description": "Observed site series (the fitted sites' series as linear fold changes, as "
                 "fitted), tidy.",
                 "columns": [c("entity", S, description="protein"), c("site", S, True, description="phosphosite"),
                             c("time", F, unit="min"), c("value", F, True)]},
    "estimated": {"core": True, "description": "Estimated site series of the selected start (prediction with the "
                  "run's prediction_transform), tidy.",
                  "columns": [c("entity", S, description="protein"), c("site", S, True, description="phosphosite"),
                              c("time", F, unit="min"), c("value", F, True)]},
    "multistart": {"core": True, "description": "One row per start of the multistart.",
                   "columns": [c("start", I), c("seed", I), c("objective", F, True, description="only comparable with the same loss (manifest loss)"),
                               c("success", B, description="the solver converged"),
                               c("residual", F, True, description="largest |Σα−1|, |Σβ−1| or bound violation"),
                               c("kkt_stationarity", F, True, description="relative KKT stationarity residual (SLSQP's "
                                 "multipliers, or estimated ones if only those pass), on the scale of loss version 2"),
                               c("kkt_passed", B, description="the KKT conditions pass (default tolerances)"),
                               c("accepted", B, description="success, residual <= 1e-10 and kkt_passed"),
                               c("selected", B, description="the start written to the workbook")]},
    "metrics": {"core": True, "description": "The workbook's Summary sheet: one row per metric (numeric value or "
                "text).",
                "columns": [c("metric", S), c("value", F, True), c("text", S, True)]},
    # ------------------------------------------------------------------------------ fit diagnostics
    "multistart_parameters": {"core": False, "description": "Every start's α and β (long format).",
                              "columns": [c("start", I), c("parameter", S, description="alpha or beta"),
                                          c("protein", S, True), c("psite", S, True), c("kinase", S),
                                          c("component", S, True, description="β component; null for α and for "
                                                                              "a kinase's protein row"),
                                          c("value", F),
                                          c("conditional", B, True, description="as in edge_weights; null for β")]},
    "convergence": {"core": False, "description": "Convergence of each start (from the multistart summary).",
                    "columns": [c("start", I), c("rank", I), c("objective", F, True), c("delta_from_best", F, True),
                                c("success", B), c("constr_violation", F, True), c("runtime_s", F, True, "s"),
                                c("param_l2_norm", F, True)]},
    "constraint_checks": {"core": False, "description": "Constraint check of the selected start: |Σα−1| per site, "
                          "|Σβ−1| per kinase, and bound violations.",
                          "columns": [c("check", S, description="alpha_sum, beta_sum, alpha_bound, beta_bound"),
                                      c("label", S), c("residual", F), c("tolerance", F), c("passed", B)]},
    "kkt_conditions": {"core": False, "description": "KKT diagnostics of the selected start: one row per condition "
                       "(stationarity, primal feasibility, dual feasibility, complementary slackness).",
                       "columns": [c("condition", S), c("residual", F), c("tolerance", F), c("passed", B),
                                   c("source", S, True, description="multipliers from the solver or estimated")]},
    "kkt_multipliers": {"core": False, "description": "Lagrange multipliers: equality (one per sum-to-one "
                        "constraint) and active lower/upper bounds.",
                        "columns": [c("kind", S, description="equality, lower or upper"), c("index", I),
                                    c("label", S), c("value", F)]},
    "prediction_check": {"core": False, "description": "Per site: the smallest summed prediction (before the "
                         "prediction transform; the fitted prediction itself with the default \"none\") and the "
                         "time points where it is negative. A negative phosphorylation level is not meaningful, so "
                         "a flagged site should be inspected.",
                         "columns": SITE + [c("min_prediction", F, True), c("negative_points", I),
                                            c("negative", B, description="negative at any time point")]},
    "reconstruction": {"core": False, "description": "Check that Estimated is reproduced from input1, α, β and the "
                       "prediction transform (each kinase's own series).",
                       "columns": SITE + [c("max_abs_error", F, True), c("tolerance", F), c("reproduced", B)]},
    # ----------------------------------------------------------------- analyses (former app figures)
    "kinase_activity": {"core": False, "description": "Kinase activity a_k(t) = Σ_j β_kj X_kj(t).",
                        "columns": [c("kinase", S), c("time", F, unit="min"), c("activity", F, True)]},
    "kinase_activity_summary": {"core": False, "description": "Per kinase: β sites, β at bounds, top component, "
                                "|AUC| and peak of the activity.",
                                "columns": [c("kinase", S), c("n_beta_sites", I), c("n_beta_at_bound", I),
                                            c("frac_beta_at_bound", F, True), c("n_sites_missing", I),
                                            c("top_kinase_site", S, True), c("top_kinase_site_share", F, True),
                                            c("latent_auc_abs", F, True), c("latent_peak_abs", F, True)]},
    "kinase_site_detail": {"core": False, "description": "Per kinase component: β, at bound, importance (share of "
                           "the activity's |AUC|).",
                           "columns": [c("kinase", S), c("psite", S, True), c("beta", F, True),
                                       c("beta_at_bound", B, True), c("has_timeseries", B), c("site_auc_abs", F, True),
                                       c("importance", F, True), c("importance_share", F, True)]},
    "contributions": {"core": False, "description": "Contribution α_ik a_k(t) of each kinase to each site.",
                      "columns": SITE + [c("kinase", S), c("time", F, unit="min"), c("contribution", F, True)]},
    "knockouts": {"core": False, "description": "In-silico knockouts: one kinase removed from one site (α "
                  "renormalised over the remaining kinases if renormalize_alpha). delta_auc_abs = baseline − "
                  "knockout (positive: an activating edge, as in the former app); delta_auc = knockout − baseline.",
                  "columns": SITE + [c("kinase", S), c("renormalize_alpha", B), c("baseline_auc_abs", F, True),
                                     c("baseline_peak_abs", F, True), c("knockout_auc_abs", F, True),
                                     c("knockout_peak_abs", F, True), c("delta_auc", F, True),
                                     c("delta_peak", F, True), c("delta_auc_abs", F, True),
                                     c("delta_peak_abs", F, True), c("ko_rank_site", F, True)]},
    "knockout_matrix": {"core": False, "description": "Kinase × site knockout effect grid (the former heatmap), "
                        "with display order and selection.",
                        "columns": [c("kinase", S), c("protein", S), c("psite", S, True), c("kinase_order", I),
                                    c("target_order", I), c("metric", S), c("effect", F, True), c("selected", B)]},
    "target_dominance": {"core": False, "description": "Dominant kinase per site and time window (overall, early, "
                         "mid, late) and its share.",
                         "columns": SITE + [c("window", S), c("dominant_kinase", S, True), c("share", F, True),
                                            c("n_kinases", I), c("n_missing_kinases", I)]},
    "target_fragility": {"core": False, "description": "Per site: dominant kinase, fragility (dominant share), "
                         "predicted and observed |AUC| and peak.",
                         "columns": SITE + [c("n_kinases", I), c("n_missing_kinases", I),
                                            c("dominant_kinase", S, True), c("fragility", F, True),
                                            c("pred_auc_abs", F, True), c("pred_peak_abs", F, True),
                                            c("obs_auc_abs", F, True), c("obs_peak_abs", F, True)]},
    "observed_vs_reconstructed": {"core": False, "description": "Observed vs reconstructed |AUC| per site, with the "
                                  "band and the labelled points of the former figure.",
                                  "columns": SITE + [c("obs_auc_abs", F, True), c("pred_auc_abs", F, True),
                                                     c("perp_dist", F, True), c("in_band", B, True),
                                                     c("labelled", B), c("band_threshold", F, True),
                                                     c("band_offset", F, True)]},
    "edge_load": {"core": False, "description": "Per edge: α and the |AUC| of its contribution, and its rank within "
                  "the site.",
                  "columns": [c("kinase", S)] + SITE + [c("alpha", F, True), c("edge_load_auc_abs", F, True),
                                                       c("rank_in_target", F, True)]},
    "kinase_load": {"core": False, "description": "Per kinase: number of targets, total load, β at bounds, activity "
                    "|AUC| and peak.",
                    "columns": [c("kinase", S), c("n_targets", I), c("total_load_auc_abs", F, True),
                                c("frac_beta_at_bound", F, True), c("n_beta_at_bound", I),
                                c("latent_auc_abs", F, True), c("latent_peak_abs", F, True)]},
    "bound_pressure": {"core": False, "description": "Per kinase: β components at the lower or upper bound.",
                       "columns": [c("kinase", S), c("n_beta_sites", I), c("n_beta_at_bound", I),
                                   c("frac_beta_at_bound", F, True), c("n_beta_at_lower", I), c("n_beta_at_upper", I)]},
    "network_edges": {"core": False, "description": "Kinase → site network edges with α, knockout effect, sign and "
                      "drawing weight (the former network views).",
                      "columns": [c("kinase", S), c("target", S)] + SITE + [c("alpha", F, True),
                                                                           c("delta_auc_abs", F, True),
                                                                           c("sign", F, True), c("weight", F, True),
                                                                           c("kinase_is_dominant", B, True)]},
    "network_nodes": {"core": False, "description": "Network nodes (kinases and sites) with degree.",
                      "columns": [c("node", S), c("kind", S), c("protein", S, True), c("psite", S, True),
                                  c("is_dominant", B, True), c("degree", I)]},
    "control_dag": {"core": False, "description": "Sites and kinases of one protein (setting control_protein), from the "
                    "knockouts; empty if no protein was chosen or it has no knockout effects.",
                    "columns": [c("source", S), c("target", S), c("source_kind", S), c("target_kind", S),
                                c("psite", S, True), c("kinase", S, True), c("weight", F, True), c("sign", F, True),
                                c("delta_auc_abs", F, True)]},
    "curve_similarity": {"core": False, "description": "Discrete Fréchet distance between observed and estimated "
                         "series per site.",
                         "columns": SITE + [c("row_index", I), c("frechet", F, True), c("has_nan", B),
                                            c("frechet_rank", I, True), c("frechet_bucket", S, True)]},
}

RESIM = {"kinase_series": {"description": "The input1 series of every kinase (scaled as in the run): X_kj(t).",
                           "columns": [c("kinase", S), c("component", S, True, description="null = protein row"),
                                       c("time", F, unit="min"), c("value", F, True)]}}

TABLES["excluded_edges"] = {
    "description": "The network's enzyme->site edges that were not fitted, with the reason: phosphatase (sign -1), "
                   "sign_unknown, not_phospho, site_not_measured, kinase_without_data or site_with_unmeasured_kinase. Absent when the network "
                   "may not be redistributed.",
    "columns": [c("source_id", S), c("target_id", S), c("sign", I), c("source_db", S), c("reason", S),
                c("source_gene", S, True, description="gene symbol of the enzyme, for display only"),
                c("target_gene", S, True, description="gene symbol of the site's protein, for display only")]}


TABLES["dropped_kinase_edges"] = {
    "description": "The kinase-site pairs that kinase_data_fallback removed, for every kinase without data (also in the "
                   "manifest's kinase_data). Empty when every kinase has data.",
    "columns": [c("kinase", S), *SITE,
                c("kinase_has_data", B, description="false: a kinase without data; true: lost with its site (drop_sites)"),
                c("site_fitted", B, description="the site is fitted with its remaining kinases"),
                c("remaining_kinases", S, True, description="the site's remaining kinases, joined by ;")]}


def with_ids(columns):
    """Append the canonical-id and display columns of ``kinopt.analysis.readout.add_ids`` (1.1)."""
    names = {x["name"] for x in columns}
    if "node" in names:
        return columns + [c("node_id", S, description="canonical id of the node")]
    extra = []
    if {"protein", "psite"} <= names or {"entity", "site"} <= names:
        extra += [c("site_id", S, True, description="canonical site id (P04637-S-15-phospho); null for a protein"),
                  c("gene", S, True, description="gene symbol of the protein, for display only")]
    if "kinase" in names:
        nullable = next(x["nullable"] for x in columns if x["name"] == "kinase")
        extra += [c("kinase_id", S, nullable, description="canonical id of the kinase (its accession)"),
                  c("kinase_gene", S, True, description="gene symbol of the kinase, for display only")]
        if "source" not in names and "site_id" not in {x["name"] for x in extra} and ("component" in names or "psite" in names):
            extra.append(c("site_id", S, True, description="canonical id of the kinase's own site; null for its protein row"))
    return columns + extra


for _spec in [*TABLES.values(), *RESIM.values()]:
    _spec["columns"] = with_ids(_spec["columns"])

LICENCES = {"type": "object", "required": ["licences", "non_commercial", "no_redistribution"],
            "properties": {"licences": {"type": "array", "items": {"type": "string"}},
                           "non_commercial": {"type": "boolean"}, "no_redistribution": {"type": "boolean"}}}
COUNTS = {"type": "integer", "minimum": 0}
IDS = {"type": "array", "items": {"type": "string"}}
# The fields added in 1.1, and in 1.2 (baseline_share; declared_drives, drives_not_used and own_site_edges of kinase_data).
ECOSYSTEM = {
    "identifiers": {"type": "object", "required": ["scheme", "unresolved"], "properties": {
        "scheme": {"type": "string", "const": "ptmweave"}, "key": {"type": "string"}, "resolved": COUNTS,
        "unresolved": {"type": "array", "items": {
            "type": "object", "required": ["table", "input", "status", "reason"],
            "properties": {"table": {"type": "string"}, "input": {"type": "string"}, "status": {"type": "string"},
                           "reason": {"type": ["string", "null"]}}}}}},
    "time": {"type": "object", "required": ["input_layout", "time_unit", "times", "times_min"], "properties": {
        "input_layout": {"type": "string", "const": "named_times/1"},
        "time_unit": {"type": "string", "enum": ["min", "h", "s"]},
        "times": {"type": "array", "minItems": 2, "items": {"type": "number"}},
        "times_min": {"type": "array", "minItems": 2, "items": {"type": "number"}}}},
    "values": {"type": "object", "required": ["value_type", "baseline", "fitted_scale"], "properties": {
        "value_type": {"type": "string", "enum": ["linear_fc", "log2_fc", "intensity", "log2_intensity"]},
        "baseline": {"type": ["number", "null"]}, "fitted_scale": {"type": "string", "const": "linear_fc"},
        "series_without_baseline": {"type": "array", "items": {"type": "string"}}}},
    "network_provenance": {"type": "object", "required": [
        "format", "input_sha256", "edges_sha256", "edges_file", "licences", "sources", "edges_used", "edges_left_out",
        "score_used_as_weight", "storage"], "properties": {
        "format": {"type": "string", "const": "ptmweave-network/1"},
        "input_sha256": {"$ref": "#/$defs/sha256"}, "edges_sha256": {"$ref": "#/$defs/sha256"},
        "edges_file": {"type": "string", "enum": ["edges.parquet", "edges.csv"],
                       "description": "the edge table edges_sha256 is of: edges.parquet if the network has it, else edges.csv"},
        "licences": LICENCES, "sources": {"type": "object"}, "edges_used": COUNTS,
        "edges_left_out": {"type": "object"}, "score_used_as_weight": {"type": "boolean", "const": False},
        "storage": {"type": "string", "enum": ["copy", "reference"]}, "manifest": {"type": ["string", "null"]}}},
    "loss": {"type": "object", "required": ["type", "version", "formula", "comparable"], "description":
             "the fitted loss; a bundle without it (schema 1.0) has version 1. Objective values are only comparable with the "
             "same type and version", "properties": {
        "type": {"type": "string", "enum": ["base", "weighted", "softl1", "cauchy", "arctan"]},
        "version": {"type": "integer", "enum": [1, 2]}, "formula": {"type": "string"}, "comparable": {"type": "string"},
        "time_weights": {"type": "string"}}},
    "kinase_data": {"type": "object", "required": [
        "fallback", "has_data", "kinases_with_data", "kinases_without_data", "dropped_edges", "conditional_sites", "sites_without_kinase",
        "sites_dropped", "conditional_weights", "declared_drives", "drives_not_used", "own_site_edges"], "properties": {
        "fallback": {"type": "string", "enum": ["drop", "error", "drop_sites"]}, "has_data": {"type": "string"},
        "kinases_with_data": {"type": "array", "items": {
            "type": "object", "required": ["kinase", "gene", "data"],
            "properties": {"kinase": {"type": "string"}, "gene": {"type": ["string", "null"]},
                           "data": {"type": "string", "enum": ["protein", "phosphosites", "both"]}}}},
        "kinases_without_data": {"type": "array", "items": {
            "type": "object", "required": ["kinase", "gene", "lost_sites"],
            "properties": {"kinase": {"type": "string"}, "gene": {"type": ["string", "null"]}, "lost_sites": IDS}}},
        "dropped_edges": {"type": "array", "items": {
            "type": "object", "required": ["source_id", "target_id"],
            "properties": {"source_id": {"type": "string"}, "target_id": {"type": "string"}}}},
        "conditional_sites": {"type": "array", "items": {
            "type": "object", "required": ["site_id", "lost_kinases", "remaining_kinases"],
            "properties": {"site_id": {"type": "string"}, "lost_kinases": IDS, "remaining_kinases": IDS}}},
        "sites_without_kinase": IDS, "sites_dropped": IDS, "conditional_weights": {"type": "string"},
        "declared_drives": {"type": "array", "description": "kinases without data whose series is the study's declared drive",
                            "items": {"type": "object", "required": ["kinase", "gene", "kind", "source", "scale_factor",
                                                                     "reference_min", "values"], "properties": {
            "kinase": {"type": "string"}, "gene": {"type": ["string", "null"]},
            "kind": {"type": "string", "enum": ["expr", "table", "pchip"]}, "source": {"type": ["string", "null"]},
            "scale_factor": {"type": "number"}, "reference_min": {"type": "number"},
            "values": {"type": "array", "items": {"type": "number"}}}}},
        "drives_not_used": {**IDS, "description": "kinases with a declared drive and data: the data were used"},
        "own_site_edges": {"type": "array", "description": "fitted edges of a kinase onto its own site", "items": {
            "type": "object", "required": ["source_id", "target_id"],
            "properties": {"source_id": {"type": "string"}, "target_id": {"type": "string"}}}}}},
    "baseline_share": {"type": "object", "required": ["fitted"], "properties": {
        "fitted": {"type": "boolean"}, "meaning": {"type": "string"}, "high_above": {"type": "number"},
        "high_sites": IDS}},
    "weight_signs": {"type": "object", "required": ["alpha", "beta"],
                     "properties": {"alpha": {"type": "string"}, "beta": {"type": "string"}}},
    "alpha_prior": {"type": ["object", "null"], "required": ["source", "score_kind", "strength", "licences"],
                    "properties": {"source": {"type": "string", "const": "ptmlink"},
                                   "score_kind": {"type": "string", "const": "probability"},
                                   "strength": {"type": "number"}, "licences": LICENCES}},
    "licences": LICENCES,
    "starts": {"type": "object", "required": ["count", "table", "params", "summary", "order"], "properties": {
        "count": {"type": "integer", "minimum": 1}, "table": {"type": "string"}, "params": {"type": "string"},
        "summary": {"type": "string"}, "order": {"type": "string"}}},
}

SHA = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
MANIFEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://github.com/bibymaths/KinOpt/contracts/kinopt/1.2/manifest.schema.json",
    "title": "KinOpt run bundle manifest, bundle_schema 1.2",
    "type": "object",
    "required": ["bundle_schema", "bundle_id", "created_utc", "producer", "workflows", "model", "config",
                 "config_sha256", "parameter_order_sha256", "seeds", "inputs", "files", "missing", "skipped",
                 "warnings", *ECOSYSTEM],
    "properties": {
        **ECOSYSTEM,
        "bundle_schema": {"type": "string", "const": VERSION},
        "bundle_id": {"type": "string", "pattern": "^kopt-[0-9a-f]{16}$"},
        "created_utc": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$"},
        "run_created_utc": {"type": "string"},
        "producer": {"type": "object", "required": ["kinopt_version", "git_commit"],
                     "properties": {"kinopt_version": {"type": "string"},
                                    "git_commit": {"type": ["string", "null"]},
                                    "git_branch": {"type": ["string", "null"]},
                                    "git_dirty": {"type": ["boolean", "null"]},
                                    "repository": {"type": "string"}, "doi": {"type": "string"},
                                    "bundle_writer_version": {"type": "string"}}},
        "workflows": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": ["local"]}},
        "model": {"type": "object", "required": ["model_id"],
                  "properties": {"model_id": {"type": "string"}, "variant": {"type": "string"},
                                 "description": {"type": "string"}}},
        "config": {"type": "object", "required": ["method", "n_starts", "jitter_scale", "start_seed",
                                                  "prediction_transform"]},
        "config_sha256": {"$ref": "#/$defs/sha256"},
        "parameter_order_sha256": {"$ref": "#/$defs/sha256"},
        "seeds": {"type": "object", "required": ["start_seed", "base_seed", "starts"],
                  "properties": {"start_seed": {"type": "integer"}, "base_seed": {"type": "integer"},
                                 "starts": {"type": "array", "items": {"type": "integer"}}}},
        "selected_start": {"type": "integer", "minimum": 0},
        "inputs": {"type": "array", "items": {"type": "object", "required": ["name", "sha256", "copied"],
                                              "properties": {"name": {"type": "string"},
                                                             "sha256": {"$ref": "#/$defs/sha256"},
                                                             "bytes": {"type": "integer", "minimum": 0},
                                                             "copied": {"type": "boolean"},
                                                             "path": {"type": "string"},
                                                             "description": {"type": "string"}}}},
        "files": {"type": "array", "items": {"$ref": "#/$defs/file"}},
        "missing": {"type": "array", "items": {"$ref": "#/$defs/reasoned"}},
        "skipped": {"type": "array", "items": {"$ref": "#/$defs/reasoned"}},
        "warnings": {"type": "array", "items": {"type": "object", "required": ["message"],
                                                "properties": {"code": {"type": "string"},
                                                               "message": {"type": "string"}}}},
    },
    "$defs": {
        "sha256": SHA,
        "reasoned": {"type": "object", "required": ["item", "reason"],
                     "properties": {"item": {"type": "string"}, "reason": {"type": "string"}}},
        "column": {"type": "object", "required": ["name", "dtype"],
                   "properties": {"name": {"type": "string"}, "dtype": {"type": "string"},
                                  "nullable": {"type": "boolean"}}},
        "file": {"type": "object", "required": ["path", "sha256", "bytes", "kind"],
                 "properties": {"path": {"type": "string", "pattern": "^(provenance|tables|arrays|resim)/[^/].*$"},
                                "sha256": {"$ref": "#/$defs/sha256"},
                                "bytes": {"type": "integer", "minimum": 0},
                                "kind": {"type": "string", "enum": ["provenance", "table", "array", "resim"]},
                                "table": {"type": "string"}, "rows": {"type": "integer", "minimum": 0},
                                "columns": {"type": "array", "items": {"$ref": "#/$defs/column"}},
                                "array": {"type": "object"}}},
    },
}

TABLES_JSON = {
    "bundle_schema": VERSION,
    "status": "STABLE",
    "producer": "kinopt",
    "tables": TABLES,
    "resim": RESIM,
    "arrays": {"multistart_params": {"description": "Parameter vectors of all starts, shape (start, parameter); "
                                     "parameter order as in edge_weights then regulator_weights.",
                                     "dtype": "float64", "axes": ["start", "parameter"]}},
    "dtypes": {"string": "UTF-8 string", "int64": "64-bit integer", "float64": "IEEE double", "bool": "boolean"},
    "rules": [
        "Tables are Parquet files under tables/<table>.parquet; resim tables under resim/<name>.parquet.",
        "Arrays are NumPy .npy files under arrays/<name>.npy.",
        "Null means missing; producers must not write 0 or NaN-as-0 for missing values.",
        "Unknown extra columns are allowed within a minor version; removing or retyping a column needs a major "
        "version.",
        "Every file of the bundle is listed in manifest.json with its sha256 and size; unlisted files are errors.",
        "Proteins and kinases are UniProt accessions and sites ptmweave ids (site_id); gene symbols are for display.",
        "Times are in minutes and series are linear fold changes, whatever the input's unit and value type were.",
        "Weights keep their sign: a negative beta is reported as fitted (manifest.weight_signs).",
        "Core tables are always present; any other table may be absent only if listed in manifest.missing.",
    ],
}


DOCS_PAGE = ROOT / "docs" / "Documentation" / "bundle.md"
BEGIN, END = "<!-- tables:begin (generated by tools/build_contract.py) -->", "<!-- tables:end -->"


def tables_markdown(tables_json: dict) -> str:
    """The per-table reference of the bundle docs page, generated from tables.json."""
    def md(text):
        return text.replace("[", "\\[").replace("|", "\\|")

    def section(name, spec, folder):
        core = " (core)" if spec.get("core") else ""
        lines = [f"### `{folder}/{name}.parquet`{core}", "", md(spec["description"]), "",
                 "| Column | dtype | Nullable | Unit | Description |", "|---|---|---|---|---|"]
        for col in spec["columns"]:
            lines.append(f"| `{col['name']}` | {col['dtype']} | {'yes' if col['nullable'] else 'no'} | "
                         f"{col.get('unit', '')} | {md(col.get('description', ''))} |")
        return "\n".join(lines) + "\n"
    parts = [section(n, s, "tables") for n, s in tables_json["tables"].items()]
    parts += [section(n, s, "resim") for n, s in tables_json["resim"].items()]
    for n, a in tables_json["arrays"].items():
        parts.append(f"### `arrays/{n}.npy`\n\n{a['description']} dtype {a['dtype']}, axes "
                     f"{', '.join(a['axes'])}.\n")
    return "\n".join(parts)


def update_docs(tables_json: dict) -> None:
    """Replace the generated part of docs/Documentation/bundle.md."""
    text = DOCS_PAGE.read_text()
    i, j = text.index(BEGIN) + len(BEGIN), text.index(END)
    DOCS_PAGE.write_text(text[:i] + "\n\n" + tables_markdown(tables_json) + "\n" + text[j:])


def main():
    for folder in (ROOT / "kinopt" / "bundle" / "contract" / VERSION, ROOT / "contracts" / "kinopt" / VERSION):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.schema.json").write_text(json.dumps(MANIFEST_SCHEMA, indent=2, ensure_ascii=False) + "\n")
        (folder / "tables.json").write_text(json.dumps(TABLES_JSON, indent=2, ensure_ascii=False) + "\n")
        print("wrote", folder)
    update_docs(TABLES_JSON)
    print("updated", DOCS_PAGE)


if __name__ == "__main__":
    main()
