"""The 0.10.0 release notes list the breaking changes."""
import re
from pathlib import Path

NOTES = Path(__file__).resolve().parents[1] / "release-notes" / "v0.10.0.md"


def test_breaking_changes_section_names_every_breaking_change():
    text = NOTES.read_text()
    match = re.search(r"^## Breaking changes\n(.*?)(?=^## )", text, re.M | re.S)
    assert match, "no '## Breaking changes' section"
    section = match.group(1)
    for needle in ("results_dir/kinopt_results.xlsx", "General/", "--mode", "--conf", "`all`", "trust-constr",
                   "kinopt.optimality.checks", "kinopt.optimality.KKT", "scipy-slsqp", "n_starts = 64",
                   "jitter_scale = 0.10", "processing.cleanup", "parse_args"):
        assert needle in section, needle


def test_v0_11_0_notes_list_breaking_changes_and_new_features():
    text = (NOTES.parent / "v0.11.0.md").read_text()
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    breaking, new = sections.get("Breaking changes", ""), sections.get("New", "")
    for needle in ("scripts/", "app/", "kinopt-app", "plotting", "kinopt.optimality.KKT", "Objective (weighted)",
                   "SSE", 'prediction_transform` is now `"none"`', "0.153191", "accepted", "1e-5", "time_points",
                   "0.151295", "R² 0.712", "36/36", "64 of 64"):
        assert needle in breaking, needle
    for needle in ("kinopt-app", "run bundle", "Use cases", "prediction_transform", "KKT", "SLSQP", "kinopt bundle"):
        assert needle in new, needle


def test_v0_12_0_notes_state_the_loss_defect_and_the_breaking_changes():
    text = (NOTES.parent / "v0.12.0.md").read_text()
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    defect = next(v for k, v in sections.items() if k.startswith("Results can change"))
    for needle in ("0.10.0 and 0.11.0", "KNOWN_ISSUES.md", "wrong α and β"):
        assert needle in defect, needle
    for needle in ("loss_version = 2", "not comparable", "time_unit", "value_type", "ptmweave", "input2.csv", "ids.csv",
                   "kinase_data_fallback", "schema 1.1", "validate_config", "control_protein"):
        assert needle in sections["Breaking changes"], needle
    for version in ("v0.10.0", "v0.11.0"):
        assert "Known defect in this version" in (NOTES.parent / f"{version}.md").read_text()


def test_v0_12_1_notes_say_which_results_change():
    text = (NOTES.parent / "v0.12.1.md").read_text()
    sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    changed = next(v for k, v in sections.items() if k.startswith("Results can change"))
    for needle in ("kinase_drive", "Run such studies again", "reference time", "kinopt_activity"):
        assert needle in changed, needle
    for needle in ("beta_status", "baseline_share", "schema 1.2"):
        assert needle in sections["New"], needle


def test_v0_13_0_notes_name_the_python_api_and_bundle_layers():
    text = (NOTES.parent / "v0.13.0.md").read_text()
    for needle in ("kinopt.KinOpt", "ptmcurve", "raw", "same numbers as 0.12.1", "Known limitations"):
        assert needle in text, needle


def test_v0_14_0_notes_name_the_pyarrow_bound():
    text = (NOTES.parent / "v0.14.0.md").read_text()
    for needle in ("pyarrow `>=24.0.0,<27`", "issue #30", "issue #22", "same numbers as 0.13.0", "alpha_uniform_strength",
                   "beta_uniform_strength", "derivative_strength", "Known limitations"):
        assert needle in text, needle
