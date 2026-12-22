"""KinOpt's Zenodo DOI is in CITATION.cff and the README badge (concept DOI: all versions)."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
CONCEPT_DOI = "10.5281/zenodo.24676890"
V0_12_1_DOI = "10.5281/zenodo.25545500"  # the version DOI of the release CITATION.cff describes


def test_citation_cff_has_the_doi():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert cff["doi"] == CONCEPT_DOI
    assert cff["version"] == "0.12.1"
    assert {"type": "doi", "value": V0_12_1_DOI, "description": "KinOpt 0.12.1"} in cff["identifiers"]
    assert "10.5281/zenodo.24676891" not in (ROOT / "CITATION.cff").read_text()  # 0.10.0's version DOI


def test_readme_and_docs_name_the_current_version_doi():
    for path in ("README.md", "docs/index.md"):
        text = (ROOT / path).read_text()
        assert f"https://doi.org/{V0_12_1_DOI}" in text and "0.12.1" in text, path


def test_readme_has_the_doi_badge():
    readme = (ROOT / "README.md").read_text()
    assert f"https://zenodo.org/badge/DOI/{CONCEPT_DOI}.svg" in readme
    assert f"https://doi.org/{CONCEPT_DOI}" in readme
    assert "DOI badge: added after" not in readme
