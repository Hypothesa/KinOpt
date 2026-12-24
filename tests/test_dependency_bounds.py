"""pyproject.toml dependencies: lower bounds at the validated (pixi.lock) versions, upper bounds where agreed."""
from importlib.metadata import version
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")
packaging = pytest.importorskip("packaging.requirements")
from packaging.requirements import Requirement  # noqa: E402

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
UPPER = {"numpy": "3", "scipy": "2", "matplotlib": "4", "jax": "0.13", "jaxlib": "0.13", "pyarrow": "27"}


def _requirements():
    deps = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    return {Requirement(d).name.lower(): Requirement(d) for d in deps}


def test_every_dependency_has_a_lower_bound_at_the_validated_version():
    for name, req in _requirements().items():
        lower = [s.version for s in req.specifier if s.operator == ">="]
        assert lower, f"{name} has no lower bound"
        assert lower[0] == version(name), f"{name}: lower bound {lower[0]}, validated {version(name)}"


def test_agreed_upper_bounds():
    reqs = _requirements()
    for name, bound in UPPER.items():
        assert [s.version for s in reqs[name].specifier if s.operator == "<"] == [bound], name


def test_validated_environment_satisfies_every_requirement():
    for name, req in _requirements().items():
        assert req.specifier.contains(version(name), prereleases=True), f"{name} {version(name)} not in {req}"
