"""Release metadata must not create a recursive all extra."""

from __future__ import annotations

from pathlib import Path
import tomllib


def test_python_extras_are_explicit_and_non_recursive() -> None:
    path = Path(__file__).resolve().parents[2] / "bindings/python/pyproject.toml"
    with path.open("rb") as handle:
        project = tomllib.load(handle)["project"]
    name = project["name"].lower()
    extras = project["optional-dependencies"]
    assert set(extras) == {"ml", "viz", "dev", "qec", "all"}
    for requirements in extras.values():
        assert all(
            requirement.split("[", 1)[0].strip().lower() != name
            for requirement in requirements
        )
    assert set(extras["all"]) == {
        requirement
        for group in ("ml", "viz", "dev", "qec")
        for requirement in extras[group]
    }
