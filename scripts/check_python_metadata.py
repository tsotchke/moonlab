#!/usr/bin/env python3
"""Reject recursive optional-dependency declarations before wheel release."""

from __future__ import annotations

from pathlib import Path
import sys
import tomllib


def main() -> int:
    path = Path(__file__).resolve().parents[1] / "bindings/python/pyproject.toml"
    with path.open("rb") as handle:
        project = tomllib.load(handle)["project"]
    extras = project.get("optional-dependencies", {})
    name = project["name"]
    for extra, requirements in extras.items():
        if not isinstance(requirements, list):
            raise SystemExit(f"{extra} extra is not a requirement list")
        for requirement in requirements:
            if requirement.split("[", 1)[0].strip().lower() == name.lower():
                raise SystemExit(f"{extra} extra recursively depends on {name}")
    print(f"python metadata: PASS ({len(extras)} extras, no recursive {name} dependency)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
