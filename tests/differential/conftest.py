"""Pytest configuration for Moonlab cross-differential oracle suites."""

from __future__ import annotations

import os
import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--strict-p0",
        action="store_true",
        default=False,
        help="Fail hard on KNOWN_PRE_MERGE_P0 defects instead of marking xfail.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "known_pre_merge_p0: isolated probe targeting a confirmed pre-merge 33115942 P0 defect.",
    )


@pytest.fixture(scope="session")
def strict_p0(request: pytest.FixtureRequest) -> bool:
    env_val = os.environ.get("MOONLAB_STRICT_P0", "").strip().lower()
    return bool(request.config.getoption("--strict-p0") or env_val in ("1", "true", "yes"))
