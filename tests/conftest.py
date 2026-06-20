"""Shared pytest fixtures: generate synthetic data once per test session."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.gen_synthetic import generate

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures():
    """Ensure synthetic fixtures exist and return parsed labels.json.

    Fixtures are regenerated with a fixed seed so the suite is deterministic and
    does not depend on a prior manual run of gen_synthetic.
    """
    generate(FIXTURE_DIR, count=12, width=640, height=480, seed=42)
    with (FIXTURE_DIR / "labels.json").open("r", encoding="utf-8") as handle:
        labels = json.load(handle)
    labels["dir"] = FIXTURE_DIR
    return labels
