"""Shared test fixtures."""

from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    """Return the repository root for configuration integration tests."""
    return Path(__file__).resolve().parents[1]
