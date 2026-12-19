"""Shared pytest fixtures generating isolated temporary CV artifacts."""

from __future__ import annotations

from pathlib import Path
import pytest

from utils.sample_generator import generate_all_samples


@pytest.fixture()
def sample_workspace(tmp_path: Path) -> dict[str, str]:
    """Generate a fresh isolated sample dataset and model workspace per test."""
    return generate_all_samples(base_dir=tmp_path)
