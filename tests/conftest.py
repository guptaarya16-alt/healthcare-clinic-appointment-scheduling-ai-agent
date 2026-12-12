"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from scheduling_agent.data import ScheduleStore, load_store

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def sample_store() -> ScheduleStore:
    """A fresh copy of the synthetic data in data/ for every test (booking mutates the store)."""
    return load_store(DATA_DIR)
