"""Shared fixtures for Customer 360 ML tests."""

from __future__ import annotations

import pytest

from ml.preprocessing import load_modeling_tables, load_postgres_modeling_tables


@pytest.fixture(scope="session")
def modeling_tables():
    """Cleaned CSV tables used by most model tests."""
    return load_modeling_tables()


@pytest.fixture(scope="session")
def postgres_tables():
    """Live PostgreSQL ecommerce tables used by integration checks."""
    return load_postgres_modeling_tables()
