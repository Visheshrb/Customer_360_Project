"""Tests for ml.preprocessing."""

import ml
from ml.preprocessing import (
    POSTGRES_MODELING_TABLES,
    load_cleaned_table,
    load_modeling_tables,
    load_postgres_table,
)


def test_ml_package_imports():
    assert ml.__doc__ is not None
    assert "Reusable Customer 360 models" in ml.__doc__


def test_load_modeling_tables_from_csv():
    tables = load_modeling_tables()
    assert set(tables) == {"customers", "orders", "items", "payments"}
    assert len(tables["customers"]) == 99441
    assert len(tables["orders"]) == 99441
    assert len(tables["items"]) == 112650
    assert len(tables["payments"]) == 103886
    assert "order_purchase_timestamp" in tables["orders"].columns
    assert tables["orders"]["order_purchase_timestamp"].notna().any()


def test_load_cleaned_table_missing_raises():
    try:
        load_cleaned_table("does_not_exist")
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised


def test_load_postgres_modeling_tables(postgres_tables):
    tables = postgres_tables
    assert set(tables) == set(POSTGRES_MODELING_TABLES)
    assert all(not frame.empty for frame in tables.values())

    required = {
        "customers": {"customer_id", "customer_unique_id", "customer_state"},
        "orders": {"order_id", "customer_id", "order_status", "order_purchase_timestamp"},
        "items": {"order_id", "price", "freight_value"},
        "payments": {"order_id", "payment_type", "payment_value", "payment_installments"},
    }
    for key, columns in required.items():
        assert columns.issubset(tables[key].columns)


def test_load_postgres_table_rejects_unknown_name():
    try:
        load_postgres_table("not_a_real_table")
        raised = False
    except ValueError:
        raised = True
    assert raised
