"""Load the cleaned Olist tables used by the Customer 360 models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

SEGMENTATION_DIR = MODELS_DIR / "segmentation"
REPEAT_PURCHASE_DIR = MODELS_DIR / "repeat_purchase"
REVENUE_FORECAST_DIR = MODELS_DIR / "revenue_forecasting"

SEGMENTATION_MODEL_PATH = SEGMENTATION_DIR / "segmentation_model.joblib"
REPEAT_PURCHASE_MODEL_PATH = REPEAT_PURCHASE_DIR / "repeat_purchase_model.joblib"
REPEAT_PURCHASE_METADATA_PATH = REPEAT_PURCHASE_DIR / "model_metadata.joblib"
REVENUE_MODEL_PATH = REVENUE_FORECAST_DIR / "selected_model.json"
CUSTOMER_SEGMENTS_PATH = PROCESSED_DIR / "customer_segments.csv"

REPEAT_PURCHASE_REPORT_DIR = REPORTS_DIR / "repeat_purchase"
REVENUE_REPORT_DIR = REPORTS_DIR / "revenue_forecasting"
REVENUE_FORECAST_PATH = REVENUE_REPORT_DIR / "next_3_month_revenue_forecast.csv"

POSTGRES_SCHEMA = "ecommerce"
POSTGRES_MODELING_TABLES = {
    "customers": "customers",
    "orders": "orders",
    "items": "order_items",
    "payments": "payments",
}

_ORDER_DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
_ITEM_DATE_COLUMNS = ["shipping_limit_date"]


def load_cleaned_table(name: str) -> pd.DataFrame:
    """Read one table from data/processed, for example 'orders' or 'payments'."""
    path = PROCESSED_DIR / f"{name}_cleaned.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing cleaned table: {path}")
    return pd.read_csv(path, low_memory=False)


def _parse_dates(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


def load_modeling_tables() -> dict[str, pd.DataFrame]:
    """Load the four cleaned CSV tables the models use during local development."""
    customers = load_cleaned_table("customers")
    orders = _parse_dates(load_cleaned_table("orders"), _ORDER_DATE_COLUMNS)
    items = _parse_dates(load_cleaned_table("order_items"), _ITEM_DATE_COLUMNS)
    payments = load_cleaned_table("payments")
    return {
        "customers": customers,
        "orders": orders,
        "items": items,
        "payments": payments,
    }


def get_db_engine():
    """Return the shared PostgreSQL engine from src/db_connection.py."""
    from src.db_connection import engine

    return engine


def load_postgres_table(
    table_name: str, *, schema: str = POSTGRES_SCHEMA, connection=None
) -> pd.DataFrame:
    """Read one table from the ecommerce PostgreSQL schema."""
    allowed = set(POSTGRES_MODELING_TABLES.values()) | {
        "products",
        "reviews",
        "sellers",
        "category_translation",
        "geolocation",
    }
    if table_name not in allowed:
        raise ValueError(f"Unsupported PostgreSQL table: {table_name}")

    db = connection if connection is not None else get_db_engine()
    namespace = db.dialect.identifier_preparer.quote_schema(schema)
    frame = pd.read_sql(f'SELECT * FROM {namespace}."{table_name}"', db)
    if table_name == "orders":
        frame = _parse_dates(frame, _ORDER_DATE_COLUMNS)
    elif table_name == "order_items":
        frame = _parse_dates(frame, _ITEM_DATE_COLUMNS)
    return frame


def load_postgres_modeling_tables() -> dict[str, pd.DataFrame]:
    """Read one consistent snapshot even if new orders arrive during the run."""
    with get_db_engine().connect() as connection:
        connection.execution_options(isolation_level="REPEATABLE READ")
        return {
            key: load_postgres_table(table_name, connection=connection)
            for key, table_name in POSTGRES_MODELING_TABLES.items()
        }
