"""Create the PostgreSQL tables that Power BI reads.

Live charts come from order tables and the published Customer 360 outputs.
The predictive and holdout tables stay historical: they are model-evaluation
results, not scores that change when a new order arrives.

Power BI's PostgreSQL navigator lists tables, so the dashboard summaries are
saved as tables. Re-run this after a Customer 360 refresh, then refresh Power BI.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import BigInteger, Boolean, Numeric, String, text

from src.db_connection import engine

ROOT = Path(__file__).resolve().parents[1]
SQL_PATH = ROOT / "sql" / "powerbi_views.sql"
WORKBOOK = ROOT / "powerbi" / "Customer360_data.xlsx"

STATIC_SHEETS = (
    "prediction_probability_bins",
    "threshold_analysis",
    "prediction_kpis",
    "forecast_holdout_metrics",
    "segment_spending_profile",
    "model_evaluation",
)

LIVE_TABLES = (
    "monthly_revenue",
    "category_performance",
    "customer_segment_summary",
    "repeat_customer_summary",
    "geography_by_state",
    "payment_type_summary",
    "delivery_performance_summary",
    "review_score_distribution",
    "next_3_month_forecast",
    "forecast_history_and_future",
)


def apply_tables() -> None:
    sql = SQL_PATH.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql))


def _powerbi_types(frame: pd.DataFrame) -> dict:
    # Power BI's PostgreSQL reader fails on pandas double precision columns.
    types = {}
    for column, dtype in frame.dtypes.items():
        if pd.api.types.is_bool_dtype(dtype):
            types[column] = Boolean()
        elif pd.api.types.is_integer_dtype(dtype):
            types[column] = BigInteger()
        elif pd.api.types.is_float_dtype(dtype):
            types[column] = Numeric()
        else:
            types[column] = String()
    return types


def load_static_tables() -> None:
    for sheet in STATIC_SHEETS:
        frame = pd.read_excel(WORKBOOK, sheet)
        frame.to_sql(
            sheet,
            engine,
            schema="ecommerce",
            if_exists="replace",
            index=False,
            dtype=_powerbi_types(frame),
        )


def verify() -> dict[str, object]:
    with engine.connect() as conn:
        customers = conn.execute(
            text("SELECT coalesce(sum(customers), 0) FROM ecommerce.customer_segment_summary")
        ).scalar()
        revenue = conn.execute(
            text("SELECT round(sum(product_revenue)::numeric, 2) FROM ecommerce.monthly_revenue")
        ).scalar()
        orders = conn.execute(
            text("SELECT coalesce(sum(orders), 0) FROM ecommerce.monthly_revenue")
        ).scalar()
        forecast_rows = conn.execute(
            text("SELECT count(*) FROM ecommerce.next_3_month_forecast")
        ).scalar()
        counts = {}
        for name in LIVE_TABLES + STATIC_SHEETS:
            counts[name] = conn.execute(
                text(f'SELECT count(*) FROM ecommerce."{name}"')
            ).scalar()
    return {
        "customers": int(customers),
        "orders": int(orders),
        "revenue": float(revenue),
        "forecast_rows": int(forecast_rows),
        "tables": counts,
    }


def main() -> None:
    apply_tables()
    load_static_tables()
    result = verify()
    print("Power BI PostgreSQL sources are ready:")
    print(f"  customers: {result['customers']:,}")
    print(f"  delivered orders: {result['orders']:,}")
    print(f"  product revenue: {result['revenue']:,.2f}")
    print(f"  forecast months: {result['forecast_rows']}")
    for name, count in result["tables"].items():
        print(f"  ecommerce.{name}: {count:,} rows")


if __name__ == "__main__":
    main()
