"""End-to-end checks that connect PostgreSQL data with the ML package."""

import pandas as pd

from integration.build_customer360 import (
    FORECAST_TABLE,
    PREDICTION_TABLE,
    PROFILE_TABLE,
    build_outputs,
    read_output_counts,
)
from ml.model_loader import load_saved_revenue_forecast
from ml.preprocessing import get_db_engine
from ml.revenue_forecasting import build_monthly_product_revenue, forecast_by_name


def test_postgres_tables_match_expected_counts(postgres_tables):
    counts = pd.read_sql("""
        SELECT (SELECT count(*) FROM ecommerce.customers) AS customers,
               (SELECT count(*) FROM ecommerce.orders) AS orders,
               (SELECT count(*) FROM ecommerce.order_items) AS items,
               (SELECT count(*) FROM ecommerce.payments) AS payments
    """, get_db_engine()).iloc[0].to_dict()
    assert {key: len(frame) for key, frame in postgres_tables.items()} == counts


def test_customer360_output_from_postgres(postgres_tables):
    """Run the real integration builder and validate all three outputs."""
    outputs = build_outputs(postgres_tables)
    profiles = outputs[PROFILE_TABLE]
    predictions = outputs[PREDICTION_TABLE]
    forecast = outputs[FORECAST_TABLE]

    orders = postgres_tables["orders"]
    delivered = orders.loc[orders["order_status"] == "delivered"]
    expected = set(delivered.merge(postgres_tables["customers"], on="customer_id")["customer_unique_id"])
    assert set(profiles["customer_unique_id"]) == set(predictions["customer_unique_id"]) == expected
    assert profiles["frequency"].sum() == len(delivered)
    assert len(forecast) == 3
    assert profiles["customer_unique_id"].is_unique
    assert predictions["customer_unique_id"].is_unique
    assert predictions["repeat_purchase_probability"].between(0, 1).all()
    assert predictions["repeat_purchase_prediction"].isin([0, 1]).all()
    assert profiles["customer_segment"].notna().all()
    assert (profiles["monetary"] >= 0).all()

    profile_columns = {
        "customer_unique_id",
        "customer_segment",
        "cluster",
        "monetary",
        "frequency",
        "recency_days",
    }
    prediction_columns = {
        "customer_unique_id",
        "repeat_purchase_probability",
        "repeat_purchase_prediction",
    }
    assert profile_columns.issubset(profiles.columns)
    assert prediction_columns.issubset(predictions.columns)


def test_saved_customer360_tables_can_be_read_back():
    counts = read_output_counts()
    assert counts[PROFILE_TABLE] == counts[PREDICTION_TABLE] > 0
    assert counts[FORECAST_TABLE] == 3
    unmatched = pd.read_sql("""
        SELECT count(*) AS missing FROM ecommerce.customer360_profiles p
        FULL JOIN ecommerce.customer360_predictions r USING (customer_unique_id)
        WHERE p.customer_unique_id IS NULL OR r.customer_unique_id IS NULL
    """, get_db_engine())
    assert unmatched["missing"].iat[0] == 0


def test_postgres_revenue_forecast_matches_saved_model(postgres_tables):
    metadata, saved = load_saved_revenue_forecast()
    built = build_monthly_product_revenue(postgres_tables["orders"], postgres_tables["items"])
    start, end = metadata["training_window"]
    history = built["y"].loc[start:end]
    point = forecast_by_name(metadata["selected_model"], history, 3)

    assert len(history) == 20
    assert metadata["selected_model"] == "Naive"
    assert list(pd.Series(point).round(2)) == list(saved["forecast_product_revenue"].round(2))


def test_postgres_includes_original_csv_customers(postgres_tables, modeling_tables):
    original = set(modeling_tables["customers"]["customer_unique_id"])
    assert original.issubset(postgres_tables["customers"]["customer_unique_id"])
