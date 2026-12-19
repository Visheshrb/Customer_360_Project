"""Tests for ml.revenue_forecasting."""

from ml.model_loader import load_saved_revenue_forecast
from ml.revenue_forecasting import (
    FUTURE_MONTHS,
    build_monthly_product_revenue,
    forecast_by_name,
    run_revenue_forecast,
)


def test_build_monthly_product_revenue(modeling_tables):
    built = build_monthly_product_revenue(modeling_tables["orders"], modeling_tables["items"])
    history = built["y"]
    assert len(history) == 20
    assert history.index.is_monotonic_increasing
    assert history.isna().sum() == 0
    assert (history >= 0).all()
    assert str(history.index.min().date()) == "2017-01-01"
    assert str(history.index.max().date()) == "2018-08-01"


def test_run_revenue_forecast_produces_valid_horizon(modeling_tables):
    result = run_revenue_forecast(
        modeling_tables["orders"],
        modeling_tables["items"],
        horizon=FUTURE_MONTHS,
        save=False,
    )
    forecast = result["forecast"]
    assert result["selected_model"]
    assert len(forecast) == FUTURE_MONTHS
    assert forecast["forecast_product_revenue"].isna().sum() == 0
    assert (forecast["forecast_product_revenue"] >= 0).all()
    assert (forecast["lower_80"] <= forecast["forecast_product_revenue"]).all()
    assert (forecast["forecast_product_revenue"] <= forecast["upper_80"]).all()


def test_saved_naive_forecast_replays(modeling_tables):
    metadata, saved = load_saved_revenue_forecast()
    built = build_monthly_product_revenue(modeling_tables["orders"], modeling_tables["items"])
    point = forecast_by_name(metadata["selected_model"], built["y"], FUTURE_MONTHS)

    assert metadata["selected_model"] == "Naive"
    assert list(point.round(2)) == list(saved["forecast_product_revenue"].round(2))
