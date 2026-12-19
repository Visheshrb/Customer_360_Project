"""Tests for ml.model_loader."""

from ml.model_loader import (
    forecast_with_saved_model,
    load_customer_segments,
    load_repeat_purchase_model,
    load_saved_revenue_forecast,
    load_segmentation_model,
    score_customer_segments,
    score_repeat_purchase,
)
from ml.preprocessing import (
    REPEAT_PURCHASE_METADATA_PATH,
    REPEAT_PURCHASE_MODEL_PATH,
    REVENUE_FORECAST_PATH,
    REVENUE_MODEL_PATH,
    SEGMENTATION_MODEL_PATH,
)
from ml.repeat_purchase import FEATURES, build_repeat_purchase_table
from ml.revenue_forecasting import build_monthly_product_revenue


def test_saved_model_files_exist():
    assert SEGMENTATION_MODEL_PATH.exists()
    assert REPEAT_PURCHASE_MODEL_PATH.exists()
    assert REPEAT_PURCHASE_METADATA_PATH.exists()
    assert REVENUE_MODEL_PATH.exists()
    assert REVENUE_FORECAST_PATH.exists()


def test_load_segmentation_model_without_retraining():
    artifact = load_segmentation_model()
    assert "model" in artifact
    assert "scaler" in artifact
    assert "segment_names" in artifact
    segments = load_customer_segments()
    scored = score_customer_segments(segments.head(100))
    assert len(scored) == 100
    assert scored["customer_segment"].notna().all()


def test_load_repeat_purchase_model_without_retraining(modeling_tables):
    model, metadata = load_repeat_purchase_model()
    assert hasattr(model, "predict_proba")
    assert metadata["selected_model"] == "Logistic Regression"
    assert metadata["features"] == FEATURES

    model_data, _ = build_repeat_purchase_table(
        modeling_tables["customers"],
        modeling_tables["orders"],
        modeling_tables["items"],
        modeling_tables["payments"],
    )
    scored = score_repeat_purchase(model_data.head(50))
    assert scored["repeat_purchase_probability"].between(0, 1).all()
    assert scored["repeat_purchase_prediction"].isin([0, 1]).all()


def test_load_saved_revenue_forecast_without_retraining(modeling_tables):
    metadata, forecast = load_saved_revenue_forecast()
    assert metadata["selected_model"] == "Naive"
    assert len(forecast) == 3
    built = build_monthly_product_revenue(modeling_tables["orders"], modeling_tables["items"])
    point = forecast_with_saved_model(built["y"], horizon=3)
    assert len(point) == 3
    assert list(point.round(2)) == list(forecast["forecast_product_revenue"].round(2))
