"""Load the models already saved under models/ and score without retraining."""

from __future__ import annotations

import json

import joblib
import pandas as pd

from ml.customer_segmentation import score_segments
from ml.preprocessing import (
    CUSTOMER_SEGMENTS_PATH,
    REPEAT_PURCHASE_METADATA_PATH,
    REPEAT_PURCHASE_MODEL_PATH,
    REVENUE_FORECAST_PATH,
    REVENUE_MODEL_PATH,
    SEGMENTATION_MODEL_PATH,
)
from ml.revenue_forecasting import forecast_by_name


def load_customer_segments() -> pd.DataFrame:
    """Customer segments already exported by the segmentation analysis."""
    if not CUSTOMER_SEGMENTS_PATH.exists():
        raise FileNotFoundError(f"Missing customer segment file: {CUSTOMER_SEGMENTS_PATH}")
    return pd.read_csv(CUSTOMER_SEGMENTS_PATH)


def load_segmentation_model() -> dict:
    if not SEGMENTATION_MODEL_PATH.exists():
        raise FileNotFoundError(
            "No saved segmentation model at "
            f"{SEGMENTATION_MODEL_PATH}. Fit one with "
            "customer_segmentation.train_customer_segmentation(..., save=True)."
        )
    return joblib.load(SEGMENTATION_MODEL_PATH)


def score_customer_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign segments to an RFM table using the saved K-Means model."""
    return score_segments(rfm, load_segmentation_model())


def load_repeat_purchase_model():
    """Return the fitted pipeline and the metadata written beside it."""
    if not REPEAT_PURCHASE_MODEL_PATH.exists() or not REPEAT_PURCHASE_METADATA_PATH.exists():
        raise FileNotFoundError(
            "Missing the repeat-purchase model or its metadata in "
            f"{REPEAT_PURCHASE_MODEL_PATH.parent}."
        )
    model = joblib.load(REPEAT_PURCHASE_MODEL_PATH)
    metadata = joblib.load(REPEAT_PURCHASE_METADATA_PATH)
    return model, metadata


def score_repeat_purchase(features: pd.DataFrame) -> pd.DataFrame:
    """Score first-order feature rows with the saved repeat-purchase model.

    Required columns are the feature list stored in the model metadata.
    Pass customer_unique_id as well when the result should stay identifiable.
    """
    model, metadata = load_repeat_purchase_model()
    required = list(metadata["features"])
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    probability = model.predict_proba(features[required])[:, 1]
    threshold = float(metadata["threshold"])
    scored = pd.DataFrame(index=features.index)
    for column in ("customer_unique_id", "first_order_id"):
        if column in features.columns:
            scored[column] = features[column].to_numpy()
    scored["repeat_purchase_probability"] = probability
    scored["repeat_purchase_prediction"] = (probability >= threshold).astype(int)
    scored["threshold_used"] = threshold
    scored["model"] = metadata["selected_model"]
    return scored


def load_saved_revenue_forecast() -> tuple[dict, pd.DataFrame]:
    """Read the selected forecast method and the saved three-month forecast."""
    if not REVENUE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing forecast selection file: {REVENUE_MODEL_PATH}")
    if not REVENUE_FORECAST_PATH.exists():
        raise FileNotFoundError(f"Missing saved forecast: {REVENUE_FORECAST_PATH}")
    metadata = json.loads(REVENUE_MODEL_PATH.read_text(encoding="utf-8"))
    forecast = pd.read_csv(REVENUE_FORECAST_PATH, parse_dates=["month"])
    return metadata, forecast


def forecast_with_saved_model(history: pd.Series, horizon: int = 3) -> pd.Series:
    """Apply the selected forecast method to a monthly product-revenue series.

    This returns the point forecast. The published 80% interval is in the
    saved forecast file from load_saved_revenue_forecast.
    """
    metadata, _forecast = load_saved_revenue_forecast()
    return forecast_by_name(metadata["selected_model"], history, horizon)
