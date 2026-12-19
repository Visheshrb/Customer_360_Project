"""Check whether Customer 360 inputs, scores and later outcomes still look healthy.

The refresh can succeed and still publish weaker scores. This module records one
snapshot after each refresh, compares it with the first saved baseline, and
returns warnings. Warnings do not block publishing.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, roc_auc_score

from ml.customer_segmentation import HIGH_VALUE, LAPSED, RECENT_LOW_SPEND
from ml.repeat_purchase import FEATURES, build_repeat_purchase_table
from ml.revenue_forecasting import build_monthly_product_revenue

MONITORING_TABLE = "customer360_monitoring"
BASELINE_TABLE = "customer360_monitoring_baseline"

SCORE_SHIFT = 0.05
FLAGGED_SHARE_SHIFT = 0.10
SEGMENT_SHARE_SHIFT = 0.10
MISSING_FEATURE_LIMIT = 0.05
MISSING_FEATURE_SHIFT = 0.02
MEDIAN_SPEND_SHIFT = 0.25
ROC_AUC_DROP = 0.05
AVERAGE_PRECISION_DROP = 0.015
FORECAST_ABS_PCT_ERROR = 0.20

BASELINE_FIELDS = (
    "customers",
    "mean_repeat_score",
    "flagged_share",
    "high_value_share",
    "lapsed_share",
    "recent_low_spend_share",
    "missing_feature_rate",
    "median_monetary",
    "roc_auc",
    "average_precision",
    "forecast_model",
)

SNAPSHOT_FIELDS = (
    "checked_at",
    "status",
    "alert_count",
    "alerts_json",
    "customers",
    "delivered_orders",
    "median_recency_days",
    "median_frequency",
    "median_monetary",
    "missing_feature_rate",
    "distinct_states",
    "mean_repeat_score",
    "median_repeat_score",
    "flagged_share",
    "high_value_share",
    "lapsed_share",
    "recent_low_spend_share",
    "forecast_model",
    "last_observed_month",
    "last_month_actual_revenue",
    "next_month_forecast",
    "labeled_customers",
    "observed_repeat_rate",
    "roc_auc",
    "average_precision",
    "precision_at_threshold",
    "previous_forecast_month",
    "previous_forecast_revenue",
    "previous_forecast_actual",
    "forecast_abs_pct_error",
)


def _as_float(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def _share(mask: pd.Series) -> float:
    if mask.empty:
        return 0.0
    return float(mask.mean())


def _month_text(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(pd.Timestamp(value).date())


def _segment_share(profiles: pd.DataFrame, name: str) -> float:
    return _share(profiles["customer_segment"].eq(name))


def _labeled_metrics(tables: dict[str, pd.DataFrame], predictions: pd.DataFrame) -> dict:
    features, _scored_through = build_repeat_purchase_table(
        tables["customers"],
        tables["orders"],
        tables["items"],
        tables["payments"],
        eligible_only=False,
    )
    missing_feature_rate = float(features[FEATURES].isna().any(axis=1).mean()) if len(features) else 0.0
    labeled = features.loc[features["repeat_within_180d"].notna(), ["customer_unique_id", "repeat_within_180d"]]
    scored = labeled.merge(
        predictions[
            [
                "customer_unique_id",
                "repeat_purchase_probability",
                "repeat_purchase_prediction",
            ]
        ],
        on="customer_unique_id",
        how="inner",
        validate="one_to_one",
    )
    result = {
        "missing_feature_rate": missing_feature_rate,
        "labeled_customers": int(len(scored)),
        "observed_repeat_rate": None,
        "roc_auc": None,
        "average_precision": None,
        "precision_at_threshold": None,
    }
    if scored.empty:
        return result

    actual = scored["repeat_within_180d"].astype(int)
    probability = scored["repeat_purchase_probability"].astype(float)
    predicted = scored["repeat_purchase_prediction"].astype(int)
    result["observed_repeat_rate"] = float(actual.mean())
    result["precision_at_threshold"] = float(precision_score(actual, predicted, zero_division=0))
    if actual.nunique() == 2:
        result["roc_auc"] = float(roc_auc_score(actual, probability))
        result["average_precision"] = float(average_precision_score(actual, probability))
    return result


def _forecast_outcome(
    tables: dict[str, pd.DataFrame],
    previous_forecast: pd.DataFrame | None,
) -> dict:
    history = build_monthly_product_revenue(tables["orders"], tables["items"])["y"]
    last_month = pd.Timestamp(history.index[-1])
    last_actual = float(history.iloc[-1])
    result = {
        "last_observed_month": _month_text(last_month),
        "last_month_actual_revenue": last_actual,
        "previous_forecast_month": None,
        "previous_forecast_revenue": None,
        "previous_forecast_actual": None,
        "forecast_abs_pct_error": None,
    }
    if previous_forecast is None or previous_forecast.empty:
        return result

    previous = previous_forecast.copy()
    previous["month"] = pd.to_datetime(previous["month"])
    match = previous.loc[previous["month"].eq(last_month)]
    if match.empty:
        return result

    predicted = float(match.iloc[0]["forecast_product_revenue"])
    result["previous_forecast_month"] = _month_text(last_month)
    result["previous_forecast_revenue"] = predicted
    result["previous_forecast_actual"] = last_actual
    if last_actual:
        result["forecast_abs_pct_error"] = abs(last_actual - predicted) / abs(last_actual)
    return result


def collect_metrics(
    tables: dict[str, pd.DataFrame],
    outputs: dict[str, pd.DataFrame],
    previous_forecast: pd.DataFrame | None = None,
) -> dict:
    """Measure the current snapshot. Outcome fields stay empty until truth exists."""
    profiles = outputs["customer360_profiles"]
    predictions = outputs["customer360_predictions"]
    forecast = outputs["customer360_revenue_forecast"]
    labeled = _labeled_metrics(tables, predictions)
    outcome = _forecast_outcome(tables, previous_forecast)
    delivered_orders = int(
        tables["orders"]["order_status"].eq("delivered").sum()
    )
    next_month = forecast.sort_values("month").iloc[0]
    return {
        "customers": int(len(profiles)),
        "delivered_orders": delivered_orders,
        "median_recency_days": _as_float(profiles["recency_days"].median()),
        "median_frequency": _as_float(profiles["frequency"].median()),
        "median_monetary": _as_float(profiles["monetary"].median()),
        "missing_feature_rate": labeled["missing_feature_rate"],
        "distinct_states": int(profiles["customer_state"].nunique(dropna=True)),
        "mean_repeat_score": _as_float(predictions["repeat_purchase_probability"].mean()),
        "median_repeat_score": _as_float(predictions["repeat_purchase_probability"].median()),
        "flagged_share": _share(predictions["repeat_purchase_prediction"].eq(1)),
        "high_value_share": _segment_share(profiles, HIGH_VALUE),
        "lapsed_share": _segment_share(profiles, LAPSED),
        "recent_low_spend_share": _segment_share(profiles, RECENT_LOW_SPEND),
        "forecast_model": str(forecast["model"].iloc[0]),
        "next_month_forecast": _as_float(next_month["forecast_product_revenue"]),
        "labeled_customers": labeled["labeled_customers"],
        "observed_repeat_rate": labeled["observed_repeat_rate"],
        "roc_auc": labeled["roc_auc"],
        "average_precision": labeled["average_precision"],
        "precision_at_threshold": labeled["precision_at_threshold"],
        **outcome,
    }


def _alert(metric: str, message: str, current, baseline=None) -> dict:
    return {
        "metric": metric,
        "message": message,
        "current": current,
        "baseline": baseline,
    }


def compare_with_baseline(metrics: dict, baseline: dict | None) -> list[dict]:
    """Return warnings for large moves versus the first saved snapshot."""
    alerts = []
    missing = metrics.get("missing_feature_rate")
    if missing is not None and missing > MISSING_FEATURE_LIMIT:
        alerts.append(_alert(
            "missing_feature_rate",
            f"Missing model features rose to {missing:.1%}.",
            missing,
        ))

    error = metrics.get("forecast_abs_pct_error")
    if error is not None and error > FORECAST_ABS_PCT_ERROR:
        alerts.append(_alert(
            "forecast_abs_pct_error",
            (
                "Last month's revenue missed the earlier forecast by "
                f"{error:.1%}."
            ),
            error,
        ))

    if not baseline:
        return alerts

    customers = metrics["customers"]
    baseline_customers = baseline.get("customers")
    if baseline_customers is not None and customers < baseline_customers:
        alerts.append(_alert(
            "customers",
            f"Customer count dropped from {int(baseline_customers):,} to {customers:,}.",
            customers,
            int(baseline_customers),
        ))

    mean_score = metrics.get("mean_repeat_score")
    baseline_score = baseline.get("mean_repeat_score")
    if mean_score is not None and baseline_score is not None:
        if abs(mean_score - baseline_score) > SCORE_SHIFT:
            alerts.append(_alert(
                "mean_repeat_score",
                f"Mean repeat score moved from {baseline_score:.3f} to {mean_score:.3f}.",
                mean_score,
                baseline_score,
            ))

    flagged = metrics.get("flagged_share")
    baseline_flagged = baseline.get("flagged_share")
    if flagged is not None and baseline_flagged is not None:
        if abs(flagged - baseline_flagged) > FLAGGED_SHARE_SHIFT:
            alerts.append(_alert(
                "flagged_share",
                (
                    "Share of customers flagged as likely repeat buyers moved from "
                    f"{baseline_flagged:.1%} to {flagged:.1%}."
                ),
                flagged,
                baseline_flagged,
            ))

    for field, label in (
        ("high_value_share", "High-Value"),
        ("lapsed_share", "Lapsed"),
        ("recent_low_spend_share", "Recent Low-Spend"),
    ):
        current = metrics.get(field)
        previous = baseline.get(field)
        if current is None or previous is None:
            continue
        if abs(current - previous) > SEGMENT_SHARE_SHIFT:
            alerts.append(_alert(
                field,
                f"{label} segment share moved from {previous:.1%} to {current:.1%}.",
                current,
                previous,
            ))

    baseline_missing = baseline.get("missing_feature_rate")
    if missing is not None and baseline_missing is not None:
        if missing - baseline_missing > MISSING_FEATURE_SHIFT:
            alerts.append(_alert(
                "missing_feature_rate",
                (
                    "Missing model features increased from "
                    f"{baseline_missing:.1%} to {missing:.1%}."
                ),
                missing,
                baseline_missing,
            ))

    spend = metrics.get("median_monetary")
    baseline_spend = baseline.get("median_monetary")
    if spend is not None and baseline_spend:
        relative = abs(spend - baseline_spend) / abs(baseline_spend)
        if relative > MEDIAN_SPEND_SHIFT:
            alerts.append(_alert(
                "median_monetary",
                f"Median customer spend moved from {baseline_spend:.2f} to {spend:.2f}.",
                spend,
                baseline_spend,
            ))

    roc_auc = metrics.get("roc_auc")
    baseline_roc = baseline.get("roc_auc")
    if roc_auc is not None and baseline_roc is not None and baseline_roc - roc_auc > ROC_AUC_DROP:
        alerts.append(_alert(
            "roc_auc",
            f"Repeat-purchase ROC-AUC dropped from {baseline_roc:.3f} to {roc_auc:.3f}.",
            roc_auc,
            baseline_roc,
        ))

    average_precision = metrics.get("average_precision")
    baseline_ap = baseline.get("average_precision")
    if (
        average_precision is not None
        and baseline_ap is not None
        and baseline_ap - average_precision > AVERAGE_PRECISION_DROP
    ):
        alerts.append(_alert(
            "average_precision",
            (
                "Repeat-purchase average precision dropped from "
                f"{baseline_ap:.3f} to {average_precision:.3f}."
            ),
            average_precision,
            baseline_ap,
        ))

    model = metrics.get("forecast_model")
    baseline_model = baseline.get("forecast_model")
    if model and baseline_model and model != baseline_model:
        alerts.append(_alert(
            "forecast_model",
            f"Selected forecast method changed from {baseline_model} to {model}.",
            model,
            baseline_model,
        ))
    return alerts


def evaluate_monitoring(
    tables: dict[str, pd.DataFrame],
    outputs: dict[str, pd.DataFrame],
    *,
    previous_forecast: pd.DataFrame | None = None,
    baseline: dict | None = None,
    checked_at: datetime | None = None,
) -> dict:
    """Build one monitoring snapshot and compare it with the saved baseline."""
    metrics = collect_metrics(tables, outputs, previous_forecast)
    alerts = compare_with_baseline(metrics, baseline)
    if baseline is None:
        status = "baseline_created"
    elif alerts:
        status = "warning"
    else:
        status = "ok"
    snapshot = {
        "checked_at": (checked_at or datetime.now(timezone.utc)).isoformat(),
        "status": status,
        "alert_count": len(alerts),
        "alerts": alerts,
        **metrics,
    }
    return snapshot


def snapshot_to_frame(snapshot: dict) -> pd.DataFrame:
    """Convert one snapshot into a single PostgreSQL row."""
    row = {field: snapshot.get(field) for field in SNAPSHOT_FIELDS if field != "alerts_json"}
    row["alerts_json"] = json.dumps(snapshot.get("alerts", []))
    return pd.DataFrame([row], columns=list(SNAPSHOT_FIELDS))


def baseline_to_frame(snapshot: dict) -> pd.DataFrame:
    row = {field: snapshot.get(field) for field in BASELINE_FIELDS}
    row["checked_at"] = snapshot["checked_at"]
    return pd.DataFrame([row])


def parse_alerts(value) -> list[dict]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value:
        return json.loads(value)
    return []
