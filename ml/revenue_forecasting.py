"""Monthly product-revenue forecasts for delivered orders.

History before January 2017 is excluded because those months are sparse and
November 2016 has no orders. The model is chosen by rolling one-step MAE when
that evaluation exists, otherwise by holdout WAPE.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt

from ml.preprocessing import REVENUE_MODEL_PATH, REVENUE_REPORT_DIR

ANALYSIS_START = pd.Timestamp("2017-01-01")
FUTURE_MONTHS = 3
MIN_HISTORY = 12
MIN_ROLLING_TRAIN = 12
Z80 = 1.2816


def build_monthly_product_revenue(
    orders: pd.DataFrame,
    items: pd.DataFrame,
) -> dict[str, pd.DataFrame | pd.Series]:
    """Monthly product revenue from January 2017 through the last complete observed month."""
    delivered = (
        orders.loc[orders["order_status"].eq("delivered"), ["order_id", "order_purchase_timestamp"]]
        .dropna()
        .copy()
    )
    revenue_items = items.merge(delivered, on="order_id", how="inner", validate="many_to_one")
    revenue_items["month"] = revenue_items["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    monthly_raw = (
        revenue_items.groupby("month")
        .agg(
            product_revenue=("price", "sum"),
            freight_revenue=("freight_value", "sum"),
            orders=("order_id", "nunique"),
            items_sold=("price", "size"),
        )
        .sort_index()
    )
    monthly_raw["total_revenue_including_freight"] = (
        monthly_raw["product_revenue"] + monthly_raw["freight_revenue"]
    )

    monthly = monthly_raw.loc[monthly_raw.index >= ANALYSIS_START].copy()
    if monthly.empty:
        raise ValueError("No delivered-order revenue on or after January 2017.")
    full_index = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
    missing_months = full_index.difference(monthly.index)
    if len(missing_months):
        raise ValueError(
            "Gaps inside the analysis window: " + ", ".join(str(day.date()) for day in missing_months)
        )

    monthly = monthly.reindex(full_index)
    monthly.index.name = "month"
    history = monthly["product_revenue"].astype(float)
    history.index.freq = "MS"
    return {"monthly_raw": monthly_raw, "monthly": monthly, "y": history}


def _future_index(train: pd.Series, horizon: int) -> pd.DatetimeIndex:
    start = train.index[-1] + pd.offsets.MonthBegin(1)
    return pd.date_range(start, periods=horizon, freq="MS")


def forecast_naive(train: pd.Series, horizon: int) -> pd.Series:
    return pd.Series([train.iloc[-1]] * horizon, index=_future_index(train, horizon))


def forecast_seasonal_naive(train: pd.Series, horizon: int, season: int = 12) -> pd.Series:
    if len(train) < season:
        return forecast_naive(train, horizon)
    values = [train.iloc[-season + (step % season)] for step in range(horizon)]
    return pd.Series(values, index=_future_index(train, horizon))


def forecast_moving_average(train: pd.Series, horizon: int, window: int = 3) -> pd.Series:
    return pd.Series([train.iloc[-window:].mean()] * horizon, index=_future_index(train, horizon))


def forecast_drift(train: pd.Series, horizon: int) -> pd.Series:
    slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
    values = train.iloc[-1] + slope * np.arange(1, horizon + 1)
    return pd.Series(values, index=_future_index(train, horizon))


def forecast_holt(train: pd.Series, horizon: int) -> pd.Series:
    fit = Holt(train, damped_trend=True, initialization_method="estimated").fit(optimized=True)
    return fit.forecast(horizon)


def forecast_ets(train: pd.Series, horizon: int) -> pd.Series:
    if len(train) < 24:
        raise ValueError("Need at least 24 training months for 12-month seasonal ETS.")
    fit = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
        initialization_method="estimated",
    ).fit(optimized=True)
    return fit.forecast(horizon)


def available_forecasters(train_length: int) -> dict:
    forecasters = {
        "Naive": forecast_naive,
        "Seasonal Naive": forecast_seasonal_naive,
        "Moving Average (3m)": forecast_moving_average,
        "Drift": forecast_drift,
        "Damped Holt": forecast_holt,
    }
    if train_length >= 24:
        forecasters["Additive Seasonal ETS"] = forecast_ets
    return forecasters


def forecast_by_name(name: str, history: pd.Series, horizon: int) -> pd.Series:
    forecasters = available_forecasters(len(history))
    forecasters["Additive Seasonal ETS"] = forecast_ets
    if name not in forecasters:
        known = ", ".join(forecasters)
        raise KeyError(f"Unknown forecast model '{name}'. Known models: {known}.")
    return forecasters[name](history, horizon)


def _wape(actual, predicted) -> float:
    denominator = np.abs(np.asarray(actual)).sum()
    if not denominator:
        return np.nan
    return np.abs(np.asarray(actual) - np.asarray(predicted)).sum() / denominator * 100


def holdout_metrics(actual: pd.Series, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, prediction in forecasts.items():
        predicted = np.asarray(prediction)
        observed = actual.to_numpy()
        rows.append({
            "model": name,
            "MAE": mean_absolute_error(observed, predicted),
            "RMSE": float(np.sqrt(mean_squared_error(observed, predicted))),
            "WAPE_pct": _wape(observed, predicted),
        })
    return pd.DataFrame(rows).sort_values("WAPE_pct").reset_index(drop=True)


def rolling_origin(history: pd.Series, forecasters: dict) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    rows = []
    for origin in range(MIN_ROLLING_TRAIN, len(history)):
        train = history.iloc[:origin]
        actual = float(history.iloc[origin])
        for name, function in forecasters.items():
            try:
                prediction = float(function(train, 1).iloc[0])
            except Exception:
                continue
            rows.append({
                "model": name,
                "forecast_month": history.index[origin],
                "actual": actual,
                "prediction": prediction,
                "absolute_error": abs(actual - prediction),
                "squared_error": (actual - prediction) ** 2,
            })
    if not rows:
        return pd.DataFrame(), None
    rolling = pd.DataFrame(rows)
    summary = (
        rolling.groupby("model")
        .agg(
            rolling_MAE=("absolute_error", "mean"),
            rolling_RMSE=("squared_error", lambda errors: float(np.sqrt(errors.mean()))),
            observations=("absolute_error", "count"),
        )
        .sort_values("rolling_MAE")
    )
    return rolling, summary


def _forecast_frame(point: pd.Series, rmse: float) -> pd.DataFrame:
    horizon = np.arange(1, len(point) + 1)
    values = np.asarray(point, dtype=float)
    frame = pd.DataFrame(
        {
            "forecast_product_revenue": values,
            "lower_80": np.maximum(0, values - Z80 * rmse * np.sqrt(horizon)),
            "upper_80": values + Z80 * rmse * np.sqrt(horizon),
        },
        index=point.index,
    )
    frame.index.name = "month"
    return frame


def run_revenue_forecast(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    *,
    horizon: int = FUTURE_MONTHS,
    save: bool = False,
) -> dict:
    built = build_monthly_product_revenue(orders, items)
    history = built["y"]
    if len(history) < MIN_HISTORY:
        raise ValueError("At least 12 monthly observations are required for this forecasting workflow.")

    test_months = min(6, max(3, len(history) // 5))
    train, test = history.iloc[:-test_months], history.iloc[-test_months:]
    forecasters = available_forecasters(len(train))
    holdout = {}
    skipped = []
    for name, function in forecasters.items():
        try:
            holdout[name] = function(train, len(test))
        except Exception as exc:
            skipped.append({"model": name, "error": str(exc)})
    if not holdout:
        raise RuntimeError("Every forecast model failed on the holdout window.")

    metrics = holdout_metrics(test, holdout)
    rolling, summary = rolling_origin(history, forecasters)
    if summary is not None:
        selected = summary.index[0]
        selected_rmse = float(summary.loc[selected, "rolling_RMSE"])
        selection_metric = "rolling one-step MAE"
    else:
        selected = metrics.iloc[0]["model"]
        selected_rmse = float(metrics.set_index("model").loc[selected, "RMSE"])
        selection_metric = "holdout WAPE"

    point = forecasters[selected](history, horizon)
    forecast = _forecast_frame(point, selected_rmse)
    result = {
        "monthly_raw": built["monthly_raw"],
        "monthly": built["monthly"],
        "history": history,
        "holdout_metrics": metrics,
        "rolling": rolling,
        "rolling_summary": summary,
        "skipped": skipped,
        "selected_model": selected,
        "selection_metric": selection_metric,
        "forecast": forecast,
    }
    if save:
        save_revenue_forecast(result)
    return result


def save_revenue_forecast(result: dict) -> None:
    REVENUE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REVENUE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result["monthly"].to_csv(REVENUE_REPORT_DIR / "monthly_revenue_history.csv")
    result["monthly_raw"].to_csv(REVENUE_REPORT_DIR / "monthly_revenue_history_full_unfilled.csv")
    result["holdout_metrics"].to_csv(REVENUE_REPORT_DIR / "holdout_model_metrics.csv", index=False)
    if result["rolling_summary"] is not None:
        result["rolling"].drop(columns="squared_error").to_csv(
            REVENUE_REPORT_DIR / "rolling_origin_predictions.csv", index=False
        )
        result["rolling_summary"].to_csv(REVENUE_REPORT_DIR / "rolling_origin_summary.csv")
    result["forecast"].to_csv(REVENUE_REPORT_DIR / "next_3_month_revenue_forecast.csv")
    history = result["history"]
    payload = {
        "selected_model": result["selected_model"],
        "selection_metric": result["selection_metric"],
        "training_window": [str(history.index.min().date()), str(history.index.max().date())],
        "forecast_months": [str(day.date()) for day in result["forecast"].index],
        "interval": "approx. 80% from rolling RMSE * sqrt(horizon)",
    }
    REVENUE_MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
