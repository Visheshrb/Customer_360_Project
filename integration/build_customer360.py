"""Build Customer 360 outputs from PostgreSQL and save them back to PostgreSQL."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import func, inspect, select, table, text
from sqlalchemy.schema import CreateSchema

from ml.customer_segmentation import build_customer_rfm
from ml.model_loader import score_customer_segments, score_repeat_purchase
from ml.monitoring import (
    BASELINE_TABLE,
    MONITORING_TABLE,
    baseline_to_frame,
    evaluate_monitoring,
    parse_alerts,
    snapshot_to_frame,
)
from ml.preprocessing import (
    POSTGRES_SCHEMA,
    get_db_engine,
    load_postgres_modeling_tables,
)
from ml.repeat_purchase import build_repeat_purchase_table
from ml.revenue_forecasting import FUTURE_MONTHS, run_revenue_forecast

PROFILE_TABLE = "customer360_profiles"
PREDICTION_TABLE = "customer360_predictions"
FORECAST_TABLE = "customer360_revenue_forecast"
OUTPUT_TABLES = (PROFILE_TABLE, PREDICTION_TABLE, FORECAST_TABLE)


def _latest_customer_details(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """Return the latest known city and state for each delivered customer."""
    details = (
        orders.loc[
            orders["order_status"].eq("delivered"),
            ["customer_id", "order_purchase_timestamp", "order_id"],
        ]
        .merge(
            customers[
                [
                    "customer_id",
                    "customer_unique_id",
                    "customer_city",
                    "customer_state",
                ]
            ].drop_duplicates("customer_id"),
            on="customer_id",
            how="left",
            validate="many_to_one",
        )
        .sort_values(["customer_unique_id", "order_purchase_timestamp", "order_id"])
        .drop_duplicates("customer_unique_id", keep="last")
    )
    if details.empty or details[["customer_unique_id", "order_purchase_timestamp"]].isna().any().any():
        raise ValueError("Delivered orders require valid customers and timestamps.")
    return details[
        ["customer_unique_id", "customer_city", "customer_state"]
    ].reset_index(drop=True)


def build_outputs(tables: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    """Build the three outputs from PostgreSQL, or from an in-memory test snapshot."""
    if tables is None:
        tables = load_postgres_modeling_tables()
    customer_details = _latest_customer_details(tables["customers"], tables["orders"])

    rfm, snapshot_date = build_customer_rfm(
        tables["orders"],
        tables["items"],
        tables["customers"],
    )
    profiles = score_customer_segments(rfm)
    profiles = profiles.merge(
        customer_details,
        on="customer_unique_id",
        how="left",
        validate="one_to_one",
    )
    profiles["snapshot_date"] = snapshot_date

    repeat_features, scored_through = build_repeat_purchase_table(
        tables["customers"],
        tables["orders"],
        tables["items"],
        tables["payments"],
        eligible_only=False,
    )
    predictions = score_repeat_purchase(repeat_features)
    predictions = predictions.merge(
        repeat_features[
            [
                "customer_unique_id",
                "first_order_date",
                "outcome_window_end",
            ]
        ],
        on="customer_unique_id",
        how="left",
        validate="one_to_one",
    )
    predictions["scored_through"] = scored_through

    forecast_result = run_revenue_forecast(
        tables["orders"],
        tables["items"],
        save=False,
    )
    forecast = forecast_result["forecast"].reset_index()
    forecast["model"] = forecast_result["selected_model"]
    forecast["selection_metric"] = forecast_result["selection_metric"]

    _validate_outputs(profiles, predictions, forecast, customer_details["customer_unique_id"])
    return {
        PROFILE_TABLE: profiles,
        PREDICTION_TABLE: predictions,
        FORECAST_TABLE: forecast,
    }


def _validate_outputs(
    profiles: pd.DataFrame,
    predictions: pd.DataFrame,
    forecast: pd.DataFrame,
    delivered_ids: pd.Series,
) -> None:
    """Fail before writing if a Customer 360 output is incomplete or invalid."""
    expected = set(delivered_ids)
    for name, frame in (("profiles", profiles), ("predictions", predictions)):
        ids = frame["customer_unique_id"]
        if not expected or not ids.is_unique or set(ids) != expected:
            raise ValueError(f"Expected exactly one row per delivered customer in {name}.")
    if profiles["customer_segment"].isna().any():
        raise ValueError("Some customer profiles have no segment.")

    if not predictions["repeat_purchase_probability"].between(0, 1).all():
        raise ValueError("Repeat-purchase probabilities must be between 0 and 1.")
    if not predictions["repeat_purchase_prediction"].isin([0, 1]).all():
        raise ValueError("Repeat-purchase predictions must be 0 or 1.")

    if len(forecast) != FUTURE_MONTHS:
        raise ValueError(f"Expected a three-month forecast, found {len(forecast)} rows.")
    if forecast["month"].isna().any() or not forecast["month"].is_unique:
        raise ValueError("Revenue forecast contains missing or duplicate months.")
    values = forecast[["lower_80", "forecast_product_revenue", "upper_80"]].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (np.diff(values, axis=1) < 0).any():
        raise ValueError("Invalid revenue forecast or interval.")


def _table_exists(connection, schema: str, table_name: str) -> bool:
    return inspect(connection).has_table(table_name, schema=schema)


def read_published_forecast(*, schema: str = POSTGRES_SCHEMA) -> pd.DataFrame | None:
    """Read the forecast currently published in PostgreSQL, if it exists."""
    with get_db_engine().connect() as connection:
        if not _table_exists(connection, schema, FORECAST_TABLE):
            return None
        frame = pd.read_sql(
            text(f'SELECT month, forecast_product_revenue, model FROM "{schema}"."{FORECAST_TABLE}"'),
            connection,
        )
    if frame.empty:
        return None
    frame["month"] = pd.to_datetime(frame["month"])
    return frame


def read_monitoring_baseline(*, schema: str = POSTGRES_SCHEMA) -> dict | None:
    """Read the first saved monitoring baseline, if one exists."""
    with get_db_engine().connect() as connection:
        if not _table_exists(connection, schema, BASELINE_TABLE):
            return None
        frame = pd.read_sql(
            text(f'SELECT * FROM "{schema}"."{BASELINE_TABLE}"'),
            connection,
        )
    if frame.empty:
        return None
    return frame.iloc[0].to_dict()


def read_latest_monitoring(*, schema: str = POSTGRES_SCHEMA) -> dict | None:
    """Read the newest monitoring snapshot."""
    with get_db_engine().connect() as connection:
        if not _table_exists(connection, schema, MONITORING_TABLE):
            return None
        frame = pd.read_sql(
            text(
                f'SELECT * FROM "{schema}"."{MONITORING_TABLE}" '
                "ORDER BY checked_at DESC LIMIT 1"
            ),
            connection,
        )
    if frame.empty:
        return None
    row = frame.iloc[0].to_dict()
    row["alerts"] = parse_alerts(row.pop("alerts_json", None))
    return row


def read_monitoring_history(*, schema: str = POSTGRES_SCHEMA, limit: int = 20) -> list[dict]:
    """Read recent monitoring snapshots, newest first."""
    with get_db_engine().connect() as connection:
        if not _table_exists(connection, schema, MONITORING_TABLE):
            return []
        safe_limit = max(1, min(int(limit), 100))
        frame = pd.read_sql(
            text(
                f'SELECT checked_at, status, alert_count, customers, mean_repeat_score, '
                f'flagged_share, roc_auc, average_precision, forecast_abs_pct_error '
                f'FROM "{schema}"."{MONITORING_TABLE}" '
                f"ORDER BY checked_at DESC LIMIT {safe_limit}"
            ),
            connection,
        )
    return frame.to_dict(orient="records")


def _save_monitoring(connection, schema: str, snapshot: dict) -> None:
    snapshot_to_frame(snapshot).to_sql(
        MONITORING_TABLE,
        connection,
        schema=schema,
        if_exists="append",
        index=False,
    )
    if not _table_exists(connection, schema, BASELINE_TABLE):
        baseline_to_frame(snapshot).to_sql(
            BASELINE_TABLE,
            connection,
            schema=schema,
            if_exists="replace",
            index=False,
        )
        return
    baseline_count = connection.scalar(
        select(func.count()).select_from(table(BASELINE_TABLE, schema=schema))
    )
    if not baseline_count:
        baseline_to_frame(snapshot).to_sql(
            BASELINE_TABLE,
            connection,
            schema=schema,
            if_exists="append",
            index=False,
        )


def save_outputs(
    outputs: dict[str, pd.DataFrame],
    *,
    schema: str = POSTGRES_SCHEMA,
    monitoring: dict | None = None,
) -> dict[str, int]:
    """Refresh in one transaction. Keep existing tables, indexes and reader grants."""
    if set(outputs) != set(OUTPUT_TABLES) or any(frame.empty for frame in outputs.values()):
        raise ValueError("A refresh requires all three non-empty Customer 360 outputs.")
    with get_db_engine().begin() as connection:
        connection.execute(CreateSchema(schema, if_not_exists=True))
        for table_name in OUTPUT_TABLES:
            outputs[table_name].to_sql(
                table_name,
                connection,
                schema=schema,
                if_exists="delete_rows",
                index=False,
                chunksize=1000,
            )
        counts = _counts(connection, schema)
        if counts != {name: len(frame) for name, frame in outputs.items()}:
            raise RuntimeError("Unexpected output counts; rolling back the refresh.")
        if monitoring is not None:
            _save_monitoring(connection, schema, monitoring)
    return counts


def _counts(connection, schema: str) -> dict[str, int]:
    return {
        name: connection.scalar(select(func.count()).select_from(table(name, schema=schema)))
        for name in OUTPUT_TABLES
    }


def read_output_counts(*, schema: str = POSTGRES_SCHEMA) -> dict[str, int]:
    """Read the three saved output row counts from PostgreSQL."""
    with get_db_engine().connect() as connection:
        return _counts(connection, schema)


def build_monitoring_snapshot(
    tables: dict[str, pd.DataFrame],
    outputs: dict[str, pd.DataFrame],
    *,
    schema: str = POSTGRES_SCHEMA,
) -> dict:
    """Compare the new outputs with the saved baseline and earlier forecast."""
    return evaluate_monitoring(
        tables,
        outputs,
        previous_forecast=read_published_forecast(schema=schema),
        baseline=read_monitoring_baseline(schema=schema),
    )


def run_refresh(*, schema: str = POSTGRES_SCHEMA) -> tuple[dict[str, int], dict]:
    """Score the current PostgreSQL snapshot, monitor it, then publish both."""
    tables = load_postgres_modeling_tables()
    outputs = build_outputs(tables)
    monitoring = build_monitoring_snapshot(tables, outputs, schema=schema)
    counts = save_outputs(outputs, schema=schema, monitoring=monitoring)
    counts[MONITORING_TABLE] = 1
    return counts, monitoring


def print_monitoring(snapshot: dict) -> None:
    print(
        f"Monitoring: {snapshot['status']} "
        f"({snapshot['alert_count']} alert{'s' if snapshot['alert_count'] != 1 else ''})"
    )
    print(f"  customers: {snapshot['customers']:,}")
    print(f"  mean repeat score: {snapshot['mean_repeat_score']:.3f}")
    print(f"  flagged share: {snapshot['flagged_share']:.1%}")
    if snapshot.get("roc_auc") is not None:
        print(f"  closed-window ROC-AUC: {snapshot['roc_auc']:.3f}")
    if snapshot.get("forecast_abs_pct_error") is not None:
        print(f"  last forecast error: {snapshot['forecast_abs_pct_error']:.1%}")
    else:
        print("  last forecast error: not available until a new month of sales arrives")
    for alert in snapshot["alerts"]:
        print(f"  warning: {alert['message']}")


def main() -> None:
    print("Building Customer 360 outputs from PostgreSQL...")
    counts, monitoring = run_refresh()
    print("Customer 360 integration complete:")
    for table_name, count in counts.items():
        if table_name == MONITORING_TABLE:
            print(f"  {POSTGRES_SCHEMA}.{table_name}: snapshot saved")
        else:
            print(f"  {POSTGRES_SCHEMA}.{table_name}: {count:,} rows")
    print_monitoring(monitoring)


if __name__ == "__main__":
    main()
