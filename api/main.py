"""Run locally with python -m uvicorn api.main:app."""

import json
from datetime import date, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.db_connection import engine

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="Customer 360",
    description=(
        "Read the last successful PostgreSQL snapshot. Spending is in BRL. "
        "Repeat scores refer to the 180 days after the first delivered order, "
        "not the next 180 days from today. Scores are not calibrated probabilities. "
        "Monitoring shows whether later refreshes still look like the first baseline."
    ),
)


class Customer(BaseModel):
    customer_unique_id: str
    customer_city: str | None
    customer_state: str | None
    customer_segment: str
    recency_days: int
    orders: int
    spending_brl: float
    first_order_date: datetime
    outcome_window_end: datetime
    repeat_purchase_probability: float
    repeat_purchase_prediction: int
    scored_through: datetime


class Forecast(BaseModel):
    month: date
    forecast_product_revenue: float
    lower_80: float
    upper_80: float
    model: str


class MonitoringAlert(BaseModel):
    metric: str
    message: str
    current: float | str | int | None = None
    baseline: float | str | int | None = None


class MonitoringSnapshot(BaseModel):
    checked_at: datetime
    status: str
    alert_count: int
    alerts: list[MonitoringAlert]
    customers: int
    delivered_orders: int
    median_recency_days: float | None
    median_frequency: float | None
    median_monetary: float | None
    missing_feature_rate: float | None
    distinct_states: int
    mean_repeat_score: float | None
    median_repeat_score: float | None
    flagged_share: float | None
    high_value_share: float | None
    lapsed_share: float | None
    recent_low_spend_share: float | None
    forecast_model: str
    last_observed_month: date | None
    last_month_actual_revenue: float | None
    next_month_forecast: float | None
    labeled_customers: int
    observed_repeat_rate: float | None
    roc_auc: float | None
    average_precision: float | None
    precision_at_threshold: float | None
    previous_forecast_month: date | None
    previous_forecast_revenue: float | None
    previous_forecast_actual: float | None
    forecast_abs_pct_error: float | None


class MonitoringHistoryRow(BaseModel):
    checked_at: datetime
    status: str
    alert_count: int
    customers: int
    mean_repeat_score: float | None
    flagged_share: float | None
    roc_auc: float | None
    average_precision: float | None
    forecast_abs_pct_error: float | None


CUSTOMERS = """
    SELECT customer_unique_id, p.customer_city, p.customer_state, p.customer_segment,
           p.recency_days, p.frequency AS orders, round(p.monetary::numeric, 2) AS spending_brl,
           r.first_order_date, r.outcome_window_end, r.repeat_purchase_probability,
           r.repeat_purchase_prediction, r.scored_through
    FROM ecommerce.customer360_profiles p
    JOIN ecommerce.customer360_predictions r USING (customer_unique_id)
"""


@app.exception_handler(SQLAlchemyError)
async def database_error(request: Request, exc: SQLAlchemyError):
    return JSONResponse(status_code=503, content={"detail": "Customer 360 data unavailable."})


def _dashboard_page(filename: str):
    page = FRONTEND_DIR / filename
    if not page.exists():
        raise HTTPException(404, "Dashboard is missing.")
    return FileResponse(page)


@app.get("/", include_in_schema=False)
def dashboard():
    """Overview page. The browser then calls the JSON endpoints below."""
    return _dashboard_page("index.html")


@app.get("/ui/customers", include_in_schema=False)
def customers_page():
    """Customer browser. JSON stays at /customers."""
    return _dashboard_page("customers.html")


@app.get("/ui/forecast", include_in_schema=False)
def forecast_page():
    """Forecast page. JSON stays at /forecast."""
    return _dashboard_page("forecast.html")


@app.get("/ui/monitoring", include_in_schema=False)
def monitoring_page():
    """Monitoring page. JSON stays at /monitoring."""
    return _dashboard_page("monitoring.html")


@app.get("/health")
def health():
    """Check PostgreSQL and all three outputs, not just the web server."""
    with engine.connect() as conn:
        ready = conn.scalar(text("""
            SELECT EXISTS (SELECT 1 FROM ecommerce.customer360_profiles)
               AND EXISTS (SELECT 1 FROM ecommerce.customer360_predictions)
               AND EXISTS (SELECT 1 FROM ecommerce.customer360_revenue_forecast)
        """))
    if not ready:
        raise HTTPException(503, "Customer 360 snapshot is empty.")
    return {"status": "ok"}


@app.get("/summary")
def summary():
    """Totals for customers with delivered orders; spending excludes freight."""
    with engine.connect() as conn:
        return dict(conn.execute(text("""
            SELECT count(*) AS customers, sum(frequency) AS orders,
                   round(sum(monetary)::numeric, 2) AS spending_brl,
                   count(*) FILTER (WHERE is_repeat_customer) AS repeat_customers,
                   max(snapshot_date) AS snapshot_date
            FROM ecommerce.customer360_profiles
        """)).mappings().one())


@app.get("/customers", response_model=list[Customer])
def customers(limit: int = Query(10, ge=1, le=100), offset: int = Query(0, ge=0)):
    """Browse customers in ID order. Copy an ID to look up a single customer."""
    query = text(CUSTOMERS + " ORDER BY customer_unique_id LIMIT :limit OFFSET :offset")
    with engine.connect() as conn:
        return conn.execute(query, {"limit": limit, "offset": offset}).mappings().all()


@app.get("/customers/{customer_id}", response_model=Customer)
def customer(customer_id: str):
    """Look up a customer by customer_unique_id."""
    with engine.connect() as conn:
        row = conn.execute(
            text(CUSTOMERS + " WHERE customer_unique_id = :id"), {"id": customer_id}
        ).mappings().one_or_none()
    if row is None:
        raise HTTPException(404, "Customer not found.")
    return row


@app.get("/forecast", response_model=list[Forecast])
def forecast():
    """Monthly product revenue estimates after the last observed month."""
    with engine.connect() as conn:
        return conn.execute(text("""
            SELECT month::date AS month, forecast_product_revenue, lower_80, upper_80, model
            FROM ecommerce.customer360_revenue_forecast ORDER BY month
        """)).mappings().all()


def _monitoring_ready(conn) -> bool:
    return bool(conn.scalar(text("""
        SELECT EXISTS (
            SELECT 1 FROM information_schema.tables
            WHERE table_schema = 'ecommerce'
              AND table_name = 'customer360_monitoring'
        )
    """)))


@app.get("/monitoring", response_model=MonitoringSnapshot)
def monitoring():
    """Latest model-health snapshot from the last Customer 360 refresh."""
    with engine.connect() as conn:
        if not _monitoring_ready(conn):
            raise HTTPException(503, "Monitoring snapshot is missing. Run the Customer 360 refresh.")
        row = conn.execute(text("""
            SELECT *
            FROM ecommerce.customer360_monitoring
            ORDER BY checked_at DESC
            LIMIT 1
        """)).mappings().one_or_none()
    if row is None:
        raise HTTPException(503, "Monitoring snapshot is empty. Run the Customer 360 refresh.")
    payload = dict(row)
    payload["alerts"] = json.loads(payload.pop("alerts_json") or "[]")
    return payload


@app.get("/monitoring/history", response_model=list[MonitoringHistoryRow])
def monitoring_history(limit: int = Query(20, ge=1, le=100)):
    """Recent monitoring snapshots, newest first."""
    with engine.connect() as conn:
        if not _monitoring_ready(conn):
            raise HTTPException(503, "Monitoring snapshot is missing. Run the Customer 360 refresh.")
        return conn.execute(
            text("""
                SELECT checked_at, status, alert_count, customers, mean_repeat_score,
                       flagged_share, roc_auc, average_precision, forecast_abs_pct_error
                FROM ecommerce.customer360_monitoring
                ORDER BY checked_at DESC
                LIMIT :limit
            """),
            {"limit": limit},
        ).mappings().all()


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
