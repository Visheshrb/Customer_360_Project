"""Exercise the local API with the current PostgreSQL snapshot."""

from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from api.main import app, engine

client = TestClient(app)


def test_dashboard_page():
    pages = {
        "/": "Overview",
        "/ui/customers": "Customers",
        "/ui/forecast": "Forecast",
        "/ui/monitoring": "Monitoring",
    }
    for path, title in pages.items():
        page = client.get(path)
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
        assert title in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/customers?limit=1").headers["content-type"].startswith("application/json")
    assert client.get("/forecast").headers["content-type"].startswith("application/json")
    assert client.get("/monitoring").headers["content-type"].startswith("application/json")


def test_health_and_summary():
    assert client.get("/health").json() == {"status": "ok"}
    summary = client.get("/summary").json()
    with engine.connect() as conn:
        customers, orders, spending = conn.execute(text("""
            SELECT count(DISTINCT c.customer_unique_id), count(DISTINCT o.order_id), sum(i.price)
            FROM ecommerce.orders o JOIN ecommerce.customers c USING (customer_id)
            JOIN ecommerce.order_items i USING (order_id)
            WHERE o.order_status = 'delivered'
        """)).one()
    assert summary["customers"] == customers
    assert summary["orders"] == orders
    assert summary["spending_brl"] == round(float(spending), 2)


def test_customer_pages_and_lookup():
    rows = client.get("/customers?limit=2").json()
    assert len(rows) == 2
    assert client.get("/customers?offset=1&limit=1").json() == rows[1:]
    customer = client.get("/customers/" + rows[0]["customer_unique_id"]).json()
    assert customer == rows[0]
    assert customer["customer_segment"]
    assert 0 <= customer["repeat_purchase_probability"] <= 1
    assert customer["repeat_purchase_prediction"] in (0, 1)
    assert client.get("/customers/no-such-customer").status_code == 404
    assert client.get("/customers?limit=101").status_code == 422
    assert client.get("/customers?offset=-1").status_code == 422


def test_monthly_forecast():
    rows = client.get("/forecast").json()
    assert len(rows) == 3
    assert [row["month"] for row in rows] == sorted({row["month"] for row in rows})
    for row in rows:
        assert 0 <= row["lower_80"] <= row["forecast_product_revenue"] <= row["upper_80"]


def test_monitoring_snapshot_and_history():
    snapshot = client.get("/monitoring").json()
    assert snapshot["status"] in {"ok", "warning", "baseline_created"}
    assert snapshot["customers"] > 0
    assert 0 <= snapshot["mean_repeat_score"] <= 1
    assert 0 <= snapshot["flagged_share"] <= 1
    history = client.get("/monitoring/history?limit=5").json()
    assert history
    assert history[0]["checked_at"] == snapshot["checked_at"]
    assert client.get("/monitoring/history?limit=101").status_code == 422


def test_database_error_does_not_expose_connection_details(monkeypatch):
    def unavailable():
        raise OperationalError("internal database details", {}, Exception())

    monkeypatch.setattr(engine, "connect", unavailable)
    response = client.get("/health")
    assert response.status_code == 503
    assert "internal database details" not in response.text
