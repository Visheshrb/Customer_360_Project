"""Monitoring snapshots, baseline warnings and saved history."""

from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from unittest.mock import Mock
from uuid import uuid4

import pandas as pd
from sqlalchemy import text

from integration import build_customer360 as pipeline
from ml.monitoring import compare_with_baseline, evaluate_monitoring
from tests.test_refresh import sample_orders


def test_first_snapshot_creates_a_baseline():
    tables = sample_orders(20)
    outputs = pipeline.build_outputs(tables)
    snapshot = evaluate_monitoring(
        tables,
        outputs,
        checked_at=datetime(2018, 9, 1, tzinfo=timezone.utc),
    )
    assert snapshot["status"] == "baseline_created"
    assert snapshot["alert_count"] == 0
    assert snapshot["customers"] == 20
    assert 0 <= snapshot["mean_repeat_score"] <= 1
    assert snapshot["labeled_customers"] > 0
    assert snapshot["forecast_abs_pct_error"] is None


def test_large_score_shift_raises_a_warning():
    tables = sample_orders(20)
    outputs = pipeline.build_outputs(tables)
    baseline = evaluate_monitoring(tables, outputs)
    shifted = dict(baseline)
    shifted["mean_repeat_score"] = baseline["mean_repeat_score"] + 0.20
    alerts = compare_with_baseline(shifted, baseline)
    assert any(alert["metric"] == "mean_repeat_score" for alert in alerts)


def test_new_month_compares_against_the_previous_forecast():
    before_tables = sample_orders(20)
    before = pipeline.build_outputs(before_tables)
    after_tables = sample_orders(21)
    after = pipeline.build_outputs(after_tables)
    snapshot = evaluate_monitoring(
        after_tables,
        after,
        previous_forecast=before[pipeline.FORECAST_TABLE],
        baseline=evaluate_monitoring(before_tables, before),
    )
    assert snapshot["previous_forecast_month"] == "2018-09-01"
    assert snapshot["previous_forecast_actual"] == 200.0
    assert snapshot["forecast_abs_pct_error"] is not None


def test_refresh_saves_monitoring_history(monkeypatch):
    schema = "test_customer360_" + uuid4().hex
    with pipeline.get_db_engine().connect() as conn:
        conn.begin()
        isolated = Mock()
        isolated.connect.return_value = nullcontext(conn)
        monkeypatch.setattr(pipeline, "get_db_engine", lambda: isolated)

        @contextmanager
        def savepoint():
            with conn.begin_nested():
                yield conn

        isolated.begin.side_effect = savepoint
        tables = sample_orders(20)
        outputs = pipeline.build_outputs(tables)
        snapshot = evaluate_monitoring(tables, outputs)
        pipeline.save_outputs(outputs, schema=schema, monitoring=snapshot)
        pipeline.save_outputs(outputs, schema=schema, monitoring=snapshot)

        history = pd.read_sql(
            text(f'SELECT status, customers FROM "{schema}".customer360_monitoring'),
            conn,
        )
        baseline = pd.read_sql(
            text(f'SELECT customers FROM "{schema}".customer360_monitoring_baseline'),
            conn,
        )
        assert len(history) == 2
        assert set(history["customers"]) == {20}
        assert len(baseline) == 1
        assert int(baseline["customers"].iat[0]) == 20
