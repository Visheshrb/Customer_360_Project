"""Simulate new orders without writing to the ecommerce schema."""

from contextlib import contextmanager, nullcontext
from unittest.mock import Mock
from uuid import uuid4

import pandas as pd
import pytest
from sqlalchemy import text

from integration import build_customer360 as pipeline


def sample_orders(n):
    """One new buyer per month, each with one delivered order."""
    keys = [f"demo-{i}" for i in range(n)]
    prices = [100 + i * 5.0 for i in range(n)]
    return {
        "customers": pd.DataFrame({
            "customer_id": keys, "customer_unique_id": keys,
            "customer_state": "SP", "customer_city": "sao paulo",
        }),
        "orders": pd.DataFrame({
            "customer_id": keys, "order_id": keys, "order_status": "delivered",
            "order_purchase_timestamp": pd.date_range("2017-01-01", periods=n, freq="MS"),
        }),
        "items": pd.DataFrame({"order_id": keys, "price": prices, "freight_value": 0.0}),
        "payments": pd.DataFrame({
            "order_id": keys, "payment_type": "credit_card",
            "payment_installments": 1, "payment_value": prices,
        }),
    }


def test_new_buyer_and_new_month():
    before = pipeline.build_outputs(sample_orders(20))
    after = pipeline.build_outputs(sample_orders(21))
    for name in (pipeline.PROFILE_TABLE, pipeline.PREDICTION_TABLE):
        previous = set(before[name]["customer_unique_id"])
        assert set(after[name]["customer_unique_id"]) == previous | {"demo-20"}
    assert after[pipeline.FORECAST_TABLE]["month"].min() == pd.Timestamp("2018-10-01")
    scores = after[pipeline.PREDICTION_TABLE].set_index("customer_unique_id")
    assert 0 <= scores.loc["demo-20", "repeat_purchase_probability"] <= 1


def test_unmatched_prediction_is_rejected():
    outputs = pipeline.build_outputs(sample_orders(20))
    profiles = outputs[pipeline.PROFILE_TABLE]
    predictions = outputs[pipeline.PREDICTION_TABLE]
    predictions.loc[0, "customer_unique_id"] = "unmatched"
    with pytest.raises(ValueError, match="predictions"):
        pipeline._validate_outputs(
            profiles, predictions, outputs[pipeline.FORECAST_TABLE], profiles["customer_unique_id"]
        )


def test_refresh_preserves_tables_and_rolls_back_on_failure(monkeypatch):
    # An outer transaction rolls back the entire temporary schema after this test.
    schema = "test_customer360_" + uuid4().hex
    with pipeline.get_db_engine().connect() as conn:
        conn.begin()
        isolated = Mock()
        isolated.connect.return_value = nullcontext(conn)
        monkeypatch.setattr(pipeline, "get_db_engine", lambda: isolated)
        outputs = pipeline.build_outputs(sample_orders(20))
        expected = {name: len(frame) for name, frame in outputs.items()}

        # Give the writer a savepoint on the same connection as the reader.
        @contextmanager
        def savepoint():
            with conn.begin_nested():
                yield conn

        isolated.begin.side_effect = savepoint
        assert pipeline.save_outputs(outputs, schema=schema) == expected
        assert pipeline.save_outputs(outputs, schema=schema) == expected
        assert pipeline.read_output_counts(schema=schema) == expected

        outputs[pipeline.PROFILE_TABLE] = outputs[pipeline.PROFILE_TABLE].iloc[:1]
        monkeypatch.setattr(pipeline, "_counts", lambda *_: {})
        with pytest.raises(RuntimeError, match="rolling back"):
            pipeline.save_outputs(outputs, schema=schema)
        assert conn.scalar(text(f"SELECT count(*) FROM {schema}.customer360_profiles")) == 20
