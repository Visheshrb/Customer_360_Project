"""Live simulation writes one fake order, then removes it."""

from integration.simulate_orders import (
    CUSTOMER_UNIQUE_ID,
    insert_incoming_order,
    remove_incoming_order,
    simulated_row_counts,
    source_counts,
)
from integration.build_customer360 import PREDICTION_TABLE, PROFILE_TABLE, build_outputs
from ml.preprocessing import load_postgres_modeling_tables


def test_incoming_order_is_scored_and_removed():
    before = source_counts()
    try:
        insert_incoming_order()
        outputs = build_outputs(load_postgres_modeling_tables())
        profiles = outputs[PROFILE_TABLE].set_index("customer_unique_id")
        predictions = outputs[PREDICTION_TABLE].set_index("customer_unique_id")
        assert CUSTOMER_UNIQUE_ID in profiles.index
        assert profiles.loc[CUSTOMER_UNIQUE_ID, "customer_segment"]
        assert profiles.loc[CUSTOMER_UNIQUE_ID, "frequency"] == 1
        assert float(profiles.loc[CUSTOMER_UNIQUE_ID, "monetary"]) == 250.00
        assert 0 <= float(predictions.loc[CUSTOMER_UNIQUE_ID, "repeat_purchase_probability"]) <= 1
        assert int(predictions.loc[CUSTOMER_UNIQUE_ID, "repeat_purchase_prediction"]) in (0, 1)
    finally:
        remove_incoming_order()

    assert simulated_row_counts() == {"customers": 0, "orders": 0, "items": 0, "payments": 0}
    restored = source_counts()
    assert restored["customers"] == before["customers"]
    assert restored["orders"] == before["orders"]
    assert restored["items"] == before["items"]
    assert restored["payments"] == before["payments"]
