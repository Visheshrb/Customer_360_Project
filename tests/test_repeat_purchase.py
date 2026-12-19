"""Tests for ml.repeat_purchase."""

from ml.model_loader import score_repeat_purchase
from ml.repeat_purchase import FEATURES, build_repeat_purchase_table


def test_build_repeat_purchase_table_shape(modeling_tables):
    model_data, last_observed = build_repeat_purchase_table(
        modeling_tables["customers"],
        modeling_tables["orders"],
        modeling_tables["items"],
        modeling_tables["payments"],
    )
    assert len(model_data) == 55907
    assert model_data["customer_unique_id"].is_unique
    assert set(FEATURES).issubset(model_data.columns)
    assert model_data["repeat_within_180d"].isin([0, 1]).all()
    assert abs(float(model_data["repeat_within_180d"].mean()) - 0.0311) < 0.001
    assert str(last_observed)[:10] == "2018-08-29"


def test_repeat_purchase_probabilities_are_valid(modeling_tables):
    model_data, _ = build_repeat_purchase_table(
        modeling_tables["customers"],
        modeling_tables["orders"],
        modeling_tables["items"],
        modeling_tables["payments"],
    )
    # Score a chronological sample so the suite stays practical while covering the full feature set.
    sample = model_data.sort_values("first_order_date").tail(2000).reset_index(drop=True)
    scored = score_repeat_purchase(sample)

    assert scored["customer_unique_id"].is_unique
    assert set(FEATURES).issubset(sample.columns)
    assert scored["repeat_purchase_probability"].between(0, 1).all()
    assert scored["repeat_purchase_prediction"].isin([0, 1]).all()
    assert scored["repeat_purchase_probability"].isna().sum() == 0
    assert len(scored) == len(sample)
