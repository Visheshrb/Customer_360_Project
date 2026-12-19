"""Tests for ml.customer_segmentation."""

from ml.customer_segmentation import (
    FEATURE_COLUMNS,
    HIGH_VALUE,
    LAPSED,
    N_CLUSTERS,
    RECENT_LOW_SPEND,
    SEGMENT_COLUMNS,
    build_customer_rfm,
    score_segments,
    train_customer_segmentation,
)
from ml.model_loader import load_customer_segments, load_segmentation_model, score_customer_segments


EXPECTED_SEGMENTS = {HIGH_VALUE, LAPSED, RECENT_LOW_SPEND}


def test_build_customer_rfm_is_one_row_per_customer(modeling_tables):
    rfm, snapshot = build_customer_rfm(
        modeling_tables["orders"],
        modeling_tables["items"],
        modeling_tables["customers"],
    )
    assert len(rfm) == 93358
    assert rfm["customer_unique_id"].is_unique
    assert set(FEATURE_COLUMNS).issubset(rfm.columns)
    assert (rfm["frequency"] >= 1).all()
    assert (rfm["monetary"] >= 0).all()
    assert (rfm["recency_days"] >= 0).all()
    assert snapshot is not None


def test_train_customer_segmentation_labels_are_valid(modeling_tables):
    labeled, artifact = train_customer_segmentation(
        modeling_tables["orders"],
        modeling_tables["items"],
        modeling_tables["customers"],
        save=False,
    )
    assert list(labeled.columns) == SEGMENT_COLUMNS
    assert labeled["customer_unique_id"].is_unique
    assert labeled["customer_segment"].isna().sum() == 0
    assert set(labeled["customer_segment"]) == EXPECTED_SEGMENTS
    assert labeled["cluster"].nunique() == N_CLUSTERS
    assert set(artifact["segment_names"].values()) == EXPECTED_SEGMENTS


def test_saved_segmentation_model_matches_published_segments(modeling_tables):
    published = load_customer_segments()
    scored = score_customer_segments(published)
    assert scored["customer_unique_id"].is_unique
    assert set(scored["customer_segment"]) == EXPECTED_SEGMENTS
    assert (scored["customer_segment"].to_numpy() == published["customer_segment"].to_numpy()).all()

    artifact = load_segmentation_model()
    rfm, _ = build_customer_rfm(
        modeling_tables["orders"],
        modeling_tables["items"],
        modeling_tables["customers"],
    )
    rescored = score_segments(rfm, artifact)
    assert (rescored["customer_segment"].to_numpy() == published["customer_segment"].to_numpy()).all()
