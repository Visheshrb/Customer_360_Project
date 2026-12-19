"""Customer segmentation from recency, frequency, and monetary value.

The notebook fit a 3-cluster K-Means on log-scaled frequency and monetary value
and RobustScaler-transformed features. Cluster numbers from K-Means are arbitrary,
so segment names are assigned from the cluster profiles:

- highest median spend -> High-Value Customers
- highest median recency among the rest -> Lapsed Customers
- the remaining cluster -> Recent Low-Spend Customers
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

from ml.preprocessing import SEGMENTATION_MODEL_PATH

RANDOM_STATE = 42
N_CLUSTERS = 3
FEATURE_COLUMNS = ["recency_days", "frequency", "monetary"]

HIGH_VALUE = "High-Value Customers"
LAPSED = "Lapsed Customers"
RECENT_LOW_SPEND = "Recent Low-Spend Customers"
SEGMENT_COLUMNS = [
    "customer_unique_id",
    "recency_days",
    "frequency",
    "monetary",
    "cluster",
    "customer_segment",
    "is_repeat_customer",
]


def build_customer_rfm(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    customers: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """One row per customer_unique_id, using delivered orders and product revenue only."""
    delivered = orders.loc[
        orders["order_status"].eq("delivered"),
        ["order_id", "customer_id", "order_purchase_timestamp"],
    ].copy()
    delivered = delivered.dropna(subset=["order_purchase_timestamp"])

    order_spend = items.groupby("order_id", as_index=False).agg(product_revenue=("price", "sum"))
    identity = customers[["customer_id", "customer_unique_id"]].drop_duplicates("customer_id")

    customer_orders = delivered.merge(identity, on="customer_id", how="left", validate="many_to_one")
    customer_orders = customer_orders.dropna(subset=["customer_unique_id"])
    customer_orders = customer_orders.merge(
        order_spend, on="order_id", how="left", validate="one_to_one"
    )

    snapshot = customer_orders["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
    rfm = (
        customer_orders.groupby("customer_unique_id")
        .agg(
            last_purchase=("order_purchase_timestamp", "max"),
            frequency=("order_id", "nunique"),
            monetary=("product_revenue", "sum"),
        )
        .reset_index()
    )
    rfm["recency_days"] = (snapshot - rfm["last_purchase"]).dt.days
    rfm = rfm.drop(columns="last_purchase")

    missing = rfm[FEATURE_COLUMNS].isna().any(axis=1).sum()
    if missing:
        raise ValueError(f"{int(missing)} customers are missing recency, frequency, or monetary value.")

    rfm["recency_days"] = rfm["recency_days"].astype("int64")
    rfm["frequency"] = rfm["frequency"].astype("int64")
    return rfm[["customer_unique_id", *FEATURE_COLUMNS]], pd.Timestamp(snapshot)


def _modeling_matrix(rfm: pd.DataFrame) -> pd.DataFrame:
    matrix = rfm[FEATURE_COLUMNS].copy()
    matrix["frequency"] = np.log1p(matrix["frequency"])
    matrix["monetary"] = np.log1p(matrix["monetary"])
    if matrix.isna().any().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("RFM modeling features contain missing or infinite values.")
    return matrix


def segment_names_for(rfm: pd.DataFrame) -> dict[int, str]:
    """Map each fitted cluster id to a stable business name."""
    profiles = rfm.groupby("cluster").agg(
        median_recency=("recency_days", "median"),
        median_monetary=("monetary", "median"),
    )
    if len(profiles) != N_CLUSTERS:
        raise ValueError(f"Expected {N_CLUSTERS} clusters, found {len(profiles)}.")

    high_value = int(profiles["median_monetary"].idxmax())
    remaining = profiles.drop(index=high_value)
    lapsed = int(remaining["median_recency"].idxmax())
    recent = int(remaining.index.difference([lapsed])[0])
    return {
        high_value: HIGH_VALUE,
        lapsed: LAPSED,
        recent: RECENT_LOW_SPEND,
    }


def fit_customer_segments(
    rfm: pd.DataFrame,
    snapshot_date: pd.Timestamp,
    *,
    save: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Fit the 3-cluster model and return labeled customers plus the saved artifact."""
    matrix = _modeling_matrix(rfm)
    scaler = RobustScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(matrix),
        columns=matrix.columns,
        index=matrix.index,
    )
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=20)
    labeled = rfm.copy()
    labeled["cluster"] = kmeans.fit_predict(scaled)
    labeled["is_repeat_customer"] = labeled["frequency"] > 1
    names = segment_names_for(labeled)
    labeled["customer_segment"] = labeled["cluster"].map(names)
    labeled = labeled[SEGMENT_COLUMNS].reset_index(drop=True)

    artifact = {
        "scaler": scaler,
        "model": kmeans,
        "segment_names": names,
        "features": FEATURE_COLUMNS,
        "snapshot_date": pd.Timestamp(snapshot_date).isoformat(),
        "n_clusters": N_CLUSTERS,
        "random_state": RANDOM_STATE,
    }
    if save:
        save_segmentation_model(artifact)
    return labeled, artifact


def train_customer_segmentation(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    customers: pd.DataFrame,
    *,
    save: bool = False,
) -> tuple[pd.DataFrame, dict]:
    rfm, snapshot = build_customer_rfm(orders, items, customers)
    return fit_customer_segments(rfm, snapshot, save=save)


def save_segmentation_model(artifact: dict, path: Path | None = None) -> Path:
    import joblib

    destination = SEGMENTATION_MODEL_PATH if path is None else Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)
    return destination


def score_segments(rfm: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Score an RFM table with a previously fitted segmentation artifact."""
    matrix = _modeling_matrix(rfm)
    scaled = pd.DataFrame(
        artifact["scaler"].transform(matrix),
        columns=matrix.columns,
        index=matrix.index,
    )
    clusters = artifact["model"].predict(scaled)
    names = {int(cluster_id): name for cluster_id, name in artifact["segment_names"].items()}

    scored = rfm[["customer_unique_id", *FEATURE_COLUMNS]].copy()
    scored["cluster"] = clusters.astype(int)
    scored["customer_segment"] = scored["cluster"].map(names)
    scored["is_repeat_customer"] = scored["frequency"] > 1
    if scored["customer_segment"].isna().any():
        raise ValueError("The saved segmentation model returned a cluster id with no name.")
    return scored[SEGMENT_COLUMNS].reset_index(drop=True)
