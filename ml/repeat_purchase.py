"""Repeat purchase within 180 days of a customer's first delivered order.

Training uses only customers whose full 180-day outcome window is inside the
observed history. The saved model is chosen by average precision on a later
time period, not by a random split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.preprocessing import (
    REPEAT_PURCHASE_METADATA_PATH,
    REPEAT_PURCHASE_MODEL_PATH,
    REPEAT_PURCHASE_REPORT_DIR,
)

RANDOM_STATE = 42
HORIZON_DAYS = 180
TEST_FRACTION = 0.20
SELECTED_THRESHOLD = 0.50

NUMERIC_FEATURES = [
    "first_product_spend",
    "first_freight_spend",
    "first_item_count",
    "first_avg_item_price",
    "first_payment_value",
    "first_installments",
    "first_order_month",
    "first_order_dayofweek",
    "freight_to_product_ratio",
]
CATEGORICAL_FEATURES = ["first_payment_type", "customer_state"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _modal_value(values: pd.Series) -> str:
    modes = values.mode()
    if modes.empty:
        return "unknown"
    return modes.iloc[0]


def build_repeat_purchase_table(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    items: pd.DataFrame,
    payments: pd.DataFrame,
    *,
    eligible_only: bool = True,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """First-order features and the 180-day repeat label.

    eligible_only keeps customers whose entire outcome window was observed.
    Set it to False to score every customer with a delivered first order.
    """
    identity = customers[["customer_id", "customer_unique_id", "customer_state"]].drop_duplicates(
        "customer_id"
    )
    orders_model = (
        orders.loc[
            orders["order_status"].eq("delivered"),
            ["order_id", "customer_id", "order_purchase_timestamp"],
        ]
        .merge(
            identity[["customer_id", "customer_unique_id"]],
            on="customer_id",
            how="left",
            validate="many_to_one",
        )
        .dropna(subset=["customer_unique_id", "order_purchase_timestamp"])
        .sort_values(["customer_unique_id", "order_purchase_timestamp", "order_id"])
        .reset_index(drop=True)
    )

    first_orders = (
        orders_model.groupby("customer_unique_id", sort=False)
        .head(1)
        .rename(columns={"order_id": "first_order_id", "order_purchase_timestamp": "first_order_date"})
        .reset_index(drop=True)
    )
    last_observed = pd.Timestamp(orders_model["order_purchase_timestamp"].max())

    ranked = orders_model.copy()
    ranked["purchase_rank"] = ranked.groupby("customer_unique_id").cumcount()
    second_purchase = (
        ranked.loc[ranked["purchase_rank"].eq(1)]
        .set_index("customer_unique_id")["order_purchase_timestamp"]
        .rename("second_purchase_date")
    )
    frame = first_orders.merge(
        second_purchase,
        left_on="customer_unique_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    frame["outcome_window_end"] = frame["first_order_date"] + pd.Timedelta(days=HORIZON_DAYS)
    observed = frame["outcome_window_end"] <= last_observed
    repeated = frame["second_purchase_date"].notna() & (
        frame["second_purchase_date"] <= frame["outcome_window_end"]
    )
    frame["repeat_within_180d"] = np.where(observed, repeated.astype(int), np.nan)
    if eligible_only:
        frame = frame.loc[observed].copy()
        frame["repeat_within_180d"] = frame["repeat_within_180d"].astype(int)

    first_items = items.merge(
        frame[["first_order_id"]],
        left_on="order_id",
        right_on="first_order_id",
        how="inner",
    )
    item_features = first_items.groupby("first_order_id", as_index=False).agg(
        first_product_spend=("price", "sum"),
        first_freight_spend=("freight_value", "sum"),
        first_item_count=("price", "size"),
        first_avg_item_price=("price", "mean"),
    )
    first_payments = payments.merge(
        frame[["first_order_id"]],
        left_on="order_id",
        right_on="first_order_id",
        how="inner",
    )
    payment_features = first_payments.groupby("first_order_id", as_index=False).agg(
        first_payment_value=("payment_value", "sum"),
        first_installments=("payment_installments", "max"),
        first_payment_type=("payment_type", _modal_value),
    )

    model_data = frame.merge(item_features, on="first_order_id", how="left", validate="one_to_one")
    model_data = model_data.merge(payment_features, on="first_order_id", how="left", validate="one_to_one")
    model_data = model_data.merge(
        identity[["customer_id", "customer_state"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    model_data["first_order_month"] = model_data["first_order_date"].dt.month
    model_data["first_order_dayofweek"] = model_data["first_order_date"].dt.day_of_week
    model_data["freight_to_product_ratio"] = model_data["first_freight_spend"] / model_data[
        "first_product_spend"
    ].replace(0, np.nan)
    model_data = model_data.replace([np.inf, -np.inf], np.nan)
    model_data = model_data.dropna(subset=["first_order_date"])
    if eligible_only:
        model_data = model_data.dropna(subset=["repeat_within_180d"])

    if not model_data["customer_unique_id"].is_unique:
        raise ValueError("Repeat-purchase table has duplicate customers.")
    if len(model_data) != len(frame):
        raise ValueError("Feature merge changed the number of customers.")
    return model_data.reset_index(drop=True), last_observed


def chronological_split(
    model_data: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
) -> dict:
    """Hold out the latest first-order dates. Features and labels stay row-aligned."""
    model_data = (
        model_data.sort_values(["first_order_date", "customer_unique_id"]).reset_index(drop=True)
    )
    if model_data["repeat_within_180d"].isna().any():
        raise ValueError("Training data contains customers without a fully observed 180-day window.")

    features = model_data[FEATURES].copy()
    target = model_data["repeat_within_180d"].astype(int)
    split_pos = int(len(model_data) * (1 - test_fraction))
    cutoff = model_data.loc[split_pos, "first_order_date"]
    train_mask = model_data["first_order_date"] < cutoff
    test_mask = ~train_mask
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError("The chronological split produced an empty train or test set.")
    if target.loc[train_mask].nunique() < 2 or target.loc[test_mask].nunique() < 2:
        raise ValueError("The chronological split produced only one class in train or test.")

    return {
        "model_data": model_data,
        "X_train": features.loc[train_mask],
        "X_test": features.loc[test_mask],
        "y_train": target.loc[train_mask],
        "y_test": target.loc[test_mask],
        "train_mask": train_mask,
        "test_mask": test_mask,
        "cutoff_date": cutoff,
    }


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def candidate_estimators() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_classifiers(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    preprocessor = build_preprocessor()
    fitted = {}
    for name, estimator in candidate_estimators().items():
        pipeline = Pipeline([
            ("preprocess", clone(preprocessor)),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
    return fitted


def evaluate_classifiers(
    fitted: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = SELECTED_THRESHOLD,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    probabilities = {}
    for name, pipeline in fitted.items():
        probability = pipeline.predict_proba(X_test)[:, 1]
        predicted = (probability >= threshold).astype(int)
        probabilities[name] = probability
        rows.append({
            "model": name,
            "ROC_AUC": roc_auc_score(y_test, probability),
            "PR_AUC_AveragePrecision": average_precision_score(y_test, probability),
            "precision_at_0.5": precision_score(y_test, predicted, zero_division=0),
            "recall_at_0.5": recall_score(y_test, predicted, zero_division=0),
            "F1_at_0.5": f1_score(y_test, predicted, zero_division=0),
        })
    evaluation = (
        pd.DataFrame(rows)
        .sort_values("PR_AUC_AveragePrecision", ascending=False)
        .reset_index(drop=True)
    )
    return evaluation, probabilities


def threshold_table(y_true: pd.Series, probability: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in np.round(np.arange(0.10, 0.91, 0.05), 2):
        predicted = (probability >= threshold).astype(int)
        rows.append({
            "threshold": float(threshold),
            "precision": precision_score(y_true, predicted, zero_division=0),
            "recall": recall_score(y_true, predicted, zero_division=0),
            "f1": f1_score(y_true, predicted, zero_division=0),
            "customers_flagged": int(predicted.sum()),
        })
    return pd.DataFrame(rows)


def train_repeat_purchase(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    items: pd.DataFrame,
    payments: pd.DataFrame,
    *,
    save: bool = False,
) -> dict:
    """Train both candidates, keep the one with the higher test average precision, and optionally save it."""
    import joblib

    model_data, last_observed = build_repeat_purchase_table(customers, orders, items, payments)
    split = chronological_split(model_data)
    fitted = train_classifiers(split["X_train"], split["y_train"])
    evaluation, probabilities = evaluate_classifiers(fitted, split["X_test"], split["y_test"])
    best_name = evaluation.iloc[0]["model"]
    best_model = fitted[best_name]
    best_probability = probabilities[best_name]
    thresholds = threshold_table(split["y_test"], best_probability)

    metadata = {
        "selected_model": best_name,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": "repeat_within_180d",
        "target_horizon_days": HORIZON_DAYS,
        "threshold": SELECTED_THRESHOLD,
        "temporal_cutoff_date": str(split["cutoff_date"]),
        "last_observed_delivered_purchase_date": str(last_observed),
        "train_rows": int(len(split["X_train"])),
        "test_rows": int(len(split["X_test"])),
        "random_state": RANDOM_STATE,
    }
    test_rows = split["model_data"].loc[
        split["test_mask"], ["customer_unique_id", "first_order_date"]
    ].copy()
    test_rows["actual_repeat_within_180d"] = split["y_test"].to_numpy()
    test_rows["predicted_probability"] = best_probability
    test_rows["predicted_class"] = (best_probability >= SELECTED_THRESHOLD).astype(int)
    test_rows["threshold_used"] = SELECTED_THRESHOLD
    test_rows["model"] = best_name

    if save:
        REPEAT_PURCHASE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPEAT_PURCHASE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, REPEAT_PURCHASE_MODEL_PATH)
        joblib.dump(metadata, REPEAT_PURCHASE_METADATA_PATH)
        evaluation.to_csv(REPEAT_PURCHASE_REPORT_DIR / "model_evaluation.csv", index=False)
        thresholds.to_csv(REPEAT_PURCHASE_REPORT_DIR / "threshold_analysis.csv", index=False)
        test_rows.to_csv(REPEAT_PURCHASE_REPORT_DIR / "test_predictions.csv", index=False)

    return {
        "model": best_model,
        "metadata": metadata,
        "evaluation": evaluation,
        "threshold_table": thresholds,
        "test_predictions": test_rows,
        "last_observed_date": last_observed,
    }
