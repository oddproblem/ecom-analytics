"""
Delivery delay (SLA breach) classifier: point-in-time features, out-of-time evaluation.

Two models are trained, one per prediction point:

* at_purchase : features known when the order is placed.
* at_handoff  : adds what is known once the seller hands the parcel to the carrier
                (approval delay, carrier handoff lag).

Evaluation is out-of-time: orders are sorted by purchase timestamp, the last 20% form the
test set, and the last 15% of the training period is a validation slice used ONLY to pick
the decision threshold and whether to keep purchase_month. The test set is touched once.

The original leaky setup (seller rate computed over all orders including the target row,
random stratified split, threshold tuned on the test set) is re-run as "legacy_leaky" so
the leakage audit in README.md is reproducible from this script.

Author: Argha Saha (https://github.com/oddproblem/ecom-analytics)
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ESTIMATED_CONCESSION_COST_USD,
    MODEL_ARTIFACT_PATH,
    MODELS_DIR,
    PROCESSED_ORDERS_PATH,
    RANDOM_STATE,
    TARGET_COL,
)
from src.pipeline import leaky_seller_delay_rate

TEST_FRACTION = 0.20        # last 20% of orders by purchase time
VALIDATION_FRACTION = 0.15  # last 15% of the training period
ASSUMED_MITIGATION_RATE = 0.70  # assumption, not measured: share of flagged delays a proactive action fixes

PREDICTION_POINTS = {
    "at_purchase": {
        "description": "Order placed. Only information available at checkout.",
        "num_cols": [
            "distance_km",
            "freight_value",
            "price",
            "freight_ratio",
            "product_weight_kg",
            "product_volume_liters",
            "estimated_window_days",
            "seller_historical_delay_rate",
            "seller_resolved_orders",
            "items_count",
        ],
        "cat_cols": [
            "is_same_state",
            "customer_state",
            "seller_state",
            "purchase_dow",
            "is_holiday_season",
        ],
    },
    "at_handoff": {
        "description": "Seller has handed the parcel to the carrier. Adds approval delay and carrier handoff lag.",
        "num_cols": [
            "distance_km",
            "freight_value",
            "price",
            "freight_ratio",
            "product_weight_kg",
            "product_volume_liters",
            "estimated_window_days",
            "seller_historical_delay_rate",
            "seller_resolved_orders",
            "items_count",
            "approval_delay_hours",
            "carrier_handoff_lag_days",
        ],
        "cat_cols": [
            "is_same_state",
            "customer_state",
            "seller_state",
            "purchase_dow",
            "is_holiday_season",
        ],
    },
}
PRIMARY_PREDICTION_POINT = "at_handoff"  # the dashboard simulator scores orders at first-mile handoff


def load_feature_matrix() -> pd.DataFrame:
    if not PROCESSED_ORDERS_PATH.exists():
        raise FileNotFoundError(f"Feature store not found at {PROCESSED_ORDERS_PATH}. Run src/pipeline.py first.")
    df = pd.read_parquet(PROCESSED_ORDERS_PATH)
    if "seller_resolved_orders" not in df.columns:
        raise ValueError("Feature store is stale (no seller_resolved_orders). Re-run src/pipeline.py.")
    return df.sort_values("order_purchase_timestamp", kind="mergesort").reset_index(drop=True)


def temporal_split(df: pd.DataFrame, test_fraction: float = TEST_FRACTION, val_fraction: float = VALIDATION_FRACTION):
    """Split by purchase time: train | validation | test, strictly in that order."""
    df = df.sort_values("order_purchase_timestamp", kind="mergesort").reset_index(drop=True)
    n = len(df)
    test_start = int(n * (1 - test_fraction))
    val_start = int(test_start * (1 - val_fraction))
    return df.iloc[:val_start], df.iloc[val_start:test_start], df.iloc[test_start:]


def _make_pipeline(num_cols, cat_cols) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    clf = HistGradientBoostingClassifier(
        class_weight="balanced",
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocessor", pre), ("classifier", clf)])


def _f1_threshold(y_true, y_prob) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precisions * recalls / (precisions + recalls + 1e-10)
    best = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return float(thresholds[best]) if len(thresholds) else 0.5


def _score(y_true, y_prob, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "optimal_threshold": round(float(threshold), 4),
        "precision_at_optimal": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_at_optimal": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_at_optimal": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "test_sample_size": int(len(y_true)),
        "actual_delays_in_test": int(np.sum(y_true)),
        "test_delay_rate": round(float(np.mean(y_true)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_prediction_point(df: pd.DataFrame, name: str) -> tuple:
    """Train one prediction-point model with an out-of-time split. Returns (payload, metrics)."""
    spec = PREDICTION_POINTS[name]
    train, val, test = temporal_split(df)

    # Decide on purchase_month using the validation slice only (seasonality learned from
    # ~1 year of history may or may not transfer forward in time).
    candidates = {
        "without_purchase_month": (spec["num_cols"], spec["cat_cols"]),
        "with_purchase_month": (spec["num_cols"], spec["cat_cols"] + ["purchase_month"]),
    }
    val_auc = {}
    fitted = {}
    for key, (num_cols, cat_cols) in candidates.items():
        pipe = _make_pipeline(num_cols, cat_cols)
        pipe.fit(train[num_cols + cat_cols], train[TARGET_COL].values)
        val_auc[key] = float(roc_auc_score(val[TARGET_COL].values, pipe.predict_proba(val[num_cols + cat_cols])[:, 1]))
        fitted[key] = pipe
    chosen = max(val_auc, key=val_auc.get)
    num_cols, cat_cols = candidates[chosen]
    pipe = fitted[chosen]

    threshold = _f1_threshold(val[TARGET_COL].values, pipe.predict_proba(val[num_cols + cat_cols])[:, 1])

    X_test = test[num_cols + cat_cols]
    y_test = test[TARGET_COL].values
    y_prob = pipe.predict_proba(X_test)[:, 1]
    metrics = _score(y_test, y_prob, threshold)

    tp = metrics["confusion_matrix"]["tp"]
    metrics["business_impact"] = {
        "concessions_saved_usd": round(float(tp * ESTIMATED_CONCESSION_COST_USD * ASSUMED_MITIGATION_RATE), 2),
        "delays_detected": int(tp),
        "false_alarms": metrics["confusion_matrix"]["fp"],
        "is_scenario_estimate": True,
        "assumptions": (
            f"${ESTIMATED_CONCESSION_COST_USD:.2f} concession per late order and "
            f"{int(ASSUMED_MITIGATION_RATE * 100)}% mitigation success are assumptions, not measured values."
        ),
    }
    metrics.update(
        {
            "prediction_point": name,
            "prediction_point_description": spec["description"],
            "split": {
                "method": "out-of-time by order_purchase_timestamp",
                "train_rows": int(len(train)),
                "validation_rows": int(len(val)),
                "test_rows": int(len(test)),
                "train_period": [str(train.order_purchase_timestamp.min()), str(train.order_purchase_timestamp.max())],
                "validation_period": [str(val.order_purchase_timestamp.min()), str(val.order_purchase_timestamp.max())],
                "test_period": [str(test.order_purchase_timestamp.min()), str(test.order_purchase_timestamp.max())],
                "threshold_tuned_on": "validation slice (F1-max)",
            },
            "purchase_month_decision": {"validation_roc_auc": {k: round(v, 4) for k, v in val_auc.items()}, "chosen": chosen},
            "numeric_features": num_cols,
            "categorical_features": cat_cols,
        }
    )

    sample = min(3000, len(X_test))
    perm = permutation_importance(
        pipe, X_test.iloc[:sample], y_test[:sample], n_repeats=3, random_state=RANDOM_STATE, scoring="roc_auc"
    )
    metrics["top_features"] = (
        pd.DataFrame({"feature": num_cols + cat_cols, "importance": [float(v) for v in perm.importances_mean]})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
        .to_dict(orient="records")
    )

    payload = {
        "pipeline": pipe,
        "metrics": metrics,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "optimal_threshold": threshold,
        "prediction_point": name,
    }
    return payload, metrics


def reproduce_legacy_leaky(df: pd.DataFrame) -> dict:
    """Re-run the original setup so its inflated numbers can be shown next to the honest ones."""
    df = df.copy()
    df["seller_historical_delay_rate"] = leaky_seller_delay_rate(df)
    num_cols = [
        "distance_km", "freight_value", "price", "freight_ratio", "product_weight_kg",
        "product_volume_liters", "estimated_window_days", "approval_delay_hours",
        "carrier_handoff_lag_days", "seller_historical_delay_rate", "items_count",
    ]
    cat_cols = ["is_same_state", "customer_state", "seller_state", "purchase_dow", "purchase_month", "is_holiday_season"]
    X_train, X_test, y_train, y_test = train_test_split(
        df[num_cols + cat_cols], df[TARGET_COL].values, test_size=0.20, random_state=RANDOM_STATE, stratify=df[TARGET_COL].values
    )
    pipe = _make_pipeline(num_cols, cat_cols)
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    threshold = _f1_threshold(y_test, y_prob)  # tuned on the test set: part of the original leak
    out = _score(y_test, y_prob, threshold)
    out["setup"] = "seller rate over all orders incl. target row + random stratified split + threshold tuned on test"
    return out


def train_delivery_delay_model():
    print("[INFO] Loading feature store...")
    df = load_feature_matrix()
    print(f"[INFO] {len(df):,} orders, delay rate {df[TARGET_COL].mean() * 100:.2f}%")

    results = {}
    payloads = {}
    for name in PREDICTION_POINTS:
        print(f"[INFO] Training {name} model (out-of-time split)...")
        payloads[name], results[name] = train_prediction_point(df, name)
        m = results[name]
        print(
            f"  {name}: ROC-AUC {m['roc_auc']:.4f} | PR-AUC {m['pr_auc']:.4f} | "
            f"P {m['precision_at_optimal']:.4f} R {m['recall_at_optimal']:.4f} @ T={m['optimal_threshold']:.4f} "
            f"| purchase_month: {m['purchase_month_decision']['chosen']}"
        )

    print("[INFO] Reproducing the original leaky setup for the audit...")
    legacy = reproduce_legacy_leaky(df)
    print(f"  legacy_leaky: ROC-AUC {legacy['roc_auc']:.4f} | PR-AUC {legacy['pr_auc']:.4f}")

    primary = payloads[PRIMARY_PREDICTION_POINT]
    metrics = dict(results[PRIMARY_PREDICTION_POINT])
    metrics["prediction_points"] = {
        name: {k: v for k, v in m.items() if k not in ("top_features",)} for name, m in results.items()
    }
    metrics["legacy_leaky"] = legacy
    primary["metrics"] = metrics

    joblib.dump(primary, MODEL_ARTIFACT_PATH)
    joblib.dump(payloads["at_purchase"], MODELS_DIR / "delivery_delay_classifier_at_purchase.joblib")
    with open(MODELS_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[SUCCESS] Saved models and metrics to {MODELS_DIR}")
    return primary, metrics


if __name__ == "__main__":
    train_delivery_delay_model()
