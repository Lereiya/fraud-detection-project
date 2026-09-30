"""
evaluate_model.py

Loads the trained model and computes evaluation metrics on the holdout set.
Designed to be run as a pipeline step that outputs a JSON metrics file,
which downstream systems (dashboards, alerting) can pick up.

Run: python -m src.evaluate_model
"""

import os
import sys
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

from src.utils import (
    get_logger, load_train_data, load_model, save_json, MODELS_DIR,
)
from src.validate_data import validate
from src.feature_engineering import build_features

log = get_logger("evaluate")

RANDOM_STATE = 42
TEST_SIZE = 0.2
# Decision threshold. 0.5 is the default; lowering it trades precision
# for recall. In production this would be tuned to the cost of a miss.
DECISION_THRESHOLD = 0.5


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Return the metric dict we care about for this problem."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall":    float(recall_score(y_true, y_pred)),
        "f1":        float(f1_score(y_true, y_pred)),
        "auc_roc":   float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": {
            "true_negatives":  int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives":  int(tp),
        },
    }


def main():
    # 1. Load and prepare data (same split as training)
    log.info("Loading data for evaluation")
    raw = load_train_data()
    if not validate(raw):
        log.error("Data validation failed")
        sys.exit(1)

    df = build_features(raw)

    # Use the saved feature schema from training. Recomputing the order
    # from the DataFrame risks a mismatch (we hit that exact bug - the
    # day_of_month / month order differed between train and evaluate).
    feature_schema_path = os.path.join(MODELS_DIR, "feature_list.json")
    with open(feature_schema_path) as f:
        feature_cols = json.load(f)

    # Reindex to match training order. Missing columns become NaN; extras
    # are silently dropped. This guarantees a 1:1 match with the model.
    X = df.reindex(columns=feature_cols)
    y = df["is_fraud"]

    _, X_val, _, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )

    # 2. Load model
    log.info("Loading trained model")
    model = load_model("fraud_model.joblib")

    # 3. Predict
    y_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= DECISION_THRESHOLD).astype(int)

    # 4. Compute metrics
    metrics = compute_metrics(y_val, y_pred, y_proba)

    log.info("Holdout metrics:")
    log.info(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
    log.info(f"  Precision: {metrics['precision']:.4f}")
    log.info(f"  Recall:    {metrics['recall']:.4f}")
    log.info(f"  F1-Score:  {metrics['f1']:.4f}")
    log.info(f"  Accuracy:  {metrics['accuracy']:.4f}")

    cm = metrics["confusion_matrix"]
    log.info(f"  Confusion: TP={cm['true_positives']} FP={cm['false_positives']} "
             f"FN={cm['false_negatives']} TN={cm['true_negatives']}")

    # 5. Persist metrics for downstream consumption
    save_json(metrics, "eval_metrics.json")
    log.info(f"Metrics saved to {os.path.join(MODELS_DIR, 'eval_metrics.json')}")


if __name__ == "__main__":
    main()