"""
export_model.py

Packages the trained model into a deployment artifact.

In practice this produces:
  - fraud_model.joblib       (the model itself)
  - feature_scaler.joblib    (retained for linear model parity)
  - feature_list.json        (schema - what the model expects as input)
  - model_metadata.json      (version, training date, metrics snapshot)

A serving API (FastAPI, Flask) can load these directly.

Run: python -m src.export_model
"""

import os
import json
import datetime as dt

from src.utils import get_logger, load_model, save_json, MODELS_DIR

log = get_logger("export")


def build_metadata() -> dict:
    """Assemble a metadata dict for the exported artifact."""
    # Pull metrics from the eval step, if present
    metrics_path = os.path.join(MODELS_DIR, "eval_metrics.json")
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

    return {
        "model_name": "mobile_money_fraud_detector",
        "model_type": "XGBClassifier",
        "version": "1.0.0",
        "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
        "feature_count": 36,
        "decision_threshold": 0.5,
        "metrics": {
            k: metrics.get(k) for k in
            ["auc_roc", "precision", "recall", "f1", "accuracy"]
        },
        "notes": (
            "Trained on 50k transactions. Uses SMOTE for class imbalance. "
            "See docs/feature_documentation.md for feature definitions."
        ),
    }


def main():
    log.info("Exporting model artifact")

    # Confirm the model file exists
    model_path = os.path.join(MODELS_DIR, "fraud_model.joblib")
    if not os.path.exists(model_path):
        log.error(f"Model not found at {model_path}. Run train_model first.")
        return

    # Load it once to confirm it deserialises cleanly
    model = load_model("fraud_model.joblib")
    log.info(f"Model loaded: {type(model).__name__}")

    # Write metadata alongside the model
    metadata = build_metadata()
    save_json(metadata, "model_metadata.json")
    log.info(f"Metadata written (version {metadata['version']})")

    # Summary of what's in the artifact
    log.info("Artifact contents:")
    for fname in sorted(os.listdir(MODELS_DIR)):
        size_kb = os.path.getsize(os.path.join(MODELS_DIR, fname)) / 1024
        log.info(f"  {fname:28s} {size_kb:8.1f} KB")

    log.info("Export complete")


if __name__ == "__main__":
    main()