"""
train_model.py

End-to-end training script:
  1. Load data
  2. Validate
  3. Build features
  4. SMOTE the training split
  5. Fit XGBoost with the hyperparameters we tuned in the notebook
  6. Save the model + scaler + feature schema

Run: python -m src.train_model
"""

import sys
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from src.utils import (
    get_logger, load_train_data, save_model, save_json,
)
from src.validate_data import validate
from src.feature_engineering import build_features, get_feature_columns

log = get_logger("train")


# Hyperparameters from the GridSearchCV run in the notebook.
# In a real pipeline these would be pulled from a config file or MLflow.
BEST_PARAMS = {
    "colsample_bytree": 0.8,
    "learning_rate": 0.1,
    "max_depth": 8,
    "n_estimators": 200,
    "subsample": 0.8,
}

RANDOM_STATE = 42
TEST_SIZE = 0.2


def main():
    # 1. Load & validate 
    log.info("Loading training data")
    raw = load_train_data()

    if not validate(raw):
        log.error("Data validation failed - aborting")
        sys.exit(1)

    # 2. Feature engineering
    df = build_features(raw)
    feature_cols = get_feature_columns(df)

    X = df[feature_cols]
    y = df["is_fraud"]

    log.info(f"Feature matrix: {X.shape} | positive rate: {y.mean():.2%}")

    #  3. Train / validation split
    # Stratified so the 4% fraud rate is preserved in both halves.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
    )
    log.info(f"Train: {X_train.shape} | Val: {X_val.shape}")

    #  4. Handle class imbalance with SMOTE 
    # Only on the training split - never on validation (that would leak).
    log.info("Applying SMOTE to training split")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    log.info(f"After SMOTE: {X_train_res.shape} | fraud rate: {y_train_res.mean():.2%}")

    #  5. Fit scaler (kept for reproducibility, not strictly needed) 
    scaler = StandardScaler()
    scaler.fit(X_train_res)

    # 6. Train XGBoost 
    scale_pos_weight = (y_train_res == 0).sum() / (y_train_res == 1).sum()

    log.info("Training XGBoost")
    model = XGBClassifier(
        **BEST_PARAMS,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="auc",
        use_label_encoder=False,
    )
    model.fit(X_train_res, y_train_res)

    #  7. Quick sanity check on the holdout 
    from sklearn.metrics import roc_auc_score, precision_score, recall_score

    proba = model.predict_proba(X_val)[:, 1]
    preds = (proba >= 0.5).astype(int)

    log.info(f"Holdout AUC:       {roc_auc_score(y_val, proba):.4f}")
    log.info(f"Holdout Precision: {precision_score(y_val, preds):.4f}")
    log.info(f"Holdout Recall:    {recall_score(y_val, preds):.4f}")

    #  8. Persist artifacts 
    save_model(model, "fraud_model.joblib")
    save_model(scaler, "feature_scaler.joblib")
    save_json(feature_cols, "feature_list.json")

    log.info("Artifacts saved to models/")


if __name__ == "__main__":
    main()