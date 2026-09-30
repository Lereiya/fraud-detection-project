"""
validate_data.py

Sanity-checks the raw training data before it enters the pipeline.
Fails loudly if something is off - this is our first line of defence
against silent data drift / corruption.
"""

import sys
import pandas as pd
from src.utils import get_logger, load_train_data

log = get_logger("validate")


# Expected schema based on the challenge brief.
# We only enforce the columns we actually depend on downstream.
REQUIRED_COLUMNS = [
    "transaction_id", "timestamp", "sender_id", "receiver_id",
    "amount", "transaction_type", "sender_balance_before",
    "sender_balance_after", "receiver_balance_before",
    "receiver_balance_after", "device_id", "location_lat",
    "location_lon", "is_fraud",
]

# Columns that should never have nulls
NON_NULL_COLUMNS = [
    "transaction_id", "timestamp", "amount", "is_fraud"
]

# is_fraud must be binary
VALID_FRAUD_VALUES = {0, 1}


def check_schema(df: pd.DataFrame) -> list:
    """Return list of missing required columns."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def check_nulls(df: pd.DataFrame) -> dict:
    """Return dict of column -> null count for non-null columns."""
    return {c: int(df[c].isnull().sum()) for c in NON_NULL_COLUMNS if df[c].isnull().any()}


def check_target(df: pd.DataFrame) -> bool:
    """Ensure is_fraud is strictly 0 or 1."""
    return set(df["is_fraud"].unique()).issubset(VALID_FRAUD_VALUES)


def validate(df: pd.DataFrame) -> bool:
    """Run all checks. Returns True if data passes, raises otherwise."""
    log.info(f"Validating {len(df):,} rows x {df.shape[1]} columns")

    missing = check_schema(df)
    if missing:
        log.error(f"Missing required columns: {missing}")
        return False

    nulls = check_nulls(df)
    if nulls:
        log.error(f"Unexpected nulls: {nulls}")
        return False

    if not check_target(df):
        log.error("is_fraud contains values other than 0/1")
        return False

    # Fraud rate sanity check - should be in a plausible range for this domain
    fraud_rate = df["is_fraud"].mean()
    log.info(f"Fraud rate: {fraud_rate:.2%}")
    if not (0.001 < fraud_rate < 0.15):
        log.warning(f"Fraud rate {fraud_rate:.2%} is outside expected range (0.1%-15%)")

    log.info("Validation passed")
    return True


if __name__ == "__main__":
    df = load_train_data()
    ok = validate(df)
    sys.exit(0 if ok else 1)