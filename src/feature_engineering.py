"""
feature_engineering.py

Turns raw transaction records into the 40 features the model expects.

This module is imported by BOTH the training pipeline and the inference
pipeline - that's deliberate. If the two ever diverge, the model will
silently produce garbage. One source of truth.
"""

import numpy as np
import pandas as pd
from src.utils import get_logger

log = get_logger("features")

# Nairobi as the reference point for geographic distance.
# Kept for reference - not used in current feature set, but retained for
# future versions of the model.
NAIROBI_LAT = -1.2921
NAIROBI_LON = 36.8219

# Data-driven threshold: 90th percentile of legitimate amounts.
# Hardcoded here so both training and inference use the same value.
HIGH_AMOUNT_THRESHOLD = 5_500.0

# A device seen <= this many times is considered "new" (fraud signal).
NEW_DEVICE_THRESHOLD = 2

# Fill value for senders with no prior transaction (first-seen).
# Using a large number rather than NaN so tree models don't choke.
NO_PRIOR_TXN = 9_999_999

# Speed threshold (km/h) above which a device's movement is considered
# physically impossible - a strong fraud signal.
TELEPORT_SPEED_KMH = 900


# ---------- Feature groups ----------

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour, day, and binary flags for night/weekend/midnight."""
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_num"] = df["timestamp"].dt.dayofweek  # kept from notebook
    df["day_of_month"] = df["timestamp"].dt.day
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["is_midnight"] = ((df["hour"] == 0) | (df["hour"] == 23)).astype(int)
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Amount transforms, balance changes, and per-user amount anomalies."""
    # Base amount features
    df["amount_log"] = np.log1p(df["amount"])
    df["is_high_amount"] = (df["amount"] > HIGH_AMOUNT_THRESHOLD).astype(int)
    df["sender_balance_change"] = df["sender_balance_before"] - df["sender_balance_after"]
    df["receiver_balance_change"] = df["receiver_balance_after"] - df["receiver_balance_before"]
    df["amount_to_sender_balance_ratio"] = df["amount"] / (df["sender_balance_before"] + 1)
    df["negative_balance_flag"] = (df["sender_balance_after"] < 0).astype(int)
    df["is_account_drained"] = (df["sender_balance_after"] < 100).astype(int)

    # Per-user amount anomaly detection
    # How unusual is this amount relative to the sender's history?
    sender_mean = df.groupby("sender_id")["amount"].transform("mean")
    sender_std = df.groupby("sender_id")["amount"].transform("std")
    # For single-transaction senders, std is NaN - fall back to global std
    global_std = df["amount"].std()
    sender_std = sender_std.fillna(global_std)
    df["amount_zscore_for_sender"] = (df["amount"] - sender_mean) / (sender_std + 1)

    # Is the amount above the sender's own 90th percentile?
    sender_90pct = df.groupby("sender_id")["amount"].transform(
        lambda x: x.quantile(0.90)
    )
    df["is_above_sender_90pct"] = (df["amount"] > sender_90pct).astype(int)

    return df


def add_location_features(df: pd.DataFrame) -> pd.DataFrame:
    """Location features are passed through from raw data (location_lat, location_lon).

    Note: We do NOT create distance_from_nairobi or is_far_from_nairobi here
    because the trained model was not exposed to them at training time. Adding
    them would cause a feature mismatch with the saved schema.

    A future model version could include these - they showed up in EDA as
    useful signals - but they must be added during training, not inference.
    """
    return df


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time between consecutive transactions by the same sender."""
    df = df.sort_values(["sender_id", "timestamp"]).reset_index(drop=True)
    df["time_since_last_txn_sender"] = (
        df.groupby("sender_id")["timestamp"].diff().dt.total_seconds()
    )
    df["time_to_next_txn_sender"] = (
        df.groupby("sender_id")["timestamp"].diff(-1).dt.total_seconds().abs()
    )
    df["is_rapid_sender"] = (df["time_since_last_txn_sender"] < 300).astype(int)
    df["time_since_last_txn_sender"] = df["time_since_last_txn_sender"].fillna(NO_PRIOR_TXN)
    df["time_to_next_txn_sender"] = df["time_to_next_txn_sender"].fillna(NO_PRIOR_TXN)
    return df


def add_device_and_user_counts(df: pd.DataFrame, reference: pd.DataFrame = None) -> pd.DataFrame:
    """
    Frequency-based counts. If `reference` is provided (combined train+test),
    use that for counts; otherwise use the DataFrame itself.
    """
    pool = reference if reference is not None else df
    device_counts = pool["device_id"].value_counts()
    sender_counts = pool["sender_id"].value_counts()
    receiver_counts = pool["receiver_id"].value_counts()

    df["device_transaction_count"] = df["device_id"].map(device_counts)
    df["sender_transaction_count"] = df["sender_id"].map(sender_counts)
    df["receiver_transaction_count"] = df["receiver_id"].map(receiver_counts)
    df["is_new_device"] = (df["device_transaction_count"] <= NEW_DEVICE_THRESHOLD).astype(int)
    return df


def add_device_location_velocity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect physically impossible device movement between consecutive transactions.
    A device can't be in Nairobi and Mombasa 5 minutes apart - that's fraud.
    """
    df = df.sort_values(["device_id", "timestamp"]).reset_index(drop=True)

    df["prev_lat"] = df.groupby("device_id")["location_lat"].shift(1)
    df["prev_lon"] = df.groupby("device_id")["location_lon"].shift(1)
    df["prev_time"] = df.groupby("device_id")["timestamp"].shift(1)

    # Distance in km (approximate: 1 degree ~ 111 km)
    df["device_distance_km"] = np.sqrt(
        (df["location_lat"] - df["prev_lat"]) ** 2
        + (df["location_lon"] - df["prev_lon"]) ** 2
    ) * 111

    # Time delta in seconds
    df["device_time_delta_s"] = (df["timestamp"] - df["prev_time"]).dt.total_seconds()

    # First transaction per device has no prior - fill with defaults
    df["device_distance_km"] = df["device_distance_km"].fillna(0)
    df["device_time_delta_s"] = df["device_time_delta_s"].fillna(NO_PRIOR_TXN)

    # Implied speed in km/h
    df["device_velocity_kmh"] = df["device_distance_km"] / (df["device_time_delta_s"] / 3600 + 1)

    # Flag impossible speeds (faster than a commercial jet)
    df["device_teleport_flag"] = (df["device_velocity_kmh"] > TELEPORT_SPEED_KMH).astype(int)

    # Clean up intermediate columns
    df = df.drop(columns=["prev_lat", "prev_lon", "prev_time"])

    return df


# ---------- Full pipeline ----------

def build_features(
    df: pd.DataFrame,
    reference: pd.DataFrame = None,
    is_train: bool = True,
) -> pd.DataFrame:
    """
    Run the full feature engineering pipeline on a DataFrame.

    Args:
        df: raw transactions
        reference: optional combined train+test for frequency features
        is_train: whether this is the training set (affects target handling)
    """
    log.info(f"Building features for {len(df):,} rows")
    df = df.copy()

    df = add_temporal_features(df)
    df = add_amount_features(df)
    df = add_location_features(df)         # no-op, kept for pipeline clarity
    df = add_velocity_features(df)
    df = add_device_and_user_counts(df, reference=reference)
    df = add_device_location_velocity(df)

    # One-hot encode transaction_type (bool -> int, so downstream
    # numeric filters don't silently drop the columns)
    df = pd.get_dummies(df, columns=["transaction_type"], prefix="type")
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype(int)

    log.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return the list of model input columns (everything but IDs and target)."""
    exclude = {
        "is_fraud", "transaction_id", "timestamp",
        "sender_id", "receiver_id", "device_id",
    }
    return [c for c in df.columns if c not in exclude]
    