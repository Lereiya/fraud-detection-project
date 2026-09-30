"""
utils.py

Shared helpers for the fraud detection pipeline.
Kept intentionally minimal - logging, paths, and file I/O only.
"""

import os
import json
import logging
import joblib
import pandas as pd


#  Paths 
# Anchored to the project root so scripts work regardless of where they're run from
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


def get_logger(name: str) -> logging.Logger:
    """Return a simple logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s",
            datefmt="%H:%M:%S"
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def load_train_data() -> pd.DataFrame:
    """Load the training CSV."""
    path = os.path.join(DATA_DIR, "transactions.csv")
    return pd.read_csv(path)


def load_test_data() -> pd.DataFrame:
    """Load the test JSON."""
    path = os.path.join(DATA_DIR, "test_transactions.json")
    with open(path, "r") as f:
        return pd.DataFrame(json.load(f))


def save_model(obj, filename: str):
    """Persist a fitted model or scaler to models/."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(obj, os.path.join(MODELS_DIR, filename))


def load_model(filename: str):
    """Load a previously saved model or scaler."""
    return joblib.load(os.path.join(MODELS_DIR, filename))


def save_json(obj, filename: str, directory: str = MODELS_DIR):
    """Write a dict/list to JSON. Used for the feature schema."""
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, filename), "w") as f:
        json.dump(obj, f, indent=2)