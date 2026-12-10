"""
detection.py — Isolation Forest anomaly detection agent.
Trains once, persists model to disk, reloads on subsequent runs.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import List

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

MODEL_PATH   = Path("models/model.pkl")
SCALER_PATH  = Path("models/scaler.pkl")
FEATURES: List[str] = ["amount", "time", "location_flag"]
CONTAMINATION = 0.25   # expected fraction of anomalies


def _scale(df: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    scaled = scaler.transform(df[FEATURES])
    return pd.DataFrame(scaled, columns=FEATURES, index=df.index)


def train_or_load_model(df: pd.DataFrame) -> tuple[IsolationForest, StandardScaler]:
    """
    Load existing model + scaler if available, otherwise train fresh.
    Returns (model, scaler).
    """
    if MODEL_PATH.exists() and SCALER_PATH.exists():
        log.info("Loading persisted model from %s", MODEL_PATH)
        with open(MODEL_PATH, "rb") as f:
            model: IsolationForest = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler: StandardScaler = pickle.load(f)
        return model, scaler

    log.info("No saved model found — training from scratch.")
    os.makedirs("models", exist_ok=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        max_features=len(FEATURES),
        bootstrap=False,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    log.info("Model trained and saved → %s", MODEL_PATH)
    return model, scaler


def predict_anomaly(
    model: IsolationForest,
    scaler: StandardScaler,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Adds two columns:
        anomaly       — sklearn label:  1 = normal, -1 = anomaly
        anomaly_score — raw decision function score (lower = more anomalous)
    """
    df = df.copy()
    X_scaled = scaler.transform(df[FEATURES])

    df["anomaly"]       = model.predict(X_scaled)
    df["anomaly_score"] = model.decision_function(X_scaled)

    # Normalise score to [0, 1]  (0 = most normal, 1 = most anomalous)
    s = df["anomaly_score"]
    df["anomaly_prob"] = 1 - (s - s.min()) / (s.max() - s.min() + 1e-9)

    return df