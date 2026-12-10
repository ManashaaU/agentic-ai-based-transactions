"""
explain.py — Rule-based + SHAP-aware explanation generator.
"""

from __future__ import annotations

import pandas as pd


# Thresholds (keep in sync with risk.py)
AMOUNT_HIGH      = 5_000
AMOUNT_VERY_HIGH = 20_000
OFF_HOUR_STRICT  = 5
OFF_HOUR_EARLY   = 7


def explain_row(row: pd.Series) -> str:
    """
    Human-readable, comma-separated explanation for a single transaction.
    Returns 'Normal behavior' when no flags are triggered.
    """
    reasons: list[str] = []

    amount = float(row.get("amount", 0))
    hour   = int(row.get("time", 12))

    if amount > AMOUNT_VERY_HIGH:
        reasons.append(f"Very large amount (₹{amount:,.0f})")
    elif amount > AMOUNT_HIGH:
        reasons.append(f"High amount (₹{amount:,.0f})")

    if hour < OFF_HOUR_STRICT:
        reasons.append(f"Critical off-hours transaction ({hour:02d}:00)")
    elif hour < OFF_HOUR_EARLY:
        reasons.append(f"Early-morning transaction ({hour:02d}:00)")

    if row.get("location_flag", 0) == 1:
        reasons.append("Foreign/unusual location")

    if row.get("anomaly", 1) == -1:
        prob = row.get("anomaly_prob", 0)
        reasons.append(f"ML anomaly detected (confidence {prob:.0%})")

    return " | ".join(reasons) if reasons else "Normal behavior"


def explain_batch(df: pd.DataFrame) -> pd.Series:
    """Apply explain_row to every row; returns a Series of explanation strings."""
    return df.apply(explain_row, axis=1)