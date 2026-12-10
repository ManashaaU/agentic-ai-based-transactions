"""
risk.py — Multi-factor risk scoring engine with tiered decisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import pandas as pd


class RiskLevel(str, Enum):
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


DECISION_MAP: dict[RiskLevel, str] = {
    RiskLevel.LOW:      "ALLOW",
    RiskLevel.MEDIUM:   "REVIEW",
    RiskLevel.HIGH:     "FLAG",
    RiskLevel.CRITICAL: "BLOCK",
}

THRESHOLDS = {
    RiskLevel.CRITICAL: 80,
    RiskLevel.HIGH:     60,
    RiskLevel.MEDIUM:   35,
}


@dataclass
class RiskResult:
    score:      float
    level:      RiskLevel
    decision:   str
    breakdown:  dict[str, float] = field(default_factory=dict)

    @property
    def badge_color(self) -> str:
        return {
            RiskLevel.LOW:      "green",
            RiskLevel.MEDIUM:   "amber",
            RiskLevel.HIGH:     "orange",
            RiskLevel.CRITICAL: "red",
        }[self.level]


def _classify(score: float) -> RiskLevel:
    for level, threshold in THRESHOLDS.items():
        if score >= threshold:
            return level
    return RiskLevel.LOW


def compute_risk(row: pd.Series) -> RiskResult:
    """
    Score a single transaction row.  Returns a RiskResult dataclass.
    """
    breakdown: dict[str, float] = {}

    # ── 1. Anomaly model contribution ───────
    anomaly_prob = float(row.get("anomaly_prob", 0.0))
    breakdown["anomaly_model"] = round(anomaly_prob * 45, 2)   # up to 45 pts

    # ── 2. Transaction amount ────────────────
    amount = float(row.get("amount", 0))
    if amount > 20_000:
        breakdown["high_amount"] = 30.0
    elif amount > 5_000:
        breakdown["high_amount"] = 18.0
    elif amount > 1_000:
        breakdown["high_amount"] = 6.0
    else:
        breakdown["high_amount"] = 0.0

    # ── 3. Off-hours penalty ─────────────────
    hour = int(row.get("time", 12))
    if hour < 5 or hour > 23:
        breakdown["off_hours"] = 15.0
    elif hour < 7:
        breakdown["off_hours"] = 8.0
    else:
        breakdown["off_hours"] = 0.0

    # ── 4. Location flag ─────────────────────
    breakdown["location_flag"] = 12.0 if row.get("location_flag", 0) == 1 else 0.0

    raw   = sum(breakdown.values())
    final = round(min(raw, 100.0), 1)
    level = _classify(final)

    return RiskResult(
        score=final,
        level=level,
        decision=DECISION_MAP[level],
        breakdown=breakdown,
    )