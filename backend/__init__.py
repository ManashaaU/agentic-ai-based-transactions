"""Backend package initializer for fraud-ai."""

from .detection import train_or_load_model, predict_anomaly
from .risk import compute_risk, RiskLevel
from .explain import explain_batch
