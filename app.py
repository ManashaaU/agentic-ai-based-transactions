"""
app.py — Flask server that connects Python agents to the dashboard.
Run:  python app.py
Open: http://localhost:5000
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, send_from_directory

from backend.detection import train_or_load_model, predict_anomaly
from backend.risk import compute_risk, RiskLevel
from backend.explain import explain_batch

# ── Logging ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s │ %(message)s",
)
log = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static")

# ── Paths ─────────────────────────────────────────────────────────────
DATA_PATH    = Path("data/transactions.csv")
RESULTS_PATH = Path("results.csv")


# ── Core pipeline (runs on demand) ───────────────────────────────────
def run_pipeline() -> pd.DataFrame:
    """
    Execute the full fraud detection pipeline and return results DataFrame.
    Caches to results.csv so the dashboard can also read it offline.
    """
    log.info("Running detection pipeline...")

    df = pd.read_csv(DATA_PATH)

    model, scaler = train_or_load_model(df)
    df = predict_anomaly(model, scaler, df)

    results       = df.apply(compute_risk, axis=1)
    df["risk_score"] = [r.score    for r in results]
    df["level"]      = [r.level.value for r in results]
    df["decision"]   = [r.decision for r in results]
    df["explanation"] = explain_batch(df)

    df.to_csv(RESULTS_PATH, index=False)
    log.info("Pipeline complete — %d transactions processed.", len(df))
    return df


# ── Helper: df → JSON-safe list of dicts ─────────────────────────────
def df_to_records(df: pd.DataFrame) -> list[dict]:
    records = []
    for _, row in df.iterrows():
        records.append({
            "id":          str(row.get("txn_id", f"TXN-{_+1:03d}")),
            "amount":      float(row["amount"]),
            "hour":        int(row["time"]),
            "location":    int(row.get("location_flag", 0)),
            "anomaly":     bool(row["anomaly"] == -1),
            "anomaly_prob": round(float(row.get("anomaly_prob", 0)), 3),
            "score":       round(float(row["risk_score"]), 1),
            "level":       str(row["level"]),
            "decision":    str(row["decision"]),
            "explanation": str(row["explanation"]),
        })
    return records


# ── Routes ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the dashboard HTML."""
    dashboard_path = Path("static/dashboard.html")
    if not dashboard_path.exists():
        return "<h2>Error: static/dashboard.html not found.<br>Place dashboard.html inside the static/ folder.</h2>", 404
    return send_from_directory("static", "dashboard.html")


@app.route("/api/run", methods=["POST"])
def api_run():
    """
    POST /api/run
    Triggers the full pipeline fresh and returns results as JSON.
    Called by the dashboard's 'Run Pipeline' button.
    """
    try:
        # Force retrain by deleting cached model
        for p in [Path("models/model.pkl"), Path("models/scaler.pkl")]:
            if p.exists():
                p.unlink()

        df = run_pipeline()
        return jsonify({
            "status":       "ok",
            "count":        len(df),
            "transactions": df_to_records(df),
            "summary":      _summary(df),
        })
    except Exception as e:
        log.exception("Pipeline error")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/results", methods=["GET"])
def api_results():
    """
    GET /api/results
    Returns the latest cached results (runs pipeline if no cache exists).
    Called automatically when the dashboard loads.
    """
    try:
        if RESULTS_PATH.exists():
            df = pd.read_csv(RESULTS_PATH)
            log.info("Serving cached results (%d rows)", len(df))
        else:
            df = run_pipeline()

        return jsonify({
            "status":       "ok",
            "count":        len(df),
            "transactions": df_to_records(df),
            "summary":      _summary(df),
        })
    except Exception as e:
        log.exception("Results error")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/transaction/<txn_id>", methods=["GET"])
def api_transaction(txn_id: str):
    """
    GET /api/transaction/<txn_id>
    Returns detailed breakdown for a single transaction.
    """
    try:
        if not RESULTS_PATH.exists():
            run_pipeline()
        df = pd.read_csv(RESULTS_PATH)

        # Match by txn_id column or by positional index
        mask = df["txn_id"].astype(str) == txn_id if "txn_id" in df.columns else pd.Series([False] * len(df))
        row_df = df[mask]

        if row_df.empty:
            return jsonify({"status": "error", "message": f"{txn_id} not found"}), 404

        row = row_df.iloc[0]
        return jsonify({
            "status": "ok",
            "transaction": {
                "id":          str(row.get("txn_id", txn_id)),
                "amount":      float(row["amount"]),
                "hour":        int(row["time"]),
                "location":    int(row.get("location_flag", 0)),
                "anomaly":     bool(row["anomaly"] == -1),
                "anomaly_prob": round(float(row.get("anomaly_prob", 0)), 3),
                "score":       round(float(row["risk_score"]), 1),
                "level":       str(row["level"]),
                "decision":    str(row["decision"]),
                "explanation": str(row["explanation"]),
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


def _summary(df: pd.DataFrame) -> dict:
    return {
        "total":     int(len(df)),
        "anomalies": int((df["anomaly"] == -1).sum()),
        "blocked":   int((df["decision"] == "BLOCK").sum()),
        "flagged":   int((df["decision"] == "FLAG").sum()),
        "reviewed":  int((df["decision"] == "REVIEW").sum()),
        "allowed":   int((df["decision"] == "ALLOW").sum()),
    }


# ── Entry point ───────────────────────────────────────────────────────
if __name__ == "__main__":
    if not DATA_PATH.exists():
        log.error("data/transactions.csv not found. Create it first.")
        raise SystemExit(1)

    log.info("Starting FraudGuard AI server at http://localhost:5000")
    app.run(debug=True, port=5000, use_reloader=False)