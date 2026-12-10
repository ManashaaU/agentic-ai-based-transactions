"""
run_system.py — Orchestrator: loads data, runs detection, scores risk, prints report.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import box
from rich.panel import Panel
from rich.text import Text

from backend.detection import train_or_load_model, predict_anomaly
from backend.risk import compute_risk, RiskLevel
from backend.explain import explain_batch

# ── Logging ───────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s │ %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)
console = Console()

# ── Decision color map ────────────────────
DECISION_STYLE: dict[str, str] = {
    "ALLOW":  "bold green",
    "REVIEW": "bold yellow",
    "FLAG":   "bold orange3",
    "BLOCK":  "bold red",
}

LEVEL_STYLE: dict[RiskLevel, str] = {
    RiskLevel.LOW:      "green",
    RiskLevel.MEDIUM:   "yellow",
    RiskLevel.HIGH:     "orange3",
    RiskLevel.CRITICAL: "red",
}


def build_report_table(df: pd.DataFrame) -> Table:
    table = Table(
        title="Transaction Risk Report",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold cyan",
        title_style="bold white",
    )

    table.add_column("Txn ID",      style="dim",        no_wrap=True)
    table.add_column("Amount (₹)",  justify="right")
    table.add_column("Hour",        justify="center")
    table.add_column("Anomaly",     justify="center")
    table.add_column("Risk Score",  justify="center")
    table.add_column("Level",       justify="center")
    table.add_column("Decision",    justify="center")
    table.add_column("Explanation", max_width=40)

    for _, row in df.iterrows():
        level    = RiskLevel(row["level"])
        decision = row["decision"]
        is_anom  = row["anomaly"] == -1

        table.add_row(
            str(row.get("txn_id", "—")),
            f"{row['amount']:,.0f}",
            f"{int(row['time']):02d}:00",
            Text("ANOMALY", style="bold red") if is_anom else Text("normal", style="dim green"),
            Text(f"{row['risk_score']:.1f}", style=LEVEL_STYLE[level]),
            Text(level.value, style=LEVEL_STYLE[level]),
            Text(decision, style=DECISION_STYLE[decision]),
            str(row["explanation"]),
        )

    return table


def print_summary(df: pd.DataFrame) -> None:
    total    = len(df)
    blocked  = (df["decision"] == "BLOCK").sum()
    flagged  = (df["decision"] == "FLAG").sum()
    reviewed = (df["decision"] == "REVIEW").sum()
    allowed  = (df["decision"] == "ALLOW").sum()

    summary = (
        f"[green]ALLOW {allowed}[/]  "
        f"[yellow]REVIEW {reviewed}[/]  "
        f"[orange3]FLAG {flagged}[/]  "
        f"[red]BLOCK {blocked}[/]  "
        f"│  Total: {total} transactions"
    )
    console.print(Panel(summary, title="Summary", border_style="cyan"))


def main() -> None:
    console.print(Panel.fit(
        "[bold white]Agentic AI Fraud Detection System[/]\n"
        "[dim]Isolation Forest  •  Risk Engine  •  Explainability[/]",
        border_style="cyan",
    ))

    # ── 1. Load data ──────────────────────────
    data_path = Path("data/transactions.csv")
    if not data_path.exists():
        console.print(f"[red]ERROR:[/] {data_path} not found.")
        sys.exit(1)

    df = pd.read_csv(data_path)
    log.info("Loaded %d transactions from %s", len(df), data_path)

    # ── 2. Anomaly detection ──────────────────
    model, scaler = train_or_load_model(df)
    df = predict_anomaly(model, scaler, df)

    # ── 3. Risk scoring ───────────────────────
    results = df.apply(compute_risk, axis=1)
    df["risk_score"] = [r.score    for r in results]
    df["level"]      = [r.level    for r in results]
    df["decision"]   = [r.decision for r in results]

    # ── 4. Explanations ───────────────────────
    df["explanation"] = explain_batch(df)

    # ── 5. Print report ───────────────────────
    console.print()
    console.print(build_report_table(df))
    console.print()
    print_summary(df)

    # ── 6. Save results ───────────────────────
    out = Path("results.csv")
    df.to_csv(out, index=False)
    log.info("Results saved → %s", out)


if __name__ == "__main__":
    main()