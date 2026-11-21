"""IKADA — Report Generator (Actuator).

Takes the final decision and writes it to the terminal and reports/alerts.json.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

REPORTS     = Path(__file__).resolve().parent.parent / "reports"
ALERTS_FILE = REPORTS / "alerts.json"

_ALERTS: list[dict] = []


def clear() -> None:
    """Reset alert list at the start of each pipeline run."""
    _ALERTS.clear()


def generate_alert(
    activity_id:     str,
    source_ip:       str,
    ml_result:       dict,
    decision_result: dict,
    evidence_count:  int,
) -> None:
    alert = {
        "alert_id":       f"IKADA-{len(_ALERTS) + 1:04d}",
        "timestamp":      datetime.now().isoformat(timespec="seconds"),
        "activity_id":    activity_id,
        "source_ip":      source_ip,
        "classification": ml_result["prediction"],
        "confidence":     ml_result["confidence"],
        "decision":       decision_result["decision"],
        "reason":         decision_result["reason"],
        "evidence_count": evidence_count,
        "limitations":    "Synthetic data — indicative only, not proof of attack.",
    }

    _ALERTS.append(alert)

    print("\n" + "=" * 52)
    print(f"  [!] ALERT {alert['alert_id']} — {alert['decision'].upper()}")
    print("=" * 52)
    print(f"  Activity   : {alert['activity_id']}")
    print(f"  Source IP  : {alert['source_ip']}")
    print(f"  ML Predict : {alert['classification']} ({alert['confidence'] * 100:.1f}%)")
    print(f"  Evidence   : {alert['evidence_count']} entity nodes (IPs / accounts / services)")
    print(f"  Reason     : {alert['reason']}")
    print("=" * 52 + "\n")


def save_alerts() -> None:
    """Save all accumulated alerts to reports/alerts.json."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(ALERTS_FILE, "w", encoding="utf-8") as f:
        json.dump(_ALERTS, f, indent=4)
    print(f"[+] {len(_ALERTS)} alert(s) saved to {ALERTS_FILE.name}")