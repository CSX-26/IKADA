"""IKADA — Decision Engine.

Combines the ML prediction with BFS evidence to make a final decision.

Policy:
  Normal     → log_only
  Suspicious + evidence_count 0–5  → alert_low
  Suspicious + evidence_count ≥ 6  → alert_high

evidence_count = number of IP, ACC, SVC nodes at BFS depth 1–2.
This measures the activity's direct entity footprint, not the number
of reachable activities (which is always large due to shared IPs).

Important: BFS evidence indicates footprint size — not proof of attack.
"""
from __future__ import annotations

HIGH_THRESHOLD = 6


def decide(ml_result: dict, evidence_count: int) -> dict:
    """
    Combines ML prediction and BFS entity footprint into a final decision.

    Args:
        ml_result:      output of predict_activity()
        evidence_count: number of IP/ACC/SVC nodes at BFS depth 1–2

    Returns:
        dict with keys: decision, reason
    """
    prediction = ml_result["prediction"]

    if prediction == "Normal":
        return {
            "decision": "log_only",
            "reason":   "ML classified activity as Normal.",
        }

    if evidence_count < HIGH_THRESHOLD:
        return {
            "decision": "alert_low",
            "reason":   (
                f"ML flagged Suspicious. BFS entity footprint is small "
                f"({evidence_count} entities) — low-confidence alert."
            ),
        }

    return {
        "decision": "alert_high",
        "reason":   (
            f"ML flagged Suspicious. BFS entity footprint is large "
            f"({evidence_count} entities — IPs, accounts, services) "
            f"— high-priority alert."
        ),
    }