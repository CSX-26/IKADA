"""IKADA — Main Agent Pipeline.

Usage:
  python main.py                       # run on all events
  python main.py --scenario normal
  python main.py --scenario kerberoasting
  python main.py --scenario spraying
  python main.py --scenario all        # same as default
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Ensure src/ is importable from project root
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from feature_extraction import extract_features
from predict           import predict_activity
from graph_builder     import build_graph
from bfs               import bfs
from decision_engine   import decide
from report_generator  import clear, generate_alert, save_alerts

DATA = Path(__file__).resolve().parent / "data"

SCENARIO_FILES = {
    "all":           DATA / "events.csv",
    "normal":        DATA / "events_normal.csv",
    "kerberoasting": DATA / "events_kerberoasting.csv",
    "spraying":      DATA / "events_spraying.csv",
}


def run_pipeline(scenario: str = "all") -> None:
    clear()   # reset alert list — safe for repeated calls in tests

    raw_file = SCENARIO_FILES.get(scenario)
    if raw_file is None or not raw_file.exists():
        print(f"[!] Unknown or missing scenario file for: {scenario}")
        sys.exit(1)

    print(f"[+] IKADA starting — scenario: {scenario}")
    print(f"[+] Loading events from {raw_file.name} ...")
    df_raw        = pd.read_csv(raw_file)
    df_activities = extract_features(df_raw)

    print("[+] Building global investigation graph ...")
    G = build_graph(df_raw)

    print(f"[+] Analysing {len(df_activities)} activities ...\n")

    # One alert per scenario tag — keeps the demo output clean.
    # In a real deployment remove this set and process everything.
    alerted_tags: set[str] = set()

    for _, row in df_activities.iterrows():
        activity_id  = row["activity_id"]
        source_ip    = row["source_ip"]
        scenario_tag = row["scenario_tag"]

        # ── ML prediction ────────────────────────────────────────────
        ml_result = predict_activity(row)

        if ml_result["prediction"] == "Normal":
            print(f"  [ OK ] {activity_id} — Normal ({ml_result['confidence']*100:.0f}%)")
            continue

        # ── BFS investigation ─────────────────────────────────────────
        start_node = f"ACT:{activity_id}"
        if not G.has_node(start_node):
            continue

        bfs_result = bfs(G, start_node, max_depth=3, verbose=False)

        # Count entity nodes at depth 1–2 (the activity's direct footprint)
        entity_nodes = [
            n for n, d in bfs_result
            if 0 < d <= 2
            and (n.startswith("IP:")
              or n.startswith("ACC:")
              or n.startswith("SVC:"))
        ]
        evidence_count = len(entity_nodes)

        # ── Decision engine ───────────────────────────────────────────
        decision_result = decide(ml_result, evidence_count)

        if decision_result["decision"] == "log_only":
            continue

        # ── Demo cap: one alert per scenario type ─────────────────────
        if scenario_tag in alerted_tags:
            continue
        alerted_tags.add(scenario_tag)

        generate_alert(
            activity_id=activity_id,
            source_ip=source_ip,
            ml_result=ml_result,
            decision_result=decision_result,
            evidence_count=evidence_count,
        )

    save_alerts()
    print(f"\n[+] Done — {len(alerted_tags)} alert(s) generated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IKADA Security Agent")
    parser.add_argument(
        "--scenario",
        choices=["all", "normal", "kerberoasting", "spraying"],
        default="all",
        help="Which scenario file to run (default: all)",
    )
    args = parser.parse_args()
    run_pipeline(scenario=args.scenario)