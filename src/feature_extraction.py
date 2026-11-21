"""IKADA — Feature extraction (Sensors & Preprocessing).

Reads raw events from data/events.csv, groups them by activity_id,
and computes the 5 features used by the Decision Tree.

Output: data/activity_samples.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA     = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA / "events.csv"
OUT_FILE = DATA / "activity_samples.csv"

# The exact 5 features the ML model will see.
# Import this list in train_model.py and predict.py — never redefine it.
FEATURES = [
    "request_count",
    "unique_services",
    "failed_attempts",
    "rc4_ratio",
    "unique_accounts",
]

NORMAL_TAGS = ["normal", "normal_rc4", "normal_fail"]


def extract_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Group raw events into one row per activity and compute features."""
    agg = df_raw.groupby(["activity_id", "scenario_tag"]).agg(
        window_start    = ("timestamp",        "min"),
        source_ip       = ("source_ip",        lambda s: s.mode()[0]),  # most frequent IP — for alerts.json, not ML
        request_count   = ("event_id",         "count"),
        unique_services = ("target_service",   "nunique"),  # nunique ignores NaN automatically
        failed_attempts = ("status",           lambda s: (s == "failure").sum()),
        rc4_ratio       = ("encryption_type",  lambda s: (s == "RC4").mean()),
        unique_accounts = ("username",         "nunique"),
    ).reset_index()

    # Map 5 scenario tags → 2 binary labels
    agg["label"] = agg["scenario_tag"].apply(
        lambda x: "Normal" if x in NORMAL_TAGS else "Suspicious"
    )

    # Sort chronologically — required for the time-based train/test split in Task 4
    agg = agg.sort_values("window_start").reset_index(drop=True)

    return agg


def main() -> None:
    print(f"[+] Loading raw events from {RAW_FILE.name} ...")
    df_raw = pd.read_csv(RAW_FILE)

    print("[+] Extracting features ...")
    df = extract_features(df_raw)

    df.to_csv(OUT_FILE, index=False)

    print(f"\n[+] {len(df)} activity samples extracted.")
    print(f"[+] Class balance:\n{df['label'].value_counts().to_string()}")
    print(f"\n[+] Columns in CSV : {list(df.columns)}")
    print(f"[+] ML features    : {FEATURES}")
    print(f"[+] Non-ML columns : window_start, source_ip, scenario_tag, label")
    print(f"\n[+] Saved to {OUT_FILE}")


if __name__ == "__main__":
    main()