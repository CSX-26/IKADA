"""IKADA — Machine Learning (Decision Tree).

Trains a Decision Tree on the activity samples.
Uses a chronological 70/30 split to avoid data leakage.
Saves the trained model and evaluation report.

Outputs:
  models/decision_tree.joblib
  reports/evaluation.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier, export_text

# Ensure src/ is on the path regardless of where main.py calls from
sys.path.insert(0, Path(__file__).resolve().parent)
from feature_extraction import FEATURES

DATA    = Path(__file__).resolve().parent.parent / "data"
MODELS  = Path(__file__).resolve().parent.parent / "models"
REPORTS = Path(__file__).resolve().parent.parent / "reports"

SAMPLES_FILE = DATA    / "activity_samples.csv"
MODEL_FILE   = MODELS  / "decision_tree.joblib"
REPORT_FILE  = REPORTS / "evaluation.txt"

LABELS = ["Normal", "Suspicious"]


def train(df: pd.DataFrame) -> DecisionTreeClassifier:
    df = df.sort_values("window_start").reset_index(drop=True)
    cut = int(len(df) * 0.7)

    X_train = df.iloc[:cut][FEATURES]
    y_train = df.iloc[:cut]["label"]

    model = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate(model: DecisionTreeClassifier, df: pd.DataFrame) -> None:
    df = df.sort_values("window_start").reset_index(drop=True)
    cut = int(len(df) * 0.7)

    X_test = df.iloc[cut:][FEATURES]
    y_test = df.iloc[cut:]["label"]

    y_pred = model.predict(X_test)

    report     = classification_report(y_test, y_pred, labels=LABELS)
    matrix     = confusion_matrix(y_test, y_pred, labels=LABELS)
    matrix_df  = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    tree_rules = export_text(model, feature_names=FEATURES)

    # --- terminal ---
    print("\n" + "=" * 52)
    print(" MODEL EVALUATION")
    print("=" * 52)
    print(report)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(matrix_df.to_string())
    print("\nDecision Tree Rules:")
    print(tree_rules)
    print("=" * 52)

    # --- file ---
    REPORTS.mkdir(parents=True, exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("=== CLASSIFICATION REPORT ===\n")
        f.write(report + "\n\n")
        f.write("=== CONFUSION MATRIX (rows=actual, cols=predicted) ===\n")
        f.write(matrix_df.to_string() + "\n\n")
        f.write("=== DECISION TREE RULES ===\n")
        f.write(tree_rules + "\n")

    print(f"[+] Report saved to {REPORT_FILE.name}")


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)

    print(f"[+] Loading activity samples from {SAMPLES_FILE.name} ...")
    df = pd.read_csv(SAMPLES_FILE)

    n_train = int(len(df) * 0.7)
    n_test  = len(df) - n_train
    print(f"[+] Chronological split — train: {n_train}, test: {n_test}")

    print("[+] Training Decision Tree (max_depth=4) ...")
    model = train(df)

    joblib.dump(model, MODEL_FILE)
    print(f"[+] Model saved to {MODEL_FILE.name}")

    evaluate(model, df)


if __name__ == "__main__":
    main()