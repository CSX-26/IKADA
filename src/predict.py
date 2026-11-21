"""IKADA — ML Prediction module."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, Path(__file__).resolve().parent)
from feature_extraction import FEATURES

MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "decision_tree.joblib"

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_FILE)
    return _model


def predict_activity(row: pd.Series) -> dict:
    """Takes a single activity row and returns prediction + confidence."""
    model = _get_model()
    X = pd.DataFrame([row[FEATURES].values], columns=FEATURES)

    prediction = model.predict(X)[0]
    proba      = model.predict_proba(X)[0]
    confidence = float(max(proba))

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
    }