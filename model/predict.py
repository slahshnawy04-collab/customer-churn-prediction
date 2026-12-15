"""Inference for the trained churn model."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib

from model.preprocess import prepare_input

MODEL_PATH = Path(__file__).resolve().parent / "churn_model.pkl"
DEFAULT_THRESHOLD = 0.5


@lru_cache(maxsize=1)
def load_model():
    """Load the exported pipeline (preprocessing + model) once."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Run `python train.py` first to train and export it."
        )
    return joblib.load(MODEL_PATH)


def inference(data, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Predict churn for one customer.

    Parameters
    ----------
    data:
        A dict with the 19 feature columns, or a one-row DataFrame.
    threshold:
        Probability at/above which the customer is flagged as churn risk.
        This is a business decision (cost of losing a customer vs. cost of
        a retention offer), not a fixed technical constant.

    Returns
    -------
    dict with ``prediction`` (0/1), ``label``, ``churn_probability``
    and the ``threshold`` used.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    model = load_model()
    features = prepare_input(data)
    if len(features) != 1:
        raise ValueError("inference() expects exactly one customer")

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Trained model does not contain the churn class (1)")
    probability = float(probabilities[classes.index(1)])
    prediction = int(probability >= threshold)
    return {
        "prediction": prediction,
        "label": "Churn" if prediction == 1 else "No Churn",
        "churn_probability": probability,
        "threshold": threshold,
    }
