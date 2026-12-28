import json
import sys
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from src.model import prepare
from src.preprocessing import preprocess

MODELS = Path(__file__).resolve().parents[1] / "models"


def load_model():
    return keras.models.load_model(MODELS / "model.keras")


def load_threshold():
    return json.loads((MODELS / "threshold.json").read_text())["threshold"]


def predict_proba(model, X_raw):
    """Model ranking score (not a probability) for raw flux of shape (stars, time) or (time,)."""
    X = np.atleast_2d(np.asarray(X_raw, dtype="float32"))
    return model.predict(prepare(preprocess(X)), verbose=0).ravel()


def main():
    df = pd.read_csv(sys.argv[1]).drop(columns="LABEL", errors="ignore")
    threshold = load_threshold()
    for i, p in enumerate(predict_proba(load_model(), df.to_numpy())):
        label = "high-priority model candidate" if p >= threshold else "not flagged by the model"
        print(f"star {i}: score {p:.3f} -> {label}")


if __name__ == "__main__":
    main()

