from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
# Meaning of the dataset labels. Label 1 is NOT a verified non-planet or a false positive.
LABEL_MEANING = {2: "confirmed-planet host", 1: "not labelled as a confirmed host"}


def load_data(split="train"):
    """Return flux X and labels y (1 = confirmed host, 0 = not labelled as a host)."""
    name = {"train": "exoTrain.csv", "test": "exoTest.csv"}[split]
    df = pd.read_csv(RAW_DIR / name)
    labels = df.pop("LABEL")
    if not labels.isin(LABEL_MEANING).all():
        raise ValueError(f"{name}: LABEL must be 1 or 2")
    return df.to_numpy(dtype="float32"), (labels == 2).astype(int).to_numpy()
