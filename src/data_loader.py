from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

def load_data(split="train"):
    """Return flux array X and labels y (1 = planet, 0 = no planet)."""
    name = {"train": "exoTrain.csv", "test": "exoTest.csv"}[split]
    df = pd.read_csv(RAW_DIR / name)
    y = (df.pop("LABEL") == 2).astype(int).to_numpy()
    X = df.to_numpy(dtype="float32")
    return X, y

