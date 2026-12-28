"""Four-way dispositions, for when catalogue evidence per target is available.

Input CSV columns: row, target_id, disposition, source, retrieved_date
Run: python -m src.labels data/dispositions.csv
"""
import sys

import pandas as pd

DISPOSITIONS = ("confirmed", "candidate", "false_positive", "unknown")
COLUMNS = ["row", "target_id", "disposition", "source", "retrieved_date"]


def load_dispositions(path):
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df["disposition"] = df["disposition"].fillna("unknown")  # no evidence = unknown
    bad = sorted(set(df["disposition"]) - set(DISPOSITIONS))
    if bad:
        raise ValueError(f"unknown dispositions: {bad}")
    if df.loc[df["disposition"] != "unknown", "source"].isna().any():
        raise ValueError("every disposition other than unknown needs a source")
    return df


if __name__ == "__main__":
    print(load_dispositions(sys.argv[1])["disposition"].value_counts())
