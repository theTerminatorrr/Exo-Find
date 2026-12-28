"""Cross-validation folds. With target/system IDs, related stars never cross folds.

Group CSV columns: row, target_id, system_id (system_id may be empty), one line per training row.
Run: python -m src.splits data/groups.csv      (writes reports/split_manifest.csv)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.provenance import ROOT


def load_groups(path, n):
    """One group per row. Rows sharing a target or a system are merged."""
    df = pd.read_csv(path).sort_values("row")
    if not np.array_equal(df["row"].to_numpy(), np.arange(n)):
        raise ValueError(f"group file must list rows 0..{n - 1} exactly once")
    if df["target_id"].isna().any():
        raise ValueError("every row needs a target_id")
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for column in ("target_id", "system_id"):
        if column not in df.columns:
            continue
        first = {}
        for i, key in enumerate(df[column]):
            if pd.notna(key):
                parent[find(i)] = find(first.setdefault(key, i))
    return np.array([find(i) for i in range(n)])


def folds(y, groups=None, n_splits=5, seed=42):
    """Without groups this gives exactly the archived baseline folds."""
    X = np.zeros(len(y))
    if groups is None:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(cv.split(X, y))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(X, y, groups))


if __name__ == "__main__":
    y = np.load(ROOT / "data" / "processed" / "train.npz")["y"]
    groups = load_groups(sys.argv[1], len(y))
    out = pd.DataFrame({"row": np.arange(len(y)), "group": groups, "label": y, "fold": 0})
    for k, (_, va) in enumerate(folds(y, groups), 1):
        out.loc[va, "fold"] = k
    path = ROOT / "reports" / "split_manifest.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print(out.groupby("fold")["label"].agg(["size", "sum"]))
