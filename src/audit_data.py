"""Dataset integrity report: hashes, non-finite values, duplicates, zero-median pattern.

Run: python -m src.audit_data
"""
import json

import numpy as np
import pandas as pd

from src.data_loader import RAW_DIR
from src.provenance import KNOWN_RAW, ROOT, sha256

OUT = ROOT / "reports" / "data_audit.json"


def audit(df):
    y = df["LABEL"].to_numpy() == 2
    X = df.drop(columns="LABEL").to_numpy(dtype="float64")
    zero_median = np.median(X, axis=1) == 0
    return {
        "rows": len(X), "length": X.shape[1], "hosts": int(y.sum()),
        "missing": int(np.isnan(X).sum()), "infinite": int(np.isinf(X).sum()),
        "duplicate_rows": int(pd.DataFrame(X).duplicated().sum()),
        "constant_rows": int((np.ptp(X, axis=1) == 0).sum()),
        "zero_median_hosts": int((zero_median & y).sum()),
        "zero_median_others": int((zero_median & ~y).sum()),
    }


def main():
    report, hashes = {}, {}
    for name in KNOWN_RAW:
        path = RAW_DIR / name
        if not path.exists():
            report[name] = "not available"
            continue
        df = pd.read_csv(path)
        report[name] = audit(df) | {"sha256": sha256(path),
                                    "matches_archive": sha256(path) == KNOWN_RAW[name]}
        hashes[name] = set(pd.util.hash_pandas_object(df.drop(columns="LABEL"), index=False))
    if len(hashes) == 2:
        report["curves_shared_between_train_and_test"] = len(set.intersection(*hashes.values()))
    report["target_and_system_duplicates"] = "cannot be checked: the files have no identifiers"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
