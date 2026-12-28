"""Test-set report at the saved threshold. Nothing is chosen from the test set.

The test labels were already inspected in Phase 1, so this is not a blind holdout.
Run: python -m src.evaluate
"""
import json

import numpy as np

from src.metrics import full_report
from src.model import prepare
from src.predict import load_model, load_threshold
from src.provenance import ROOT, sha256

DATA = ROOT / "data" / "processed" / "test.npz"
OUT = ROOT / "reports" / "baseline" / "test_report.json"


def main():
    threshold = load_threshold()
    data = np.load(DATA)  # already preprocessed by src.prepare_data
    X, y = data["X"], data["y"]
    prob = load_model().predict(prepare(X), verbose=0).ravel()
    report = {"disclosure": "test labels were inspected earlier in the project",
              "test_npz_sha256": sha256(DATA), **full_report(y, prob, threshold)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "calibration"}, indent=2))
    order = np.argsort(-prob)
    for i in np.flatnonzero(y == 1):
        print(f"host star {i}: score {prob[i]:.3f}, rank {int(np.where(order == i)[0][0]) + 1}/{len(y)}")


if __name__ == "__main__":
    main()
