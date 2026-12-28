"""Full report from the archived out-of-fold predictions (no raw data or TensorFlow needed).

Run: python -m src.report_oof
"""
import json

import matplotlib
import numpy as np

from src.metrics import best_f1_threshold, full_report, ranking
from src.provenance import ROOT, sha256
from src.splits import folds

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "reports" / "baseline"


def main():
    path = ROOT / "models" / "oof.npz"
    data = np.load(path)
    y, prob = data["y"], data["prob"]
    threshold = best_f1_threshold(y, prob)
    report = {"source": "models/oof.npz", "sha256": sha256(path),
              "split": "StratifiedKFold(5, shuffle=True, random_state=42), not grouped",
              "note": "threshold chosen on these predictions, so threshold metrics are optimistic",
              **full_report(y, prob, threshold),
              "folds": [ranking(y[v], prob[v]) for _, v in folds(y)]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oof_report.json").write_text(json.dumps(report, indent=2))

    table = report["calibration"]["reliability"]
    plt.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    plt.plot([r["mean_score"] for r in table], [r["observed_rate"] for r in table], "o-",
             label="CNN (OOF)")
    plt.xlabel("Mean score")
    plt.ylabel("Observed host fraction")
    plt.legend()
    plt.savefig(OUT / "reliability.png", dpi=120)
    print(json.dumps({k: v for k, v in report.items() if k not in ("calibration", "folds")},
                     indent=2))
    print({k: v for k, v in report["calibration"].items() if k != "reliability"})
    print("fold PR-AUC", [round(f["pr_auc"], 3) for f in report["folds"]])


if __name__ == "__main__":
    main()
