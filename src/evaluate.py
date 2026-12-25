import json

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve,
                             precision_recall_fscore_support)

from src.model import prepare
from src.predict import MODELS, load_model

DATA = MODELS.parent / "data" / "processed" / "test.npz"


def pick_threshold():
    """Best F1 threshold from out-of-fold training predictions only."""
    oof = np.load(MODELS / "oof.npz")
    p, r, t = precision_recall_curve(oof["y"], oof["prob"])
    f1 = 2 * p * r / (p + r + 1e-8)
    return float(t[f1[:-1].argmax()])


def main():
    threshold = pick_threshold()
    (MODELS / "threshold.json").write_text(json.dumps({"threshold": threshold}))

    data = np.load(DATA)  # already preprocessed in Phase 3
    X, y = data["X"], data["y"]
    prob = load_model().predict(prepare(X), verbose=0).ravel()
    pred = (prob >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    print(f"Threshold (from train OOF): {threshold:.3f}")
    print(f"Test PR-AUC {average_precision_score(y, prob):.3f} | random {y.mean():.3f}")
    print(f"Precision {precision:.3f} | recall {recall:.3f} | F1 {f1:.3f}")
    print(f"TP {tp} | FP {fp} | FN {fn} | TN {tn}")

    order = np.argsort(-prob)
    for i in np.flatnonzero(y == 1):
        rank = int(np.where(order == i)[0][0]) + 1
        print(f"planet star {i}: score {prob[i]:.3f}, rank {rank}/{len(y)}")


if __name__ == "__main__":
    main()


