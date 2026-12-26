"""Bootstrap interval for the pooled cross-validation PR-AUC (training data only)."""
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

OOF = Path(__file__).resolve().parents[1] / "models" / "oof.npz"


def bootstrap_ap(y, prob, draws=2000, seed=0):
    """95% interval, resampling each class separately. Treats stars as independent."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    scores = []
    for _ in range(draws):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        scores.append(average_precision_score(y[i], prob[i]))
    return np.percentile(scores, [2.5, 97.5])


if __name__ == "__main__":
    oof = np.load(OOF)
    low, high = bootstrap_ap(oof["y"], oof["prob"])
    print(f"Pooled CV PR-AUC {average_precision_score(oof['y'], oof['prob']):.3f} "
          f"(95% bootstrap {low:.3f} to {high:.3f})")
