"""Classification, uncertainty and calibration metrics from labels and scores."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score)


def best_f1_threshold(y, prob):
    """Use only on validation or out-of-fold predictions, never on a test set."""
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / (p + r + 1e-8)
    return float(t[f1[:-1].argmax()])


def _ratio(a, b):
    return float(a / b) if b else 0.0


def at_threshold(y, prob, threshold):
    tn, fp, fn, tp = confusion_matrix(y, prob >= threshold, labels=[0, 1]).ravel()
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    specificity, npv = _ratio(tn, tn + fp), _ratio(tn, tn + fn)
    f1 = lambda p, r: _ratio(2 * p * r, p + r)
    return {
        "threshold": float(threshold), "accuracy": _ratio(tp + tn, len(y)),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": f1(precision, recall),
        "per_class": {
            "host": {"precision": precision, "recall": recall, "f1": f1(precision, recall),
                     "support": int(tp + fn)},
            "other": {"precision": npv, "recall": specificity, "f1": f1(npv, specificity),
                      "support": int(tn + fp)}},
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "confusion_row_normalised": [[specificity, 1 - specificity], [1 - recall, recall]],
    }


def ranking(y, prob):
    return {"pr_auc": float(average_precision_score(y, prob)),
            "roc_auc": float(roc_auc_score(y, prob)), "prevalence": float(np.mean(y))}


def bootstrap_intervals(y, prob, threshold, draws=1000, seed=0):
    """95% intervals, resampling each class separately. Treats stars as independent."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = {}
    for _ in range(draws):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        row = ranking(y[i], prob[i]) | at_threshold(y[i], prob[i], threshold)
        for key in ("pr_auc", "roc_auc", "precision", "recall", "f1", "specificity"):
            values.setdefault(key, []).append(row[key])
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in values.items()}


def calibration(y, prob, bins=10):
    index = np.minimum((prob * bins).astype(int), bins - 1)
    table = [{"bin": b, "count": int((index == b).sum()),
              "mean_score": float(prob[index == b].mean()),
              "observed_rate": float(y[index == b].mean())}
             for b in range(bins) if (index == b).any()]
    ece = sum(r["count"] * abs(r["mean_score"] - r["observed_rate"]) for r in table) / len(y)
    return {"brier": float(brier_score_loss(y, prob)),
            "brier_constant_prevalence": float(np.mean(y) * (1 - np.mean(y))),
            "ece": float(ece), "reliability": table}


def full_report(y, prob, threshold):
    return (ranking(y, prob) | at_threshold(y, prob, threshold)
            | {"intervals_95": bootstrap_intervals(y, prob, threshold),
               "calibration": calibration(y, prob)})
