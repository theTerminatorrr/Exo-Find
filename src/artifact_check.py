"""How far can preparation traces alone separate the labels? Uses no astronomy.

Run: python -m src.artifact_check            (training file)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data


def median_rule(X, y):
    flag = np.median(X, axis=1) != 0
    return {"planets_flagged": int((flag & (y == 1)).sum()), "planets": int((y == 1).sum()),
            "others_flagged": int((flag & (y == 0)).sum()), "others": int((y == 0).sum())}


def longest_flat_run(x):
    """Longest run of identical consecutive values."""
    breaks = np.flatnonzero(np.diff(x) != 0)
    return int(np.diff(np.concatenate([[-1], breaks, [len(x) - 1]])).max())


def artifact_features(X):
    return np.column_stack([np.median(X, axis=1) == 0, (X == 0).sum(axis=1),
                            [longest_flat_run(x) for x in X], np.log10(X.std(axis=1) + 1e-8)])


def artifact_baseline(X, y, seed=42):
    """Out-of-fold PR-AUC of a model that only sees preparation traces and scale."""
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = cross_val_predict(model, artifact_features(X), y, cv=cv, method="predict_proba")[:, 1]
    return float(average_precision_score(y, prob))


if __name__ == "__main__":
    X, y = load_data("train")
    print(median_rule(X, y))
    print(f"artifact-only PR-AUC {artifact_baseline(X, y):.3f} | random {y.mean():.3f}")
