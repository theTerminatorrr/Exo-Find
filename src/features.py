"""Summary features for the random forest baseline, from preprocessed flux."""
import numpy as np
from scipy.stats import kurtosis, skew

PERCENTILES = [0.1, 1, 5, 50, 95, 99]
DIP_LEVELS = [2, 3, 4, 5]
NAMES = (["min", "std", "skew", "kurtosis"]
         + [f"p{p}" for p in PERCENTILES]
         + [f"frac_below_-{t}" for t in DIP_LEVELS])


def make_features(X):
    """(stars, time) -> (stars, 14), columns as listed in NAMES. Fits nothing."""
    feats = [X.min(axis=1), X.std(axis=1), skew(X, axis=1), kurtosis(X, axis=1)]
    feats += list(np.percentile(X, PERCENTILES, axis=1))
    feats += [(X < -t).mean(axis=1) for t in DIP_LEVELS]
    return np.column_stack(feats)
