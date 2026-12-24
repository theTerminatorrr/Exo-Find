import numpy as np
from scipy.ndimage import median_filter

def preprocess(X, window=101, upper_sigma=3.0):
    """Detrend, clip upward spikes and normalise each star independently."""
    trend = median_filter(X, size=(1, window), mode="reflect")
    d = X - trend

    med = np.median(d, axis=1, keepdims=True)
    
    mad = 1.4826 * np.median(np.abs(d - med), axis=1, keepdims=True)
    floor = 0.1 * np.std(d, axis=1, keepdims=True)  # guards against near-zero MAD
    sigma = np.maximum(mad, floor) + 1e-8

    d = np.minimum(d, med + upper_sigma * sigma)  # dips are left untouched
    return ((d - med) / sigma).astype("float32")
