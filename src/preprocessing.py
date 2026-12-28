"""Per-star preprocessing. configs/preprocessing.json is the single source of settings."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "preprocessing.json"
MAD_SCALE = 1.4826  # MAD -> standard deviation for Gaussian noise


def load_config(path=CONFIG_PATH):
    """Read and validate the preprocessing configuration."""
    config = json.loads(Path(path).read_text())
    expected = {"window", "upper_sigma", "mad_floor"}
    if set(config) != expected:
        raise ValueError(f"{path}: keys must be exactly {sorted(expected)}")
    if not isinstance(config["window"], int) or config["window"] < 3 or config["window"] % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    if config["upper_sigma"] <= 0 or config["mad_floor"] < 0:
        raise ValueError("upper_sigma must be > 0 and mad_floor >= 0")
    return config


CONFIG = load_config()


def preprocess(X, window=None, upper_sigma=None, mad_floor=None):
    """Detrend, clip upward spikes and normalise each star independently."""
    window = CONFIG["window"] if window is None else window
    upper_sigma = CONFIG["upper_sigma"] if upper_sigma is None else upper_sigma
    mad_floor = CONFIG["mad_floor"] if mad_floor is None else mad_floor

    trend = median_filter(X, size=(1, window), mode="reflect")
    d = X - trend
    med = np.median(d, axis=1, keepdims=True)
    mad = MAD_SCALE * np.median(np.abs(d - med), axis=1, keepdims=True)
    floor = mad_floor * np.std(d, axis=1, keepdims=True)  # guards against near-zero MAD
    sigma = np.maximum(mad, floor) + 1e-8
    d = np.minimum(d, med + upper_sigma * sigma)  # dips are left untouched
    return ((d - med) / sigma).astype("float32")
