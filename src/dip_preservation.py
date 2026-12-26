"""Fraction of an injected box dip's depth that survives preprocessing.

Dips go into synthetic Gaussian noise, so no dataset choice is made from real labels.
Run: python -m src.dip_preservation
"""
import csv
from pathlib import Path

import numpy as np

from src.preprocessing import preprocess

OUT = Path(__file__).resolve().parents[1] / "reports" / "phase3" / "dip_preservation.csv"
WINDOWS = [51, 101, 201, 401]
WIDTHS = [3, 10, 25, 50, 75, 150]  # points; one point is about 29 minutes
DEPTH = 6.0  # in units of the noise standard deviation


def retention(window, width, n=200, length=3197, seed=42):
    """Median of (depth after preprocessing) / (injected depth)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (n, length)).astype("float32")
    dipped = noise.copy()
    start = (length - width) // 2
    dipped[:, start:start + width] -= DEPTH
    a, b = preprocess(noise, window=window), preprocess(dipped, window=window)
    depth = (a - b)[:, start:start + width].mean(axis=1)
    return float(np.median(depth) / DEPTH)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["window"] + [f"width_{w}" for w in WIDTHS])
        for window in WINDOWS:
            row = [window] + [round(retention(window, w), 3) for w in WIDTHS]
            writer.writerow(row)
            print(row)


if __name__ == "__main__":
    main()
