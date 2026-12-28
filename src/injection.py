"""Injection-recovery: add periodic transits to real curves and count how often they are flagged.

Depth is in units of each curve's robust noise (flux units are undocumented). Hosts are
never used as carriers. Carriers may hold unknown signals.

Run: python -m src.injection --backend onnx          (needs data/raw/exoTrain.csv)
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from src.data_loader import load_data
from src.predict import load_model, load_threshold, predict_proba
from src.provenance import ROOT


def transit_shape(n, period, width, start):
    """Trapezoid dips of unit depth; ingress and egress are a quarter of the width each."""
    offset = (np.arange(n) - start) % period
    ramp = max(width / 4, 1.0)
    edge = np.minimum(offset + 1, width - offset) / ramp
    return np.where(offset < width, np.clip(edge, 0, 1), 0.0).astype("float32")


def noise_scale(X):
    """Robust point-to-point noise per star, in raw flux units."""
    d = np.diff(X, axis=1)
    return 1.4826 * np.median(np.abs(d - np.median(d, axis=1, keepdims=True)), axis=1) / np.sqrt(2)


def inject(X, depth, width, period, rng):
    n = X.shape[1]
    shapes = np.stack([transit_shape(n, period, width, rng.integers(period)) for _ in X])
    return X - depth * noise_scale(X)[:, None] * shapes, shapes


def retention(carriers, injected, shapes, window):
    """Fraction of the injected depth that survives median detrending with this window."""
    detrend = lambda X: X - median_filter(X, size=(1, window), mode="reflect")
    kept = ((detrend(carriers) - detrend(injected)) * shapes).sum(axis=1)
    added = ((carriers - injected) * shapes).sum(axis=1)
    return float(np.median(kept / np.where(added == 0, np.nan, added)))


def recovery(model, carriers, threshold, depths, widths, periods, windows=(101, 201, 401), seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for depth in depths:
        for width in widths:
            for period in periods:
                injected, shapes = inject(carriers, depth, width, period, rng)
                flagged = predict_proba(model, injected) >= threshold
                rows.append({"depth": depth, "width": width, "period": period,
                             "completeness": float(flagged.mean()), "n": len(carriers)}
                            | {f"retention_{w}": retention(carriers, injected, shapes, w)
                               for w in windows})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["keras", "onnx"], default="keras")
    parser.add_argument("--carriers", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.backend == "onnx":
        from src.onnx_model import OnnxModel
        model = OnnxModel()
    else:
        model = load_model()
    X, y = load_data("train")
    rng = np.random.default_rng(args.seed)
    carriers = X[rng.choice(np.flatnonzero(y == 0), args.carriers, replace=False)]
    threshold = load_threshold()
    table = recovery(model, carriers, threshold, (3, 6, 12), (5, 15, 40, 100), (200, 800),
                     seed=args.seed)
    out = ROOT / "reports" / "injection"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "recovery.csv", index=False)
    summary = {"false_alarm_rate_unlabelled_carriers":
               float((predict_proba(model, carriers) >= threshold).mean()),
               "seed": args.seed, "backend": args.backend}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(table.to_string(index=False), summary, sep="\n")


if __name__ == "__main__":
    main()
