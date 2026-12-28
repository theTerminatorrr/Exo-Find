"""Flux-only transit diagnostics for follow-up ranking. They do not confirm a planet.

Assumes evenly spaced 29.4-minute cadences: the CSV has no timestamps, quality flags or
pixel data, so durations and periods are approximate and centroid checks are impossible.
"""
import numpy as np

from src.preprocessing import preprocess

CADENCE_DAYS = 29.4 / 60 / 24
WIDTHS = (3, 5, 9, 15, 25)


def box_search(z, min_period=25, widths=WIDTHS):
    """Box least squares on a preprocessed curve. Returns the best dip-only (period, width, phase)."""
    n, best = len(z), None
    for period in np.arange(min_period, n / 3, 0.25):  # at least 3 cycles
        phase = (np.arange(n) % period).astype(int)
        size = int(np.ceil(period))
        sums = np.bincount(phase, weights=z, minlength=size)
        counts = np.bincount(phase, minlength=size)
        for w in widths:
            if w >= period / 3:
                continue
            s = np.convolve(np.r_[sums, sums[:w - 1]], np.ones(w), "valid")
            c = np.convolve(np.r_[counts, counts[:w - 1]], np.ones(w), "valid")
            score = -s / np.sqrt(np.maximum(c, 1))
            k = int(score.argmax())
            if best is None or score[k] > best["score"]:
                best = {"score": float(score[k]), "period": float(period), "width": w, "start": k}
    return best


def in_window(n, period, start, width):
    return ((np.arange(n) % period) - start) % period < width


def diagnose(flux):
    """Depths are in units of each star's robust noise, not physical fractional flux."""
    flux = np.asarray(flux, dtype="float32")
    z = preprocess(flux[None])[0].astype("float64")
    n = len(z)
    best = box_search(z)
    period, width, start = best["period"], best["width"], best["start"]
    inside = in_window(n, period, start, width)
    baseline = np.median(z[~inside])
    depth = lambda mask: float(baseline - z[mask].mean()) if mask.any() else float("nan")
    cycle = np.floor((np.arange(n) - start) / period).astype(int)
    odd, even = depth(inside & (cycle % 2 == 1)), depth(inside & (cycle % 2 == 0))
    secondary = depth(in_window(n, period, start + period / 2, width))
    noise = 1.4826 * np.median(np.abs(z[~inside] - baseline))
    trend = flux - np.median(flux)
    detrended_noise = 1.4826 * np.median(np.abs(np.diff(flux))) / np.sqrt(2)
    return {
        "period_days_approx": period * CADENCE_DAYS,
        "duration_hours_approx": width * CADENCE_DAYS * 24,
        "depth_in_noise_units": depth(inside),
        "snr": depth(inside) / (noise + 1e-8) * float(np.sqrt(inside.sum())),
        "events": int(len(np.unique(cycle[inside]))),
        "odd_depth": odd, "even_depth": even, "odd_even_difference": abs(odd - even),
        "secondary_depth": secondary,
        "variability_to_noise": float(np.std(trend) / (detrended_noise + 1e-8)),
        "period_samples": period, "start_sample": start,
    }


def phase_fold(flux, period_samples, start_sample):
    """(phase in [-0.5, 0.5), preprocessed flux) sorted by phase."""
    z = preprocess(np.asarray(flux, dtype="float32")[None])[0]
    phase = ((np.arange(len(z)) - start_sample) / period_samples + 0.5) % 1 - 0.5
    order = np.argsort(phase)
    return phase[order], z[order]
