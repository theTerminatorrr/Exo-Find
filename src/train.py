import time
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold

from src.model import build_model, prepare

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 25  # fixed in advance, so validation folds are never used to stop training
STEPS = 60
BATCH = 64
SEED = 42


def augment(X, rng):
    """Random time shift, random time reversal and light noise."""
    out = np.empty_like(X)
    for i, x in enumerate(X):
        x = np.roll(x, rng.integers(len(x)))
        out[i] = x[::-1] if rng.random() < 0.5 else x
    return out + rng.normal(0, 0.2, out.shape).astype("float32")


def fit_model(X, y):
    """Train on balanced, augmented batches built only from the given stars."""
    rng = np.random.default_rng(SEED)
    keras.utils.set_random_seed(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    model = build_model(X.shape[1])
    half = BATCH // 2

    for epoch in range(EPOCHS):
        idx = np.concatenate([
            np.concatenate([rng.choice(pos, half), rng.choice(neg, half)])
            for _ in range(STEPS)
        ])
        history = model.fit(prepare(augment(X[idx], rng)), y[idx],
                            batch_size=BATCH, shuffle=False, verbose=0)
        if (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch + 1}/{EPOCHS} loss {history.history['loss'][0]:.4f}")
    return model


def main():
    data = np.load(ROOT / "data" / "processed" / "train.npz")
    X, y = data["X"], data["y"]

    # Same folds as the random forest baseline, for a fair comparison
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    scores = []

    for fold, (tr, va) in enumerate(cv.split(X, y), 1):
        start = time.time()
        print(f"Fold {fold}/5 (validation planets: {y[va].sum()})")
        model = fit_model(X[tr], y[tr])
        oof[va] = model.predict(prepare(X[va]), verbose=0).ravel()
        scores.append(average_precision_score(y[va], oof[va]))
        print(f"  PR-AUC {scores[-1]:.3f} | {(time.time() - start) / 60:.1f} min")

    print("\nPR-AUC per fold:", np.round(scores, 3))
    print(f"Mean: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")
    print(f"Random guess: {y.mean():.3f}")

    p, r, t = precision_recall_curve(y, oof)
    f1 = 2 * p * r / (p + r + 1e-8)
    best = f1[:-1].argmax()
    print(f"Threshold {t[best]:.3f} | precision {p[best]:.3f} | "
          f"recall {r[best]:.3f} | F1 {f1[best]:.3f}")

    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    np.savez(models / "oof.npz", y=y, prob=oof)

    print("\nTraining final model on the full training set")
    fit_model(X, y).save(models / "model.keras")
    print("Saved models/model.keras")


if __name__ == "__main__":
    main()
