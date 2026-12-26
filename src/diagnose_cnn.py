"""Does the CNN use the time order of the flux? Training data only.

Each fold model is scored on its validation stars twice: as they are, and with the
points of every star shuffled. Shuffling keeps the values and destroys transit shape.

Run: python -m src.diagnose_cnn --seed 42
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from src import train
from src.model import prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase3" / "diagnostic"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    seed = parser.parse_args().seed
    train.SEED = seed  # model initialisation and batches; the folds stay fixed

    data = np.load(ROOT / "data" / "processed" / "train.npz")
    X, y = data["X"], data["y"]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
    OUT.mkdir(parents=True, exist_ok=True)

    for fold, (tr, va) in enumerate(folds, 1):
        path = OUT / f"seed{seed}_fold{fold}.npz"
        if path.exists():  # allows an interrupted run to continue
            continue
        model = train.fit_model(X[tr], y[tr])
        shuffled = np.random.default_rng(fold).permuted(X[va], axis=1)
        np.savez(path, index=va, y=y[va],
                 prob=model.predict(prepare(X[va]), verbose=0).ravel(),
                 prob_shuffled=model.predict(prepare(shuffled), verbose=0).ravel())
        print("saved", path.name, flush=True)

    parts = [np.load(OUT / f"seed{seed}_fold{f}.npz") for f in range(1, 6)]
    result = {"seed": seed}
    for key in ("prob", "prob_shuffled"):
        scores = [average_precision_score(p["y"], p[key]) for p in parts]
        result[key] = {
            "fold_mean": float(np.mean(scores)),
            "fold_std": float(np.std(scores)),
            "pooled": float(average_precision_score(
                np.concatenate([p["y"] for p in parts]),
                np.concatenate([p[key] for p in parts]))),
        }
    (OUT / f"seed{seed}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
