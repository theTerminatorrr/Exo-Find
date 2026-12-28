"""Cross-validate and train the CNN. Defaults reproduce the archived configuration.

Outputs go to runs/<time>_seed<N>/, so models/ is never overwritten.
Run: python -m src.train
     python -m src.train --seeds 42 1 2 --groups data/groups.csv
     python -m src.train --no-reverse                (augmentation ablation)
"""
import argparse
import json
import time

import keras
import numpy as np
from sklearn.metrics import average_precision_score

from src.metrics import best_f1_threshold
from src.model import build_model, prepare
from src.provenance import ROOT, environment, sha256
from src.splits import folds, load_groups

EPOCHS = 25  # fixed in advance, so validation folds are never used to stop training
STEPS = 60
BATCH = 64
SEED = 42
SPLIT_SEED = 42
AUGMENT = {"shift": True, "reverse": True, "noise": True}


def augment(X, rng):
    """Random time shift, random time reversal and light noise."""
    out = np.empty_like(X)
    for i, x in enumerate(X):
        if AUGMENT["shift"]:
            x = np.roll(x, rng.integers(len(x)))
        out[i] = x[::-1] if AUGMENT["reverse"] and rng.random() < 0.5 else x
    if AUGMENT["noise"]:
        out = out + rng.normal(0, 0.2, out.shape).astype("float32")
    return out


def fit_model(X, y, val=None, history=None):
    """Train on balanced batches from the given stars. val is only logged, never used to stop."""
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
        log = model.fit(prepare(augment(X[idx], rng)), y[idx],
                        batch_size=BATCH, shuffle=False, verbose=0)
        row = {"epoch": epoch + 1, "loss": float(log.history["loss"][0])}
        if val is not None:
            row["val_loss"] = float(model.evaluate(prepare(val[0]), val[1], verbose=0))
        if history is not None:
            history.append(row)
        if (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch + 1}/{EPOCHS} loss {row['loss']:.4f}")
    return model


def run(X, y, groups, seed, args):
    global SEED
    SEED = seed
    out = ROOT / "runs" / f"{time.strftime('%Y%m%dT%H%M%S')}_seed{seed}"
    out.mkdir(parents=True)
    oof, scores, histories = np.zeros(len(y)), [], {}
    for fold, (tr, va) in enumerate(folds(y, groups, seed=SPLIT_SEED), 1):
        print(f"Seed {seed} fold {fold}/5 (validation hosts: {y[va].sum()})")
        histories[f"fold{fold}"] = []
        model = fit_model(X[tr], y[tr], (X[va], y[va]), histories[f"fold{fold}"])
        oof[va] = model.predict(prepare(X[va]), verbose=0).ravel()
        scores.append(float(average_precision_score(y[va], oof[va])))
        print(f"  PR-AUC {scores[-1]:.3f}")
    threshold = best_f1_threshold(y, oof)
    np.savez(out / "oof.npz", y=y, prob=oof)
    (out / "threshold.json").write_text(json.dumps({"threshold": threshold}))

    if not args.cv_only:
        histories["final"] = []
        final = fit_model(X, y, history=histories["final"])
        final.save(out / "model.keras")  # includes the optimizer state
    (out / "history.json").write_text(json.dumps(histories, indent=2))
    record = {
        "seed": seed, "split_seed": SPLIT_SEED, "grouped": groups is not None,
        "epochs": EPOCHS, "steps": STEPS, "batch": BATCH, "augment": AUGMENT,
        "training_prevalence": float(y.mean()), "effective_batch_prevalence": 0.5,
        "class_weights": None, "deterministic_ops": args.deterministic,
        "train_npz_sha256": sha256(ROOT / "data" / "processed" / "train.npz"),
        "preprocessing": json.loads((ROOT / "configs" / "preprocessing.json").read_text()),
        "environment": environment(),
        "fold_pr_auc": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores)),
        "threshold": threshold,
    }
    (out / "run_record.json").write_text(json.dumps(record, indent=2))
    print(f"Mean {record['mean']:.3f} +/- {record['std']:.3f} | saved {out}")
    return record["mean"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--groups", help="CSV of target/system IDs (see src/splits.py)")
    parser.add_argument("--cv-only", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    for name in AUGMENT:
        parser.add_argument(f"--no-{name}", action="store_true")
    args = parser.parse_args()
    for name in AUGMENT:
        AUGMENT[name] = not getattr(args, f"no_{name}")
    if args.deterministic:
        import tensorflow as tf
        tf.config.experimental.enable_op_determinism()

    data = np.load(ROOT / "data" / "processed" / "train.npz")
    X, y = data["X"], data["y"]
    groups = load_groups(args.groups, len(y)) if args.groups else None
    if groups is None:
        print("WARNING: no target/system IDs, so leakage between related stars is unchecked")
    means = [run(X, y, groups, seed, args) for seed in args.seeds]
    if len(means) > 1:
        print(f"Across seeds: {np.mean(means):.3f} +/- {np.std(means):.3f}")


if __name__ == "__main__":
    main()
