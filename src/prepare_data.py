"""Raw CSV -> preprocessed .npz plus a manifest of hashes. Raw files are only read.

Run: python -m src.prepare_data
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from src.data_loader import RAW_DIR, load_data
from src.preprocessing import CONFIG, preprocess

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"config": CONFIG, "files": {}}
    for split, name in [("train", "exoTrain.csv"), ("test", "exoTest.csv")]:
        X, y = load_data(split)
        if not np.isfinite(X).all():
            raise ValueError(f"{name} contains NaN or infinite flux values")
        path = OUT / f"{split}.npz"
        np.savez_compressed(path, X=preprocess(X), y=y)
        manifest["files"][split] = {
            "raw_sha256": sha256(RAW_DIR / name), "processed_sha256": sha256(path),
            "stars": len(y), "planets": int(y.sum()), "length": X.shape[1]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
