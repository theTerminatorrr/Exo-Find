"""Raw CSV -> preprocessed .npz plus a manifest of hashes. Raw files are only read.

Run: python -m src.prepare_data
"""
import json

import numpy as np

from src.data_loader import RAW_DIR, load_data
from src.preprocessing import CONFIG, preprocess
from src.provenance import KNOWN_RAW, ROOT, environment, sha256

OUT = ROOT / "data" / "processed"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"config": CONFIG, "environment": environment(), "files": {}}
    for split, name in [("train", "exoTrain.csv"), ("test", "exoTest.csv")]:
        X, y = load_data(split)
        if not np.isfinite(X).all():
            raise ValueError(f"{name} contains NaN or infinite flux values")
        raw_hash = sha256(RAW_DIR / name)
        if raw_hash != KNOWN_RAW[name]:
            print(f"WARNING: {name} differs from the file behind the archived results")
        path = OUT / f"{split}.npz"
        np.savez_compressed(path, X=preprocess(X), y=y)
        manifest["files"][split] = {
            "raw_sha256": raw_hash, "matches_archive": raw_hash == KNOWN_RAW[name],
            "processed_sha256": sha256(path),
            "stars": len(y), "planets": int(y.sum()), "length": X.shape[1]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
