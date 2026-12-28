"""Write docs/model_config.json from the preprocessing config and saved threshold."""
import json

from src.predict import load_threshold
from src.preprocessing import CONFIG
from src.provenance import ROOT, sha256

config = {"length": 3197, "threshold": load_threshold(), "lower_clip": -20.0, "scale": 5.0,
          **CONFIG, "model_sha256": sha256(ROOT / "docs" / "model.onnx")}
(ROOT / "docs" / "model_config.json").write_text(json.dumps(config, indent=2) + "\n")
print("Saved docs/model_config.json")
