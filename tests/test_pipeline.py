import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.artifact_check import longest_flat_run
from src.audit_data import audit
from src.diagnostics import diagnose
from src.injection import inject, retention
from src.metrics import at_threshold, best_f1_threshold, calibration, full_report
from src.preprocessing import CONFIG, load_config, preprocess
from src.provenance import ROOT, sha256
from src.splits import folds, load_groups


def noise(n=2, length=3197, seed=0):
    return np.random.default_rng(seed).normal(0, 1, (n, length)).astype("float32")


def examples():
    df = pd.read_csv(ROOT / "docs" / "examples.csv")
    return df.drop(columns="LABEL").to_numpy("float32"), (df["LABEL"] == 2).to_numpy(int)


def test_config_is_validated(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(CONFIG | {"window": 100}))
    with pytest.raises(ValueError):
        load_config(path)


def test_web_config_is_in_sync():
    web = json.loads((ROOT / "docs" / "model_config.json").read_text())
    threshold = json.loads((ROOT / "models" / "threshold.json").read_text())["threshold"]
    assert web["threshold"] == threshold
    assert {k: web[k] for k in CONFIG} == CONFIG
    assert web["model_sha256"] == sha256(ROOT / "docs" / "model.onnx")


def test_metrics_and_threshold():
    y, prob = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.6, 0.9])
    report = at_threshold(y, prob, best_f1_threshold(y, prob))
    assert report["confusion"] == {"tn": 2, "fp": 1, "fn": 0, "tp": 2}
    assert 0 <= calibration(y, prob)["ece"] <= 1
    assert "intervals_95" in full_report(y, prob, 0.5)


def test_archived_oof_reproduces():
    data = np.load(ROOT / "models" / "oof.npz")
    report = full_report(data["y"], data["prob"], 0.8906369209289551)
    assert report["pr_auc"] == pytest.approx(0.44214, abs=1e-4)
    assert report["confusion"] == {"tn": 5031, "fp": 19, "fn": 17, "tp": 20}


def test_groups_never_cross_folds(tmp_path):
    n = 200
    frame = pd.DataFrame({"row": range(n), "target_id": [i // 2 for i in range(n)],
                          "system_id": ["s" if i in (0, 10) else None for i in range(n)]})
    frame.to_csv(tmp_path / "g.csv", index=False)
    groups = load_groups(tmp_path / "g.csv", n)
    assert groups[0] == groups[11]
    y = (np.arange(n) % 10 < 2).astype(int)
    for tr, va in folds(y, groups):
        assert not set(groups[tr]) & set(groups[va])


def test_audit_and_flat_run():
    df = pd.DataFrame({"LABEL": [2, 1, 1], "a": [1, 0, 0], "b": [2, 0, 0], "c": [3, 0, 0]})
    result = audit(df)
    assert result["duplicate_rows"] == 1 and result["zero_median_others"] == 2
    assert longest_flat_run(np.array([1, 1, 1, 2, 2])) == 3


def test_injection_retention_and_period_recovery():
    X = noise()
    injected, shapes = inject(X, 8, 9, 300, np.random.default_rng(1))
    assert retention(X, injected, shapes, 101) > 0.9
    assert diagnose(injected[0])["period_samples"] == pytest.approx(300, abs=1)


def test_end_to_end_smoke_with_onnx():
    pytest.importorskip("onnxruntime")
    from src.onnx_model import OnnxModel
    from src.predict import predict_proba
    X, y = examples()
    prob = predict_proba(OnnxModel(), X)
    assert prob[0] == pytest.approx(0.753, abs=0.002)  # value from the Keras app
    assert full_report(y, prob, 0.8906)["pr_auc"] > 0.9


def test_keras_onnx_parity():
    path = ROOT / "models" / "model.keras"
    if not path.exists():
        pytest.skip("models/model.keras is not in this checkout")
    keras = pytest.importorskip("keras")
    pytest.importorskip("onnxruntime")
    from src.onnx_model import OnnxModel
    from src.predict import predict_proba
    X = examples()[0]
    np.testing.assert_allclose(predict_proba(keras.models.load_model(path), X),
                               predict_proba(OnnxModel(), X), atol=1e-4)


def test_python_browser_preprocessing_parity(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    X = np.vstack([examples()[0], noise(1)])
    (tmp_path / "in.json").write_text(json.dumps(X.astype("float64").tolist()))
    script = tmp_path / "run.mjs"
    script.write_text(
        f"import {{ preprocess }} from '{(ROOT / 'docs' / 'preprocess.js').as_uri()}';\n"
        "import fs from 'fs';\n"
        "const X = JSON.parse(fs.readFileSync(process.argv[2]));\n"
        f"const c = {json.dumps(CONFIG)};\n"
        "console.log(JSON.stringify(X.map(x => preprocess(x, c))));\n")
    out = subprocess.run(["node", str(script), str(tmp_path / "in.json")],
                         check=True, capture_output=True, text=True).stdout
    np.testing.assert_allclose(np.array(json.loads(out)), preprocess(X), rtol=1e-3, atol=1e-3)
