# Exoplanet Finder

A 1D CNN that flags planet-host candidates in Kepler light curves, with a Streamlit app.

## Data
Kaggle "Kepler labelled time series data" ([provenance and hashes](docs/DATA_PROVENANCE.md)). Put `exoTrain.csv` and `exoTest.csv` in `data/raw/`.

| Split | Stars | Confirmed hosts |
|---|---|---|
| Train | 5087 | 37 |
| Test | 570 | 5 |

## Method
- Preprocessing: median detrend (window 101), upward clip at 3 sigma, robust per-star scaling
- Baseline: random forest on 14 summary features
- Model: 1D CNN, balanced batches; time shift, reversal and noise augmentation on training data only
- Evaluation: stratified 5-fold CV; threshold chosen from out-of-fold predictions

## Results
Test and random forest values are recorded from earlier runs. CNN out-of-fold values are reproduced from `models/oof.npz`.

| Metric | Random forest (CV) | CNN (CV) | CNN (test) |
|---|---|---|---|
| PR-AUC | 0.023 | 0.504 ± 0.068 | 0.420 |
| Precision | 0.019 | 0.513 | 0.308 |
| Recall | 0.216 | 0.541 | 0.800 |
| F1 | 0.034 | 0.526 | 0.444 |

CNN CV PR-AUC is the fold mean (pooled: 0.442). Test confusion: TP 4, FP 9, FN 1, TN 556.

## Limitations
- Only 5 test planets, so test metrics are very uncertain.
- The CV threshold metrics are optimistic (threshold chosen on the same predictions).
- The model score is not a calibrated probability.
- Label 1 means "not labelled as a confirmed host", not "no planet" or "false positive".
- The classes show different preparation traces (zero median).
- No target or system IDs, so leakage between related stars is unchecked.
- Test labels were inspected in Phase 1; there is no blind holdout.
- Output prioritises candidates for review; it is not confirmation.

## Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Reproduce
```bash
python -m src.report_oof      # metrics, intervals, calibration (no raw data needed)
python -m src.audit_data      # check raw files and their hashes
python -m src.prepare_data    # build data/processed/
python -m src.train --seeds 42 1 2   # writes to runs/, never to models/
python -m src.evaluate        # test report at the saved threshold
python -m src.injection       # injection-recovery
python export_web_config.py   # after changing the threshold, config or ONNX model
pytest -q
```
The model reported here was trained on a Colab T4 GPU. See the [model card](docs/MODEL_CARD.md) and the [register status](docs/REGISTER_STATUS.md).

## Docker
```bash
docker build -t exoplanet-finder .
docker run -p 8501:8501 exoplanet-finder
```