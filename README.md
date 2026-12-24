# Exoplanet Finder

Detect exoplanet host stars from NASA Kepler light curves with a 1D CNN.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put `exoTrain.csv` and `exoTest.csv` in `data/raw/`.
