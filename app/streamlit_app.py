import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict import load_model, load_threshold, predict_proba  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402

LENGTH = 3197

get_model = st.cache_resource(load_model)


@st.cache_data
def read_csv(file):
    return pd.read_csv(file)


st.set_page_config(page_title="Exoplanet Finder", layout="wide")
st.title("Exoplanet Finder")
st.write("A 1D CNN looks for planet transits in Kepler light curves.")

with st.sidebar:
    st.header("Model performance")
    st.write("Held-out test set: 570 stars, 5 planets")
    st.write("PR-AUC 0.420 (random 0.009)")
    st.write("Found 4 of 5 planets, with 9 false positives")
    st.caption("With only 5 planets, these numbers are very uncertain.")

file = st.file_uploader(f"Upload a CSV: one star per row, {LENGTH} flux values",
                        type="csv")
if file is None:
    st.info("Try data/raw/exoTest.csv")
    st.stop()

df = read_csv(file)
labels = df.pop("LABEL") if "LABEL" in df.columns else None

flux = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32")
if len(flux) == 0 or flux.shape[1] != LENGTH or not np.isfinite(flux).all():
    st.error(f"Each row needs exactly {LENGTH} numeric flux values, with no gaps.")
    st.stop()

row = st.number_input(f"Star number (0 to {len(flux) - 1})",
                      min_value=0, max_value=len(flux) - 1, value=0)
star = flux[row]

threshold = load_threshold()
score = float(predict_proba(get_model(), star)[0])

left, right = st.columns(2)
left.metric("Model score", f"{score:.3f}")
right.metric("Decision threshold", f"{threshold:.3f}")

if score >= threshold:
    st.success("Planet candidate (needs follow-up to confirm)")
else:
    st.warning("Not flagged as a planet")
st.caption("The score is a ranking score, not the probability of a planet.")

if labels is not None:
    actual = "planet" if labels.iloc[row] == 2 else "no planet"
    st.write(f"Label in the file: **{actual}**")

st.subheader("Raw light curve")
st.line_chart(star)
st.subheader("After preprocessing")
st.line_chart(preprocess(star[None, :])[0])

