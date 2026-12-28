import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.diagnostics import diagnose, phase_fold  # noqa: E402
from src.predict import load_model, load_threshold, predict_proba  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402

LENGTH = 3197

get_model = st.cache_resource(load_model)


@st.cache_data
def read_csv(file):
    return pd.read_csv(file)


st.set_page_config(page_title="Exoplanet Finder", layout="wide")
st.title("Exoplanet Finder")
st.write("A 1D CNN ranks Kepler light curves for further review.")
st.info("Model output is candidate prioritisation, not exoplanet confirmation.")

with st.sidebar:
    st.header("Recorded test result")
    st.write("570 stars, 5 confirmed hosts")
    st.write("PR-AUC 0.420 (random 0.009)")
    st.write("Flagged 4 of 5 hosts and 9 other stars")
    st.caption("One run, not independently reproduced. Very uncertain with 5 hosts.")
    st.header("Limitations")
    st.caption("Label 1 means not labelled as a confirmed host, not 'no planet'. The classes "
               "show different preparation traces. No star IDs, so leakage between related "
               "stars is unchecked. Test labels were inspected earlier.")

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
    st.success("High-priority model candidate (needs independent follow-up)")
else:
    st.warning("Not flagged by the model")
st.caption("The score is a ranking score, not the probability of a planet.")

if labels is not None:
    actual = "confirmed-planet host" if labels.iloc[row] == 2 else "not labelled as a host"
    st.write(f"Label in the file: **{actual}**")

st.subheader("Raw light curve")
st.line_chart(star)
st.subheader("After preprocessing")
st.line_chart(preprocess(star[None, :])[0])

st.subheader("Transit diagnostics (approximate)")
if st.checkbox("Search for periodic dips"):
    result = diagnose(star)
    st.table(pd.DataFrame({"value": result}).loc[[
        "period_days_approx", "duration_hours_approx", "depth_in_noise_units", "snr", "events",
        "odd_even_difference", "secondary_depth", "variability_to_noise"]])
    phase, z = phase_fold(star, result["period_samples"], result["start_sample"])
    st.scatter_chart(pd.DataFrame({"phase": phase, "flux": z}), x="phase", y="flux")
    st.caption("Best box-shaped dip from flux alone, assuming even 29.4-minute sampling. "
               "A best fit always exists, even in pure noise. No centroid or background check.")
