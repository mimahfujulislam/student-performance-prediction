"""
app.py - starter version (Phase 1)
----------------------------------
A small working app to confirm deployment works.
Phase 2 replaces this with the full Home Dashboard.

Run locally with:  streamlit run app.py
"""

import streamlit as st

from utils.config import FEATURES, TARGET
from utils.data_loader import load_sample_data

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

st.title("🎓 Student Performance Prediction")
st.write("Phase 1 check: the dataset loads and the app is online. The full dashboard comes in Phase 2.")

df = load_sample_data()

col1, col2 = st.columns(2)
col1.metric("Records", len(df))
col2.metric("Input features", len(FEATURES))

st.dataframe(df.head(10))
st.caption(f"Target column: {TARGET}. Synthetic data for learning, not real students.")
