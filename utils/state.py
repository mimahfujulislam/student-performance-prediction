"""
state.py
--------
Keeps track of WHICH dataset the app is currently using, across all pages.

KEY STREAMLIT IDEA: the script reruns from top to bottom every time the user
clicks or types something. Normal Python variables are therefore lost on each
rerun. `st.session_state` is a dictionary that SURVIVES reruns and is shared by
every page during one browser session, so we store the dataset there.
"""

import streamlit as st

from utils.data_loader import load_sample_data

SAMPLE_SOURCE = "Sample dataset (synthetic)"

# Results that later phases will store and that depend on the dataset
# (preprocessed data, trained models, scores...). If the user switches to a
# different dataset, these become wrong, so we delete them.
DEPENDENT_KEYS = ["prepared_data", "trained_models", "evaluation_results", "best_model_name"]


@st.cache_data
def _load_sample_cached():
    """
    Load the sample CSV once and keep it in memory.

    @st.cache_data remembers the result of this function. The next call returns
    the stored copy instead of reading the file from disk again.
    """
    return load_sample_data()


def get_dataset():
    """Return the active dataset, loading the sample the first time."""
    if "df" not in st.session_state:
        # .copy() so that changes to our dataset never alter the cached original.
        st.session_state["df"] = _load_sample_cached().copy()
        st.session_state["data_source"] = SAMPLE_SOURCE
    return st.session_state["df"]


def get_data_source() -> str:
    """A short label describing where the active dataset came from."""
    get_dataset()  # makes sure something is loaded
    return st.session_state["data_source"]


def set_dataset(df, source: str):
    """Make `df` the active dataset and clear results based on the old one."""
    st.session_state["df"] = df
    st.session_state["data_source"] = source
    for key in DEPENDENT_KEYS:
        st.session_state.pop(key, None)  # pop(..., None) = delete if present, no error if not


def reset_to_sample():
    """Switch back to the bundled sample dataset."""
    set_dataset(_load_sample_cached().copy(), SAMPLE_SOURCE)
