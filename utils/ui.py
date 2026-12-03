"""
ui.py
-----
Small helpers that give every page the same look.
Colours themselves are set in .streamlit/config.toml.
"""

import streamlit as st

from utils.state import get_dataset, get_data_source


def setup_page(title: str, icon: str):
    """
    Configure the browser tab and draw the shared sidebar.

    st.set_page_config must be the FIRST Streamlit command on a page,
    so every page calls setup_page() right after its imports.
    """
    st.set_page_config(page_title=f"{title} · Student Performance", page_icon=icon, layout="wide")

    df = get_dataset()
    with st.sidebar:
        st.markdown("### 📂 Current dataset")
        st.caption(get_data_source())
        st.caption(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
        st.divider()
        st.caption("Learning project: predictions are estimates, not guarantees.")


def learn(title: str, body: str):
    """A collapsible box with a beginner-friendly explanation."""
    with st.expander(f"📘 Learn: {title}"):
        st.markdown(body)
