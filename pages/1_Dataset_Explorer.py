"""
1_Dataset_Explorer.py
---------------------
Step 1 of the ML workflow: load a dataset and inspect it.

The number at the start of the file name sets the page order in the sidebar;
Streamlit shows the name without the number and underscores ("Dataset Explorer").
"""

import streamlit as st

from utils.config import SAMPLE_DATA_PATH, FEATURES, TARGET
from utils.data_loader import load_uploaded_csv, validate_dataset
from utils.eda import (
    column_summary,
    numeric_statistics,
    categorical_summary,
    missing_summary,
    duplicate_rows,
)
from utils.state import get_dataset, get_data_source, set_dataset, reset_to_sample, SAMPLE_SOURCE
from utils.ui import setup_page, learn

setup_page("Dataset Explorer", "🔍")

st.title("🔍 Dataset Explorer")
st.caption("Step 1 of the workflow: get to know your data before building any model.")

# ---------------------------------------------------------------------------
# 1. Choose the data
# ---------------------------------------------------------------------------
# The uploader's `key` contains a version number. Increasing the number gives
# Streamlit a brand-new, empty uploader, which is how we clear it on reset.
if "uploader_version" not in st.session_state:
    st.session_state["uploader_version"] = 0

with st.container(border=True):
    st.subheader("1. Choose your data")
    left, right = st.columns([3, 2])

    with left:
        uploaded = st.file_uploader(
            "Upload your own student CSV (optional)",
            type=["csv"],
            key=f"uploader_{st.session_state['uploader_version']}",
            help="Required columns: " + ", ".join(FEATURES + [TARGET]),
        )

    with right:
        st.markdown("**No file?** The sample dataset is loaded automatically.")
        # Let users download the sample so they can see the expected format.
        st.download_button(
            "⬇️ Download sample CSV",
            data=SAMPLE_DATA_PATH.read_bytes(),
            file_name="student_performance.csv",
            mime="text/csv",
        )
        if get_data_source() != SAMPLE_SOURCE:
            if st.button("↩️ Switch back to sample data"):
                reset_to_sample()
                st.session_state.pop("upload_key", None)
                st.session_state["uploader_version"] += 1
                st.rerun()  # start the script again so the page shows the sample

    # Process a NEW upload only once. Without this check the file would be
    # re-read on every rerun (every click anywhere on the page).
    if uploaded is not None:
        upload_key = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.get("upload_key") != upload_key:
            try:
                new_df = load_uploaded_csv(uploaded)
            except ValueError as err:
                st.error(f"Could not read **{uploaded.name}**: {err}")
            else:
                errors, warnings = validate_dataset(new_df)
                if errors:
                    st.error(
                        f"**{uploaded.name}** can't be used yet:\n\n"
                        + "\n".join(f"- {e}" for e in errors)
                        + "\n\nThe app is still using the previous dataset."
                    )
                else:
                    set_dataset(new_df, f"Uploaded file: {uploaded.name}")
                    st.session_state["upload_key"] = upload_key
                    st.success(f"Loaded **{uploaded.name}**: {len(new_df):,} rows.")
                    for warning in warnings:
                        st.warning(warning)

df = get_dataset()
st.markdown(f"**Now exploring:** {get_data_source()}")

# ---------------------------------------------------------------------------
# 2. Overview numbers
# ---------------------------------------------------------------------------
n_missing_cells = int(df.isna().sum().sum())
n_duplicates = int(df.duplicated().sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{df.shape[0]:,}", border=True)
c2.metric("Columns", df.shape[1], border=True)
c3.metric("Missing cells", n_missing_cells, border=True)
c4.metric("Duplicate rows", n_duplicates, border=True)

# ---------------------------------------------------------------------------
# 3. Detailed views, one tab each
# ---------------------------------------------------------------------------
tab_preview, tab_columns, tab_stats, tab_missing, tab_dupes = st.tabs(
    ["Preview", "Columns & types", "Statistics", "Missing values", "Duplicates"]
)

with tab_preview:
    view = st.radio("Show", ["First rows", "Last rows", "Random rows"], horizontal=True)
    max_rows = max(2, min(100, len(df)))
    n_rows = st.slider("Number of rows", 1, max_rows, min(10, len(df)))
    if view == "First rows":
        st.dataframe(df.head(n_rows), width="stretch")
    elif view == "Last rows":
        st.dataframe(df.tail(n_rows), width="stretch")
    else:
        # random_state fixes the "random" choice, so it doesn't change on every click.
        st.dataframe(df.sample(n=min(n_rows, len(df)), random_state=42), width="stretch")
    st.caption("Empty cells (None / NaN) are missing values. We'll deal with them in preprocessing.")
    learn(
        "Reading a DataFrame",
        "A **DataFrame** is pandas' table: each **row** is one student (one *sample*) and "
        "each **column** is one piece of information. `df.head(n)` shows the first n rows, "
        "`df.tail(n)` the last n, `df.sample(n)` a random n.",
    )

with tab_columns:
    st.dataframe(column_summary(df), hide_index=True, width="stretch")
    learn(
        "Data types and column roles",
        "- **float64 / int64**: numbers. Models can use them directly.\n"
        "- **object / str**: text. Models only understand numbers, so text categories like "
        "`Low / Medium / High` must be **encoded** into numbers first (Phase 4).\n"
        "- The **Role** column shows each column's job: features go into the model, the "
        "target is what we predict, and the ID is left out because a student number has "
        "nothing to do with exam performance.\n"
        "- If a column you expect to be numeric shows a text type, it probably contains a "
        "stray word or symbol somewhere.",
    )

with tab_stats:
    st.markdown("**Numeric columns**")
    stats = numeric_statistics(df)
    if stats.empty:
        st.info("This dataset has no numeric columns.")
    else:
        st.dataframe(stats, width="stretch")
    learn(
        "What these statistics mean",
        "- **count**: how many values are present (missing ones are not counted)\n"
        "- **mean**: the average\n"
        "- **std**: standard deviation, the typical distance from the mean (spread)\n"
        "- **min / max**: smallest and largest values; useful for spotting impossible "
        "values such as attendance of 140%\n"
        "- **25% / 50% / 75%**: quartiles. 50% is the **median**: half the students are "
        "below it. If the mean and median are far apart, the data is skewed.",
    )

    cat = categorical_summary(df)
    if cat:
        st.markdown("**Categorical columns**")
        cols = st.columns(len(cat))
        for col, (name, table) in zip(cols, cat.items()):
            with col:
                st.markdown(f"`{name}`")
                st.dataframe(table, hide_index=True, width="stretch")

with tab_missing:
    missing = missing_summary(df)
    if missing.empty:
        st.success("No missing values. 🎉")
    else:
        left, right = st.columns([2, 3])
        left.dataframe(missing, hide_index=True, width="stretch")
        right.bar_chart(missing, x="Column", y="Missing %", horizontal=True)
        if TARGET in df.columns and df[TARGET].isna().any():
            st.warning("Some rows have no final_score. They can't be used for training.")
    learn(
        "Why missing values matter",
        "Most scikit-learn models **crash** if they receive an empty value (NaN). Common fixes:\n\n"
        "- **Drop** rows with missing values: simple, but throws data away.\n"
        "- **Impute** (fill in) a value: the median for numbers, the most frequent value "
        "for categories.\n\n"
        "We'll impute in Phase 4. Importantly, the fill-in values will be calculated from "
        "the **training data only**, so the test set stays truly unseen (no data leakage).",
    )

with tab_dupes:
    if n_duplicates == 0:
        st.success("No duplicate rows. 🎉")
    else:
        st.warning(
            f"{n_duplicates} row(s) are exact copies of another row. "
            "All copies are shown below, next to each other."
        )
        st.dataframe(duplicate_rows(df), width="stretch")
    learn(
        "Why duplicates are a problem",
        "A duplicated student counts twice, so the model gives that student extra weight. "
        "Worse, if one copy lands in the training set and the other in the test set, the "
        "model is tested on a student it has already seen. That makes its score look "
        "better than it really is. We'll remove duplicates **before** splitting the data.",
    )

st.divider()
st.caption("Next: **Data Visualization** (coming in Phase 3).")
