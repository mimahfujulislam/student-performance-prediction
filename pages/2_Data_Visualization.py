"""
2_Data_Visualization.py
-----------------------
Step 2 of the ML workflow: look at the data in pictures.

Numbers in a table hide patterns that a chart shows instantly: the shape of a
distribution, outliers, and how features move together with the target.
"""

import matplotlib.pyplot as plt
import streamlit as st

from utils.config import TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from utils.state import get_dataset
from utils.ui import setup_page, learn
from utils.visualization import (
    label,
    distribution_stats,
    describe_skew,
    distribution_plot,
    correlation_matrix,
    correlation_heatmap,
    correlation_with_target,
    linear_trend,
    scatter_plot,
    box_plot,
)

setup_page("Data Visualization", "📊")


def show(fig):
    """Display a Matplotlib figure, then close it to free memory."""
    st.pyplot(fig)
    plt.close(fig)  # without this, every rerun would leave another figure in memory


st.title("📊 Data Visualization")
st.caption("Step 2 of the workflow: use charts to see patterns that tables hide.")

df = get_dataset()

# The page needs at least the numeric features and the target.
needed = NUMERIC_FEATURES + [TARGET]
absent = [c for c in needed if c not in df.columns]
if absent:
    st.error(f"This dataset is missing column(s) needed for the charts: {', '.join(absent)}")
    st.stop()  # stop running the rest of the page

st.info(
    "Charts use the dataset exactly as loaded: each chart skips missing values, and "
    "duplicate rows are still included. Cleaning happens in the Preprocessing step.",
    icon="ℹ️",
)

# ---------------------------------------------------------------------------
# 1. Distributions
# ---------------------------------------------------------------------------
st.header("1. Distributions")
st.markdown("How are the values of each column spread out?")

c1, c2 = st.columns(2)
bins = c1.slider("Number of bins (bars)", 5, 60, 25, help="More bins show more detail, but get noisier.")
show_kde = c2.checkbox("Show smooth curve (KDE)", value=True)

dist_columns = ["study_hours", "attendance", "previous_score", TARGET]
tabs = st.tabs([label(c) for c in dist_columns] + ["Other columns"])

for tab, column in zip(tabs, dist_columns + [None]):
    with tab:
        if column is None:  # the "Other columns" tab lets the user choose
            others = [c for c in NUMERIC_FEATURES if c not in dist_columns]
            column = st.selectbox("Column", others, format_func=label)
        left, right = st.columns([3, 1])
        with left:
            show(distribution_plot(df, column, bins=bins, show_kde=show_kde))
        with right:
            s = distribution_stats(df, column)
            st.metric("Mean", f"{s['mean']:.1f}")
            st.metric("Median", f"{s['median']:.1f}")
            st.metric("Std. deviation", f"{s['std']:.1f}")
            st.caption(f"Range {s['min']:.1f} to {s['max']:.1f}, n = {s['n']:,}")
        st.markdown(f"**Shape:** {describe_skew(s['skew'])} (skewness = {s['skew']:.2f}).")

learn(
    "Reading a histogram",
    "- Each bar counts the students whose value falls in that range (a **bin**).\n"
    "- The **mean** (solid line) is the average. The **median** (dashed line) is the middle "
    "value. If they are far apart, a long tail is pulling the mean towards it.\n"
    "- **Skewness** measures that tail: about 0 is symmetric, positive means a tail to the "
    "right, negative a tail to the left. Attendance is left-skewed because most students "
    "attend often and only a few rarely.\n"
    "- **Standard deviation** is the typical distance from the mean: a bigger number means "
    "a wider spread.\n"
    "- Look for **outliers** (isolated bars far from the rest) and impossible values.\n\n"
    "**Why it matters for ML:** distance-based models such as K-Nearest Neighbors are "
    "sensitive to columns measured on very different scales (attendance goes to 100, study "
    "hours to about 8). That is why we will **scale** features in Phase 4.",
)

# ---------------------------------------------------------------------------
# 2. Correlation
# ---------------------------------------------------------------------------
st.header("2. Correlation heatmap")
st.markdown("Which numeric columns move together?")

corr = correlation_matrix(df)
left, right = st.columns([3, 2])
with left:
    show(correlation_heatmap(corr))
with right:
    st.markdown("**Correlation with final score**")
    st.dataframe(correlation_with_target(df), hide_index=True, width="stretch")
    st.caption("Blue = move together, red = move in opposite directions, grey = no straight-line link.")

learn(
    "What correlation (r) means, and what it doesn't",
    "- **r** ranges from **−1 to +1**. +1: as one goes up, the other always goes up in a "
    "perfectly straight line. −1: one goes up, the other goes down. 0: no straight-line link.\n"
    "- Rough guide: |r| below 0.3 is weak, 0.3 to 0.6 moderate, above 0.6 strong.\n"
    "- **Correlation only measures straight-line relationships.** In our data, sleep has "
    "a curved effect (about 7.5 hours is best; less *and* more are worse). Its r is small, "
    "yet sleep does matter. Section 3 shows this with the binned-average line.\n"
    "- **Correlation is not causation.** Two things can move together because a third "
    "thing drives both.\n"
    "- **Features correlated with each other** (here attendance and assignment completion) "
    "carry overlapping information. That's fine for prediction, but it makes it harder to "
    "say which one 'matters' in a linear model.",
)

# ---------------------------------------------------------------------------
# 3. Relationships with the target
# ---------------------------------------------------------------------------
st.header("3. Features vs. final score")
st.markdown("Each dot is one student. The dark line shows the overall trend.")

c1, c2 = st.columns(2)
hue_choice = c1.selectbox("Colour dots by", ["Nothing"] + CATEGORICAL_FEATURES, format_func=lambda c: c if c == "Nothing" else label(c))
trend = c2.radio("Trend line", ["Straight line", "Binned average", "None"], horizontal=True)
hue = None if hue_choice == "Nothing" else hue_choice

rel_tabs = st.tabs(["Study hours vs. score", "Attendance vs. score", "Explore any feature"])
for tab, x in zip(rel_tabs, ["study_hours", "attendance", None]):
    with tab:
        if x is None:
            x = st.selectbox("Feature on the x-axis", NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("sleep_hours"), format_func=label)
        show(scatter_plot(df, x, TARGET, hue=hue, trend=trend))
        pair = df[[x, TARGET]].dropna()
        r = pair[x].corr(pair[TARGET])
        slope, _ = linear_trend(pair[x], pair[TARGET])
        st.markdown(
            f"**r = {r:.2f}**. On average, the score changes by **{slope:+.2f} points** for each "
            f"1-unit increase in {label(x).lower()} (straight-line fit)."
        )

learn(
    "Reading a scatter plot",
    "- **Direction:** dots rising to the right mean a positive relationship.\n"
    "- **Strength:** a tight band means a strong relationship; a wide cloud means a weak one, "
    "or one hidden among many other influences.\n"
    "- **Shape:** switch the trend line to **Binned average** and choose *Sleep hours per night* "
    "in the third tab. Scores rise up to about 7 to 8 hours of sleep, then dip again: a gentle "
    "**non-linear** (curved) relationship that a straight line averages away. Linear Regression "
    "can't follow a curve like this, but tree-based models can. Remember that when we compare "
    "models in Phase 6.\n"
    "- **Spread around the line** is everything the feature does *not* explain. No model "
    "can remove the purely random part (noise).",
)

# ---------------------------------------------------------------------------
# 4. Categorical features
# ---------------------------------------------------------------------------
st.header("4. Categories vs. final score")
cat_cols = st.columns(len(CATEGORICAL_FEATURES))
for col, cat in zip(cat_cols, CATEGORICAL_FEATURES):
    with col:
        st.markdown(f"**{label(cat)}**")
        if cat in df.columns:
            show(box_plot(df, cat))
        else:
            st.info(f"Column `{cat}` is not in this dataset.")

learn(
    "Reading a box plot",
    "- The **line inside the box** is the median score of that group.\n"
    "- The **box** holds the middle 50% of students (from the 25th to the 75th percentile).\n"
    "- The **whiskers** reach the furthest points that are not unusually far away; dots beyond "
    "them are possible **outliers**.\n"
    "- If boxes sit at different heights, the category is related to the score, so it is "
    "worth giving to the model (after **encoding** it as numbers in Phase 4).",
)

learn(
    "Are we 'peeking' at the test data?",
    "We are looking at the whole dataset here, before splitting it into training and test "
    "sets. That's normal for understanding data. The rule that matters: from Phase 4 on, any "
    "value the model **learns from** (fill-in values, scaling, the model itself) must be "
    "calculated from the **training set only**. Then the test set stays a fair, unseen exam.",
)

st.divider()
st.caption("Next: **Prediction**: estimate a student's final score.")
