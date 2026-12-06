"""
visualization.py
----------------
Chart functions for the Data Visualization page, built with Matplotlib + Seaborn.

Each function RETURNS a Matplotlib Figure instead of showing it. The page then
hands the figure to Streamlit with st.pyplot(fig). Keeping charts here (and not
inside the page) means they can be reused and tested on their own.

Matplotlib vs Seaborn:
- Matplotlib draws everything: figures, axes, lines, labels.
- Seaborn sits on top of Matplotlib and makes statistical charts (histograms,
  box plots, heatmaps) in one line, working directly with pandas DataFrames.
"""

import matplotlib

matplotlib.use("Agg")  # draw to images, not to a desktop window (needed on servers)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from utils.config import TARGET, NUMERIC_FEATURES, CATEGORY_LEVELS

# ---------------------------------------------------------------------------
# Colours: one palette for the whole app
# ---------------------------------------------------------------------------
PRIMARY = "#257de0"                             # single-series charts (blue)
CATEGORY_COLORS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: colourblind-safe as a set of 3
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
# Diverging scale for correlations: red = negative, grey = none, blue = positive.
CORR_CMAP = LinearSegmentedColormap.from_list("corr", ["#ec4647", "#efefef", "#1757ac"])

# Friendly axis labels
LABELS = {
    "study_hours": "Study hours per day",
    "attendance": "Attendance (%)",
    "previous_score": "Previous exam score",
    "assignment_completion": "Assignment completion (%)",
    "sleep_hours": "Sleep hours per night",
    "final_score": "Final exam score",
    "class_participation": "Class participation",
    "internet_access": "Internet access",
}


def label(col: str) -> str:
    return LABELS.get(col, col)


# A consistent, quiet style for every chart: white background, light grid, no top/right borders.
sns.set_theme(
    style="whitegrid",
    rc={
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    },
)


# ---------------------------------------------------------------------------
# 1. Distributions
# ---------------------------------------------------------------------------
def distribution_stats(df: pd.DataFrame, column: str) -> dict:
    """Summary numbers for one column (missing values ignored)."""
    data = df[column].dropna()
    return {
        "n": int(data.size),
        "mean": float(data.mean()),
        "median": float(data.median()),
        "std": float(data.std()),
        "skew": float(data.skew()),
        "min": float(data.min()),
        "max": float(data.max()),
    }


def describe_skew(skew: float) -> str:
    """Turn a skewness number into plain words."""
    if skew > 0.5:
        return "right-skewed: most values are low, with a long tail of high values"
    if skew < -0.5:
        return "left-skewed: most values are high, with a long tail of low values"
    return "roughly symmetric: values spread evenly around the middle"


def distribution_plot(df: pd.DataFrame, column: str, bins: int = 30, show_kde: bool = True):
    """Histogram of one numeric column, with mean and median marked."""
    data = df[column].dropna()
    fig, ax = plt.subplots(figsize=(7, 3.8))

    # histplot counts how many students fall into each "bin" (value range).
    # kde=True adds a smooth curve estimating the shape of the distribution.
    sns.histplot(
        data, bins=bins, kde=show_kde, color=PRIMARY, alpha=0.85,
        edgecolor="white", linewidth=1, ax=ax,
    )
    mean, median = data.mean(), data.median()
    ax.axvline(mean, color=TEXT, linewidth=2, label=f"Mean = {mean:.1f}")
    ax.axvline(median, color=TEXT_MUTED, linewidth=2, linestyle="--", label=f"Median = {median:.1f}")

    ax.set_xlabel(label(column))
    ax.set_ylabel("Number of students")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Correlation
# ---------------------------------------------------------------------------
def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation between every pair of numeric features and the target."""
    cols = [c for c in NUMERIC_FEATURES + [TARGET] if c in df.columns]
    return df[cols].corr()


def correlation_heatmap(corr: pd.DataFrame):
    """Heatmap of a correlation matrix: blue = positive, red = negative, grey = none."""
    fig, ax = plt.subplots(figsize=(7, 5.6))
    # mask hides the upper triangle, which is a mirror copy of the lower one.
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap=CORR_CMAP, vmin=-1, vmax=1,
        center=0, square=True, linewidths=2, linecolor="white",
        annot_kws={"fontsize": 9},  # seaborn picks dark or light text per cell
        cbar_kws={"label": "Correlation (r)", "shrink": 0.8}, ax=ax,
    )
    names = [label(c) for c in corr.columns]
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names, rotation=0)
    ax.grid(False)
    fig.tight_layout()
    return fig


def correlation_with_target(df: pd.DataFrame) -> pd.DataFrame:
    """How strongly each numeric feature moves with final_score, strongest first."""
    corr = correlation_matrix(df)[TARGET].drop(TARGET)
    order = corr.abs().sort_values(ascending=False).index
    return pd.DataFrame(
        {"Feature": [label(c) for c in order], "r with final score": corr[order].round(2).to_numpy()}
    )


# ---------------------------------------------------------------------------
# 3. Relationships (scatter plots)
# ---------------------------------------------------------------------------
def linear_trend(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """
    Best straight line y = slope * x + intercept (least squares).
    np.polyfit with deg=1 fits a straight line; slope = change in y per 1 unit of x.
    """
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(slope), float(intercept)


def binned_trend(x: pd.Series, y: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    """
    Average y inside n_bins groups of x (each group holds about the same number
    of students). Unlike a straight line, this can follow curves.
    """
    groups = pd.qcut(x, q=n_bins, duplicates="drop")
    return (
        pd.DataFrame({"x": x, "y": y, "group": groups})
        .groupby("group", observed=True)
        .agg(x=("x", "mean"), y=("y", "mean"))
    )


def scatter_plot(df: pd.DataFrame, x: str, y: str = TARGET, hue: str | None = None,
                 trend: str = "Straight line"):
    """
    Scatter plot of x against y, one dot per student.

    trend: "Straight line" (least-squares fit), "Binned average" (follows curves) or "None".
    hue:   optional categorical column used to colour the dots.
    """
    cols = [x, y] + ([hue] if hue else [])
    data = df[cols].dropna()
    fig, ax = plt.subplots(figsize=(7, 4.2))

    if hue:
        levels = [lv for lv in CATEGORY_LEVELS.get(hue, sorted(data[hue].unique())) if lv in set(data[hue])]
        sns.scatterplot(
            data=data, x=x, y=y, hue=hue, hue_order=levels,
            palette=CATEGORY_COLORS[: len(levels)], s=26, alpha=0.7,
            edgecolor="white", linewidth=0.6, ax=ax,
        )
        # Legend above the plot so it never covers dots.
        ax.legend(title=label(hue), frameon=False, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), ncol=len(levels))
    else:
        sns.scatterplot(data=data, x=x, y=y, color=PRIMARY, s=26, alpha=0.55,
                        edgecolor="white", linewidth=0.6, ax=ax)

    # The trend is always drawn as a dark line; the page's caption explains it.
    if trend == "Straight line":
        slope, intercept = linear_trend(data[x], data[y])
        xs = np.linspace(data[x].min(), data[x].max(), 100)
        ax.plot(xs, slope * xs + intercept, color=TEXT, linewidth=2)
    elif trend == "Binned average":
        line = binned_trend(data[x], data[y])
        ax.plot(line["x"], line["y"], color=TEXT, linewidth=2, marker="o", markersize=6)

    ax.set_xlabel(label(x))
    ax.set_ylabel(label(y))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Categories (box plots)
# ---------------------------------------------------------------------------
def box_plot(df: pd.DataFrame, category: str, y: str = TARGET):
    """Final score for each category level, as box plots."""
    data = df[[category, y]].dropna()
    levels = [lv for lv in CATEGORY_LEVELS.get(category, sorted(data[category].unique())) if lv in set(data[category])]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.boxplot(
        data=data, x=category, y=y, order=levels, hue=category, hue_order=levels,
        palette=CATEGORY_COLORS[: len(levels)], width=0.5, linewidth=1.2,
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": TEXT_MUTED, "alpha": 0.6},
        legend=False, ax=ax,
    )
    # Label each box with its number of students, so small groups are obvious.
    counts = data[category].value_counts()
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"{lv}\n(n={counts[lv]})" for lv in levels])
    ax.set_xlabel(label(category))
    ax.set_ylabel(label(y))
    fig.tight_layout()
    return fig
