"""
eda.py
------
Helper functions for Exploratory Data Analysis (EDA).

EDA means "look carefully at the data before building any model": what columns
exist, what type each one is, what typical values look like, and what is
missing or wrong. Problems found here decide what preprocessing we need later.

These functions only use pandas (no Streamlit), so they are easy to test.
"""

import pandas as pd

from utils.config import ID_COLUMN, TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES


def column_role(col: str) -> str:
    """Describe the job a column plays in our ML problem."""
    if col == TARGET:
        return "Target (what we predict)"
    if col == ID_COLUMN:
        return "Identifier (not used)"
    if col in NUMERIC_FEATURES:
        return "Numeric feature"
    if col in CATEGORICAL_FEATURES:
        return "Categorical feature"
    return "Extra column (not used)"


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: data type, role, missing count, unique values, an example."""
    rows = []
    for col in df.columns:
        series = df[col]
        non_missing = series.dropna()
        rows.append(
            {
                "Column": col,
                "Data type": str(series.dtype),
                "Role": column_role(col),
                "Non-missing": int(series.notna().sum()),
                "Missing": int(series.isna().sum()),
                "Unique values": int(series.nunique()),
                "Example value": str(non_missing.iloc[0]) if len(non_missing) else "",
            }
        )
    return pd.DataFrame(rows)


def numeric_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Count, mean, std, min, quartiles and max for every numeric column."""
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return pd.DataFrame()
    # .T (transpose) turns columns into rows, which is easier to read.
    return numeric.describe().T.round(2)


def categorical_summary(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """For each text/category column (except the ID), how often each value appears."""
    summaries = {}
    text_cols = df.select_dtypes(exclude="number").columns
    for col in text_cols:
        if col == ID_COLUMN:
            continue  # every ID is unique, so counting them tells us nothing
        counts = df[col].fillna("(missing)").value_counts()
        summaries[col] = pd.DataFrame(
            {
                "Value": counts.index.astype(str),
                "Count": counts.to_numpy(),
                "Percent": (100 * counts / len(df)).round(1).to_numpy(),
            }
        )
    return summaries


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Only the columns that have missing values, worst first."""
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    return pd.DataFrame(
        {
            "Column": missing.index,
            "Missing": missing.to_numpy(),
            "Missing %": (100 * missing / len(df)).round(2).to_numpy(),
        }
    )


def duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Every row that has an exact copy somewhere, with copies placed next to each other.

    keep=False marks ALL copies (not just the second one), so you can compare them.
    """
    dupes = df[df.duplicated(keep=False)]
    return dupes.sort_values(by=list(df.columns))
