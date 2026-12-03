"""
data_loader.py
--------------
Functions for loading the dataset (sample file or user upload) and checking
that it has the columns the app needs.

Every page will call these functions instead of reading CSVs on its own,
so loading and validation behave the same everywhere.
"""

import pandas as pd

from utils.config import (
    SAMPLE_DATA_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    CATEGORY_LEVELS,
    TARGET,
)
from utils.data_generator import generate_student_data


def load_sample_data() -> pd.DataFrame:
    """
    Load the bundled sample CSV. If the file is missing (for example, it was
    deleted), regenerate it so the app still works.
    """
    if not SAMPLE_DATA_PATH.exists():
        df = generate_student_data()
        SAMPLE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(SAMPLE_DATA_PATH, index=False)
        return df
    return pd.read_csv(SAMPLE_DATA_PATH)


def load_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """
    Read a CSV the user uploaded (works with a Streamlit UploadedFile or a path).

    Raises ValueError with a friendly message if the file can't be read.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file is empty.")
    except pd.errors.ParserError:
        raise ValueError("The file could not be parsed. Make sure it is a valid comma-separated CSV.")
    except UnicodeDecodeError:
        raise ValueError("The file encoding is not supported. Save it as UTF-8 CSV and try again.")

    if df.empty:
        raise ValueError("The uploaded CSV has headers but no data rows.")

    # Tidy column names: " Study Hours " -> "study_hours"
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def validate_dataset(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Check that a DataFrame can be used by the app.

    Returns
    -------
    (errors, warnings)
        errors   -> problems that stop the app (e.g. a required column is missing)
        warnings -> things worth knowing that the preprocessing step can fix
    """
    errors, warnings = [], []

    # 1. Required columns
    required = FEATURES + [TARGET]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required column(s): {', '.join(missing_cols)}")
        return errors, warnings  # no point checking further

    # 2. Numeric columns must actually contain numbers
    for col in NUMERIC_FEATURES + [TARGET]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            # to_numeric with errors="coerce" turns bad text into NaN; count them.
            bad = pd.to_numeric(df[col], errors="coerce").isna().sum() - df[col].isna().sum()
            errors.append(f"Column '{col}' should be numeric but has {bad} non-numeric value(s).")

    # 3. Categorical columns should only use known labels
    for col in CATEGORICAL_FEATURES:
        allowed = set(CATEGORY_LEVELS[col])
        found = set(df[col].dropna().astype(str).unique())
        unknown = found - allowed
        if unknown:
            warnings.append(
                f"Column '{col}' has unexpected value(s) {sorted(unknown)}; expected {sorted(allowed)}."
            )

    # 4. Data-quality notes (fixable in preprocessing)
    n_missing = int(df[required].isna().sum().sum())
    if n_missing:
        warnings.append(f"{n_missing} missing value(s) found. They will be handled in preprocessing.")
    n_dup = int(df.duplicated().sum())
    if n_dup:
        warnings.append(f"{n_dup} duplicate row(s) found. They will be removed in preprocessing.")
    if df[TARGET].isna().any():
        warnings.append("Some rows have no final_score; they cannot be used for training.")
    if len(df) < 50:
        warnings.append("Fewer than 50 rows: model results will be unreliable.")

    return errors, warnings
