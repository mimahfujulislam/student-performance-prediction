"""
config.py
---------
One place for every "magic value" in the project.

WHY THIS FILE EXISTS
If the feature names were typed separately in the training page and in the
prediction page, one typo would make the model receive the wrong columns.
Keeping them here means every file imports the SAME list, so training and
prediction always agree.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Path(__file__) is this file; .parent is utils/; .parent again is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

SAMPLE_DATA_PATH = DATA_DIR / "student_performance.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# A "random state" (seed) makes random operations repeat exactly.
# Same seed -> same dataset, same train/test split, same Random Forest.
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
ID_COLUMN = "student_id"      # an identifier, NOT a feature (it carries no meaning)
TARGET = "final_score"        # what we want to predict (the "label" or "y")

# Numeric features: numbers where "bigger" means "more of something".
NUMERIC_FEATURES = [
    "study_hours",            # hours studied per day
    "attendance",             # % of classes attended
    "previous_score",         # score on the previous exam (0-100)
    "assignment_completion",  # % of assignments submitted
    "sleep_hours",            # hours of sleep per night
]

# Categorical features: labels/categories, not numbers.
CATEGORICAL_FEATURES = [
    "class_participation",    # Low / Medium / High
    "internet_access",        # Yes / No
]

# The full list of model inputs ("X"). Notice TARGET is NOT here:
# putting the answer inside the inputs is the most basic form of data leakage.
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Allowed category values (used for validation and for the prediction form).
CATEGORY_LEVELS = {
    "class_participation": ["Low", "Medium", "High"],
    "internet_access": ["No", "Yes"],
}

# Sensible valid ranges for each numeric column (used for validation and form limits).
VALID_RANGES = {
    "study_hours": (0.0, 12.0),
    "attendance": (0.0, 100.0),
    "previous_score": (0.0, 100.0),
    "assignment_completion": (0.0, 100.0),
    "sleep_hours": (0.0, 12.0),
    "final_score": (0.0, 100.0),
}

# The four regression algorithms the app will compare (trained in Phase 5).
MODEL_DESCRIPTIONS = {
    "Linear Regression": "Fits a straight-line formula: score = a·study + b·attendance + ... Simple and easy to explain.",
    "Decision Tree": "Asks a chain of yes/no questions (e.g. 'study_hours > 3?') to reach a prediction.",
    "Random Forest": "Averages many different decision trees, which usually makes predictions more stable.",
    "K-Nearest Neighbors": "Finds the K most similar students in the training data and averages their scores.",
}
MODEL_NAMES = list(MODEL_DESCRIPTIONS)

# Safety check that runs on import: fail loudly if someone adds the target to FEATURES.
assert TARGET not in FEATURES, "Data leakage: the target must not be an input feature!"
