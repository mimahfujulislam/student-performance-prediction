"""
data_generator.py
-----------------
Creates a SYNTHETIC (computer-generated) student dataset for learning.

IMPORTANT HONESTY NOTE
We invent the rule that produces final_score below. A model trained on this
data can only "discover" OUR rule; it proves nothing about real students.
Synthetic data is great for practising the ML workflow, but it does not
establish real-world predictive validity.

HOW THE DATA IS MADE
1. Draw each feature from a realistic distribution (normal, beta, categorical).
2. Compute final_score from the features with a hidden formula + random noise.
   The noise represents everything we did not measure (luck, stress, exam
   difficulty), so no model can ever be perfect on it.
3. Deliberately add a few missing values and duplicate rows so the
   preprocessing step has real problems to fix.
"""

import numpy as np
import pandas as pd

from utils.config import RANDOM_STATE, TARGET, ID_COLUMN


def generate_student_data(
    n_students: int = 1000,
    missing_rate: float = 0.03,
    n_duplicates: int = 15,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate a synthetic student-performance dataset.

    Parameters
    ----------
    n_students : number of unique students to create.
    missing_rate : fraction of values to blank out in some columns (0.03 = 3%).
    n_duplicates : number of exact duplicate rows to append (simulates data-entry errors).
    random_state : seed so the same data is produced every time.

    Returns
    -------
    pandas.DataFrame with an ID column, 7 feature columns and the target.
    """
    if n_students < 50:
        raise ValueError("Use at least 50 students so the models have something to learn from.")

    # default_rng is NumPy's modern random number generator.
    rng = np.random.default_rng(random_state)
    n = n_students

    # ---- 1. Features -------------------------------------------------------
    # Normal distribution: most students near the mean, fewer at the extremes.
    # np.clip keeps values inside realistic bounds (no negative study hours).
    study_hours = np.clip(rng.normal(loc=3.0, scale=1.3, size=n), 0, 10)

    # Beta(8, 2) is skewed toward high values: most students attend often.
    attendance = np.clip(100 * rng.beta(8, 2, size=n), 30, 100)

    previous_score = np.clip(rng.normal(65, 13, size=n), 20, 100)

    # Assignment completion is CORRELATED with attendance: students who come
    # to class also tend to hand in work. Real features are rarely independent.
    assignment_completion = np.clip(
        0.7 * attendance + rng.normal(25, 10, size=n), 10, 100
    )

    sleep_hours = np.clip(rng.normal(7.0, 1.1, size=n), 3.5, 10)

    # Participation also leans on attendance: we turn attendance into
    # probabilities for Low / Medium / High.
    participation = []
    for att in attendance:
        if att >= 85:
            probs = [0.15, 0.45, 0.40]
        elif att >= 70:
            probs = [0.30, 0.50, 0.20]
        else:
            probs = [0.55, 0.35, 0.10]
        participation.append(rng.choice(["Low", "Medium", "High"], p=probs))
    participation = np.array(participation)

    # About 82% of students have internet access at home.
    internet_access = rng.choice(["Yes", "No"], size=n, p=[0.82, 0.18])

    # ---- 2. Target (the hidden "true" rule) --------------------------------
    participation_bonus = pd.Series(participation).map({"Low": 0, "Medium": 2, "High": 4}).to_numpy()
    internet_bonus = np.where(internet_access == "Yes", 2.0, 0.0)

    # Sleep has an "inverted U" effect: too little OR too much is worse than ~7.5 h.
    # This non-linear effect is something Linear Regression cannot capture well,
    # but tree-based models can. We'll see this when we compare models later.
    sleep_effect = -0.8 * (sleep_hours - 7.5) ** 2

    noise = rng.normal(0, 5, size=n)  # unexplained variation

    final_score = (
        8
        + 3.5 * study_hours
        + 0.12 * attendance
        + 0.42 * previous_score
        + 0.10 * assignment_completion
        + sleep_effect
        + participation_bonus
        + internet_bonus
        + noise
    )
    final_score = np.clip(final_score, 0, 100)

    # ---- 3. Assemble the table ---------------------------------------------
    df = pd.DataFrame(
        {
            ID_COLUMN: [f"S{i:04d}" for i in range(1, n + 1)],  # S0001, S0002, ...
            "study_hours": study_hours.round(1),
            "attendance": attendance.round(1),
            "previous_score": previous_score.round(0),
            "assignment_completion": assignment_completion.round(1),
            "sleep_hours": sleep_hours.round(1),
            "class_participation": participation,
            "internet_access": internet_access,
            TARGET: final_score.round(1),
        }
    )

    # ---- 4. Add realistic data problems ------------------------------------
    # Missing values: blank out a few cells in some feature columns.
    # We never blank the target here; rows with a missing target can't be used
    # for training and would be dropped anyway.
    for col in ["study_hours", "attendance", "sleep_hours", "class_participation"]:
        missing_idx = rng.choice(n, size=int(missing_rate * n), replace=False)
        df.loc[missing_idx, col] = np.nan

    # Duplicates: copy some random rows and append them (same ID too, as if a
    # record had been entered twice).
    if n_duplicates > 0:
        dup_rows = df.sample(n=n_duplicates, random_state=random_state)
        df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle so the duplicates aren't all at the bottom.
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df
