"""
3_Prediction.py
---------------
Enter a student's details and get an estimated final exam score.

Behind the scenes the page trains four models on the current dataset (once,
then cached), picks the best one by cross-validation, and uses the saved
pipeline, so prediction always goes through the same preprocessing as training.
"""

import pandas as pd
import streamlit as st

from utils.config import FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, CATEGORY_LEVELS, TARGET, MODEL_NAMES
from utils.model_training import train_all, predict_score, interpret
from utils.state import get_dataset, get_data_source
from utils.ui import setup_page, learn
from utils.visualization import label

setup_page("Prediction", "🎯")

st.title("🎯 Student Score Prediction")
st.caption("Enter a student's details and get an estimated final exam score.")

df = get_dataset()
absent = [c for c in FEATURES + [TARGET] if c not in df.columns]
if absent:
    st.error(f"The current dataset is missing column(s): {', '.join(absent)}. Load a complete dataset in the Dataset Explorer.")
    st.stop()


# st.cache_resource keeps the trained models in memory. Streamlit hashes the
# DataFrame argument, so models are retrained only when the dataset changes.
@st.cache_resource(show_spinner="Training the four models on the current dataset... (first time only)")
def get_models(data: pd.DataFrame):
    return train_all(data)


try:
    bundle = get_models(df)
except Exception as err:  # e.g. too few rows to split or cross-validate
    st.error(f"The models could not be trained on this dataset: {err}")
    st.stop()

results = bundle["results"]
best_name = bundle["best_name"]

# ---------------------------------------------------------------------------
# 1. The input form
# ---------------------------------------------------------------------------
# Default values = the median (typical) student in the dataset.
medians = df[NUMERIC_FEATURES].median()


def default(col, low, high):
    value = medians.get(col)
    return float(min(max(value, low), high)) if pd.notna(value) else float(low)


# st.form groups the inputs: the page only reruns when "Predict" is clicked,
# not on every slider movement.
with st.form("student_form"):
    st.subheader("Student details")
    c1, c2 = st.columns(2)
    with c1:
        study_hours = st.slider("Study hours per day", 0.0, 12.0, default("study_hours", 0, 12), 0.5)
        attendance = st.slider("Attendance (%)", 0.0, 100.0, default("attendance", 0, 100), 1.0)
        previous_score = st.slider("Previous exam score", 0.0, 100.0, default("previous_score", 0, 100), 1.0)
        assignment_completion = st.slider("Assignment completion (%)", 0.0, 100.0, default("assignment_completion", 0, 100), 1.0)
    with c2:
        sleep_hours = st.slider("Sleep hours per night", 0.0, 12.0, default("sleep_hours", 0, 12), 0.5)
        class_participation = st.selectbox("Class participation", CATEGORY_LEVELS["class_participation"], index=1)
        internet_access = st.radio("Internet access at home", CATEGORY_LEVELS["internet_access"], index=1, horizontal=True)
        model_options = [f"{best_name} (best, recommended)"] + [m for m in MODEL_NAMES if m != best_name]
        model_choice = st.selectbox("Model", model_options)

    submitted = st.form_submit_button("🎯 Predict", type="primary", width="stretch")

# ---------------------------------------------------------------------------
# 2. The prediction
# ---------------------------------------------------------------------------
if submitted:
    model_name = best_name if model_choice.startswith(best_name) else model_choice
    pipeline = bundle["pipelines"][model_name]
    student = {
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignment_completion": assignment_completion,
        "sleep_hours": sleep_hours,
        "class_participation": class_participation,
        "internet_access": internet_access,
    }

    try:
        score = predict_score(pipeline, student)
    except Exception as err:
        st.error(f"Prediction failed: {err}")
        st.stop()

    model_row = results.set_index("Model").loc[model_name]
    rmse = float(model_row["RMSE"])
    low, high = max(0.0, score - rmse), min(100.0, score + rmse)
    level, explanation = interpret(score)

    st.subheader("Result")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted final score", f"{score:.1f} / 100", border=True)
    c2.metric("Likely range", f"{low:.0f} to {high:.0f}", border=True,
              help="Predicted score ± the model's typical error (test-set RMSE).")
    c3.metric("Level", level, border=True)
    st.markdown(f"**{level}:** {explanation}")

    # A simple "what if": the same student with one more hour of study per day.
    if study_hours <= 11:
        more_study = predict_score(pipeline, {**student, "study_hours": study_hours + 1})
        st.markdown(f"💡 With **one more hour of study per day**, the model predicts **{more_study:.1f}** "
                    f"({more_study - score:+.1f} points).")

    # Warn when inputs are outside what the model has seen.
    ranges = bundle["train_ranges"]
    unusual = [label(c) for c in NUMERIC_FEATURES
               if not (ranges[c]["min"] <= student[c] <= ranges[c]["max"])]
    if unusual:
        st.warning("Outside the range seen in the training data: " + ", ".join(unusual)
                   + ". The prediction is less reliable there.")

    st.warning(
        "This is an **estimate**, not a guaranteed exam result. It comes from patterns in "
        f"the training data ({get_data_source().lower()}), and real results depend on many "
        "things the model doesn't see.",
        icon="⚠️",
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Model used**")
        st.markdown(f"{model_name}" + (" (best by cross-validation)" if model_name == best_name else ""))
        st.caption(f"Typical error on unseen test students: ±{rmse:.1f} points (RMSE), R² = {model_row['R²']:.2f}")
    with right:
        st.markdown("**Input summary**")
        summary = pd.DataFrame({"Feature": [label(k) for k in student], "Value": [str(v) for v in student.values()]})
        st.dataframe(summary, hide_index=True, width="stretch")
else:
    st.info("Adjust the details above and click **Predict**.", icon="👆")

# ---------------------------------------------------------------------------
# 3. How the models compare (optional detail)
# ---------------------------------------------------------------------------
with st.expander("📊 How the four models compare"):
    info = bundle["data_info"]
    st.caption(
        f"Trained on {info['train_rows']} students and tested on {info['test_rows']} unseen students "
        f"({info['duplicates_removed']} duplicate rows removed first)."
    )
    st.dataframe(
        results.round({"CV RMSE": 2, "MAE": 2, "MSE": 1, "RMSE": 2, "R²": 3, "Train time (s)": 3}),
        hide_index=True, width="stretch",
    )
    st.caption("Lower MAE / RMSE = smaller errors. Higher R² = more of the score variation explained.")

learn(
    "How this prediction is made",
    "1. **Clean:** duplicate rows are removed and the data is split: 80% to **train**, 20% kept "
    "aside as an unseen **test** set.\n"
    "2. **Preprocess** inside a **Pipeline**: missing numbers are filled with the median, numbers "
    "are scaled, and categories are one-hot encoded. All of this is learned from the training set only, "
    "so the test set stays unseen (**no data leakage**).\n"
    "3. **Train** four models and pick the best by **5-fold cross-validation** on the training set. "
    "The test set is used only once, to report an honest error. Choosing the model by its test score "
    "would quietly tune it to the test set.\n"
    "4. **Save** the winning pipeline with **joblib** (`models/best_model.joblib`).\n"
    "5. **Predict:** your inputs go through *the same pipeline*, so they're preprocessed exactly "
    "like the training data.\n\n"
    "**Metrics:** MAE is the average miss in points. RMSE is similar but punishes big misses "
    "more. R² is the share of the variation in scores the model explains (1.0 would be perfect).",
)
