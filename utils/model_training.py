"""
model_training.py
-----------------
Everything needed to go from the raw dataset to a model that can predict.

THE KEY IDEA: a scikit-learn PIPELINE
A Pipeline glues the preprocessing steps and the model together into ONE object:

    raw student data -> fill missing values -> scale numbers -> one-hot encode
                     -> model -> predicted score

Because it is one object:
1. Calling .fit() on the TRAINING data learns the fill-in values, the scaling and
   the model, all from the training data only. The test set never influences
   them, so there is no data leakage.
2. Calling .predict() on a new student applies exactly the same steps, so
   prediction always uses the same preprocessing as training.
3. Saving it with joblib saves preprocessing AND model together.
"""

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from utils.config import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
    RANDOM_STATE,
    BEST_MODEL_PATH,
    MODEL_NAMES,
)

TEST_SIZE = 0.2  # 20% of students are kept aside as the unseen test set
CV_FOLDS = 5     # cross-validation folds used to choose the best model


def make_models() -> dict:
    """The four algorithms. A fixed random_state makes results repeatable."""
    models = {
        "Linear Regression": LinearRegression(),
        # max_depth limits how many questions a tree may ask; an unlimited tree
        # memorises the training data (overfitting).
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1),
        # n_neighbors = how many similar students to average.
        "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=15),
    }
    assert list(models) == MODEL_NAMES
    return models


def make_preprocessor() -> ColumnTransformer:
    """
    Preprocessing for each kind of column.

    Numeric:     fill missing values with the column MEDIAN, then STANDARDISE
                 (mean 0, std 1) so that attendance (0-100) does not dominate
                 study hours (0-10). This matters for KNN; trees don't mind.
    Categorical: fill missing values with the MOST FREQUENT value, then ONE-HOT
                 encode: "Medium" becomes columns like [Low=0, Medium=1, High=0].
                 handle_unknown="ignore" means an unseen category won't crash it.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def make_pipeline(model) -> Pipeline:
    return Pipeline([("preprocess", make_preprocessor()), ("model", model)])


def prepare_data(df: pd.DataFrame):
    """
    Clean, then split into training and test sets.

    Order matters: duplicates are removed BEFORE splitting, otherwise one copy
    of a student could land in training and the other in testing.
    """
    clean = df.drop_duplicates()
    clean = clean.dropna(subset=[TARGET])          # rows without an answer can't teach anything
    X = clean[FEATURES]                            # inputs only: the target is NOT included
    y = clean[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    info = {
        "rows_in": len(df),
        "duplicates_removed": len(df) - len(df.drop_duplicates()),
        "rows_used": len(clean),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
    return X_train, X_test, y_train, y_test, info


def evaluate(y_true, y_pred) -> dict:
    """The four standard regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),  # average size of the error, in points
        "MSE": mse,                                   # average squared error (punishes big misses)
        "RMSE": float(np.sqrt(mse)),                  # back in points; our main yardstick
        "R²": r2_score(y_true, y_pred),               # share of score variation explained (1.0 = perfect)
    }


def train_all(df: pd.DataFrame) -> dict:
    """
    Train the four pipelines and choose the best one.

    How the best model is chosen (without cheating):
    - 5-fold cross-validation on the TRAINING set: the training data is cut into
      5 parts, each model trains on 4 and is scored on the 5th, five times over.
      The model with the lowest average RMSE wins.
    - The TEST set is used only once, at the end, to report an honest error for
      each model. It plays no part in choosing.
    """
    X_train, X_test, y_train, y_test, data_info = prepare_data(df)

    results, pipelines = [], {}
    for name, model in make_models().items():
        pipe = make_pipeline(model)
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=CV_FOLDS, scoring="neg_root_mean_squared_error"
        )
        start = time.perf_counter()
        pipe.fit(X_train, y_train)                 # learns from training data only
        train_seconds = time.perf_counter() - start
        test_metrics = evaluate(y_test, pipe.predict(X_test))
        results.append({"Model": name, "CV RMSE": -cv_scores.mean(), **test_metrics,
                        "Train time (s)": train_seconds})
        pipelines[name] = pipe

    results = pd.DataFrame(results).sort_values("CV RMSE").reset_index(drop=True)
    best_name = results.loc[0, "Model"]

    bundle = {
        "pipelines": pipelines,
        "best_name": best_name,
        "results": results,
        "data_info": data_info,
        # Typical ranges of the training data, used to warn about unusual inputs.
        "train_ranges": X_train[NUMERIC_FEATURES].describe().loc[["min", "max"]].to_dict(),
    }
    save_best_model(pipelines[best_name], best_name, results)
    return bundle


def save_best_model(pipeline: Pipeline, name: str, results: pd.DataFrame):
    """Save the winning pipeline (preprocessing + model) to models/best_model.joblib."""
    try:
        BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": pipeline, "name": name, "results": results}, BEST_MODEL_PATH)
    except OSError:
        pass  # a read-only disk shouldn't stop the app; the model still lives in memory


def load_best_model():
    """Load a previously saved pipeline, or None if there isn't one."""
    if not BEST_MODEL_PATH.exists():
        return None
    return joblib.load(BEST_MODEL_PATH)


def predict_score(pipeline: Pipeline, student: dict) -> float:
    """Predict one student's score. The input must use the same column names as training."""
    row = pd.DataFrame([student], columns=FEATURES)  # a one-row table, same shape as training data
    prediction = float(pipeline.predict(row)[0])
    return float(np.clip(prediction, 0, 100))        # a score can't go below 0 or above 100


def interpret(score: float) -> tuple[str, str]:
    """A short label and explanation for a predicted score."""
    if score >= 85:
        return "Excellent", "On track for a top result."
    if score >= 70:
        return "Good", "Likely to do well; small improvements could lift the score further."
    if score >= 50:
        return "Average", "Likely to pass, with clear room to improve."
    return "At risk", "The model expects a low score. Extra support could help."
